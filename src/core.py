"""Data structures, event capacities and the shared hard-spike surrogate."""

from __future__ import annotations

from enactome.precision import FLOAT_DTYPE

import argparse
import csv
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple


def _configure_cuda_visible_devices() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", type=str, default=None)
    args, _ = parser.parse_known_args(sys.argv[1:])
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)


_configure_cuda_visible_devices()

import jax
import jax.numpy as jnp
import numpy as np



EVENT_CAPACITY_ALIGNMENT = 64
EVENT_CAPACITY_MIN = 576
EVENT_CAPACITY_PER_WINDOW = 160
EVENT_CAPACITY_HEADROOM = 1.25
EVENT_COMPACT_BLOCK_SIZE = 256
INPUT_CAPACITY_ALIGNMENT = 8


@dataclass
class ProcessedPopulationData:
    num_neurons: int
    param_arrays: Dict[str, np.ndarray]
    asc_arrays: Dict[str, np.ndarray]
    tau_syn_array: np.ndarray


@dataclass
class CSRTripletData:
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    shape: Tuple[int, int]


@dataclass
class ProcessedConnectivityData:
    num_neurons: int
    num_receptors: int
    recurrent_max_delay: int
    virtual_max_delay: int
    csr_triplets: Dict[Tuple[int, int], CSRTripletData]
    virtual_csr_triplets: Dict[Tuple[int, int], CSRTripletData]
    virtual_id_list: List[int]


@dataclass
class ProcessedVirtualPopulationData:
    id_list: List[int]
    indices: np.ndarray
    times_ms: np.ndarray
    weights: np.ndarray
    nodes_config: Dict[int, Dict[str, Any]]


@dataclass
class ProcessedGLIF3NetworkData:
    population: ProcessedPopulationData
    connectivity: ProcessedConnectivityData
    virtual_population: Optional[ProcessedVirtualPopulationData]


@dataclass(frozen=True)
class ScheduleStep:
    tag: str
    start_sec: float
    duration_sec: float
    n_events: int = 1


@dataclass
class NetworkBundle:
    processed_data: ProcessedGLIF3NetworkData
    selected_node_ids: np.ndarray
    is_excitatory: np.ndarray
    excitatory_indices: np.ndarray
    inhibitory_indices: np.ndarray
    layer_labels: np.ndarray
    sparse_virtual_ids: List[int]
    background_virtual_ids: List[int]
    background_virtual_col_indices: np.ndarray
    all_virtual_ids: List[int]
    all_virtual_id_to_col: Dict[int, int]


@dataclass
class GlifConstants:
    v_m: jnp.ndarray
    v_m_t: jnp.ndarray
    e_l_t: jnp.ndarray
    v_reset_t: jnp.ndarray
    v_th_t: jnp.ndarray
    safe_scale: jnp.ndarray
    alpha_decay: jnp.ndarray
    alpha_coupling: jnp.ndarray
    alpha_input_scaling: jnp.ndarray
    p33: jnp.ndarray
    p30: jnp.ndarray
    p31: jnp.ndarray
    p32: jnp.ndarray
    asc_init: jnp.ndarray
    asc_amps: jnp.ndarray
    asc_decay_factor: jnp.ndarray
    asc_integ_coeffs: jnp.ndarray
    asc_ref_decay: jnp.ndarray
    ref_steps: jnp.ndarray
    num_neurons: int
    num_receptors: int
    recurrent_max_delay: int
    virtual_max_delay: int


@dataclass
class CSRSpec:
    indptr: jnp.ndarray
    cols: jnp.ndarray
    shape: Tuple[int, int]
    data: jnp.ndarray


def empty_csr_spec(shape: Tuple[int, int]) -> CSRSpec:
    return CSRSpec(
        indptr=jnp.zeros((int(shape[0]) + 1,), dtype=jnp.int32),
        cols=jnp.zeros((0,), dtype=jnp.int32),
        shape=(int(shape[0]), int(shape[1])),
        data=jnp.zeros((0,), dtype=FLOAT_DTYPE),
    )


@jax.tree_util.register_pytree_node_class
@dataclass
class SynapseParams:
    weights: jnp.ndarray

    def tree_flatten(self):
        return ((self.weights,), None)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass
class TrainState:
    params: Any
    step: jnp.ndarray

    def tree_flatten(self):
        return ((self.params, self.step), None)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass
class WindowBatch:
    """Fixed-capacity sparse virtual-input rows for one true-batch group."""

    event_indices: jnp.ndarray
    event_weights: jnp.ndarray
    row_counts: jnp.ndarray

    def tree_flatten(self):
        return ((self.event_indices, self.event_weights, self.row_counts), None)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


class SimulationCarry(NamedTuple):
    state: Dict[str, jnp.ndarray]
    frame_acc: jnp.ndarray
    membrane_acc: jnp.ndarray
    spike_sum: jnp.ndarray
    sampled_spike_sum: jnp.ndarray
    event_sum: jnp.ndarray
    event_max: jnp.ndarray
    event_overflow: jnp.ndarray


class SimulationResult(NamedTuple):
    features: jnp.ndarray
    membrane_features: jnp.ndarray
    network_spike_sum: jnp.ndarray
    sampled_spike_sum: jnp.ndarray
    event_sum: jnp.ndarray
    event_max: jnp.ndarray
    event_mean: jnp.ndarray
    event_overflow: jnp.ndarray
    event_capacity: jnp.ndarray
    event_recommended: jnp.ndarray
    # Optional fixed-shape recurrent-state summaries for experiments.
    state_payload: Any = None


@dataclass
class SimulationSpec:
    csr_shape: Tuple[int, int]
    csr_indptr: jnp.ndarray
    csr_cols: jnp.ndarray
    num_virtual_sources: int
    sample_neuron_indices: jnp.ndarray
    frame_step_index: jnp.ndarray
    frame_counts: jnp.ndarray
    total_steps: int
    warmup_steps: int
    frames_per_window: int
    temporal_context_bins: int
    rate_filter_alpha: float
    dt_sec: float
    rate_scale: float
    max_events: int
    edge_block_size: int
    propagate_event_gradients: bool = True
    event_gradient_scale: float = 1.0
    event_gradient_clip: float = 0.0
    surrogate_gradient_scale: float = 0.3
    detach_at_warmup: bool = False
    bptt_truncate_steps: int = 40
    numerical_quantum: float = 0.0


class SystemMonitor:
    FIELDNAMES = [
        "ts",
        "pid_cpu_pct",
        "pid_mem_pct",
        "rss_kb",
        "num_threads",
        "gpu_util_pct",
        "gpu_mem_used_mb",
        "gpu_mem_total_mb",
        "gpu_process_mem_mb",
    ]

    def __init__(self, path: Path, interval_sec: float, pid: int) -> None:
        self.path = path
        self.interval_sec = float(interval_sec)
        self.pid = int(pid)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._process = None
        try:
            import psutil  # type: ignore

            self._process = psutil.Process(self.pid)
            self._process.cpu_percent(interval=None)
        except Exception:
            self._process = None

    def start(self) -> None:
        if self.interval_sec <= 0.0:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="pallas-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=max(5.0, self.interval_sec * 2.0))

    @staticmethod
    def _run_nvidia_smi(args: Sequence[str]) -> str:
        try:
            result = subprocess.run(
                ["nvidia-smi", *args],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            )
        except Exception:
            return ""
        return result.stdout.strip() if result.returncode == 0 else ""

    def _query_gpu_process_memory(self) -> Any:
        output = self._run_nvidia_smi(
            ["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
        )
        total = 0.0
        found = False
        for row in output.splitlines():
            parts = [part.strip() for part in row.split(",")]
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
                used = float(parts[1])
            except ValueError:
                continue
            if pid == self.pid:
                total += used
                found = True
        return total if found else ""

    def _query_gpu_summary(self, process_mem: Any) -> Tuple[Any, Any, Any]:
        output = self._run_nvidia_smi(
            [
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        parsed = []
        for row in output.splitlines():
            parts = [part.strip() for part in row.split(",")]
            if len(parts) < 4:
                continue
            try:
                parsed.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                pass
        if not parsed:
            return "", "", ""
        selected = parsed[0]
        if isinstance(process_mem, (int, float)) and float(process_mem) > 0.0:
            candidates = [row for row in parsed if row[2] + 1e-6 >= float(process_mem)]
            selected = (
                min(candidates, key=lambda row: row[2] - float(process_mem))
                if candidates
                else max(parsed, key=lambda row: row[2])
            )
        else:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            if visible:
                for row in parsed:
                    if row[0] == visible:
                        selected = row
                        break
        return selected[1], selected[2], selected[3]

    def _sample(self) -> Dict[str, Any]:
        record: Dict[str, Any] = {key: "" for key in self.FIELDNAMES}
        record["ts"] = time.time()
        if self._process is not None:
            try:
                record["pid_cpu_pct"] = float(self._process.cpu_percent(interval=None))
                record["pid_mem_pct"] = float(self._process.memory_percent())
                record["rss_kb"] = int(self._process.memory_info().rss // 1024)
                record["num_threads"] = int(self._process.num_threads())
            except Exception:
                pass
        process_mem = self._query_gpu_process_memory()
        gpu_util, gpu_used, gpu_total = self._query_gpu_summary(process_mem)
        record["gpu_util_pct"] = gpu_util
        record["gpu_mem_used_mb"] = gpu_used
        record["gpu_mem_total_mb"] = gpu_total
        record["gpu_process_mem_mb"] = process_mem
        return record

    def _run(self) -> None:
        with self.path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            while not self._stop.is_set():
                writer.writerow(self._sample())
                f.flush()
                self._stop.wait(self.interval_sec)


@jax.custom_vjp
def spike_surrogate(x: jnp.ndarray) -> jnp.ndarray:
    return (x >= 0.0).astype(x.dtype)


def _spike_surrogate_fwd(x: jnp.ndarray):
    return spike_surrogate(x), x


def _spike_surrogate_bwd(x: jnp.ndarray, cotangent: jnp.ndarray):
    sigma = jnp.asarray(math.sqrt(8.0), dtype=x.dtype)
    alpha = jnp.asarray(0.3 * math.sqrt(2.0 * math.pi) * math.sqrt(8.0), dtype=x.dtype)
    # Discard non-finite adjoints to avoid 0 * inf in the surrogate gradient.
    grad = alpha * jnp.exp(-0.5 * jnp.square(x / sigma))
    contribution = jnp.nan_to_num(
        grad * cotangent,
        nan=0.0,
        posinf=1.0e4,
        neginf=-1.0e4,
    )
    safe_cotangent = 1.0e4 * jnp.tanh(contribution / 1.0e4)
    return (safe_cotangent,)


spike_surrogate.defvjp(_spike_surrogate_fwd, _spike_surrogate_bwd)


def auto_event_capacity(batch_windows: int) -> int:
    """Return a conservative padded active-event capacity for Pallas kernels."""
    target = max(
        float(EVENT_CAPACITY_MIN),
        float(batch_windows) * float(EVENT_CAPACITY_PER_WINDOW),
    )
    return int(math.ceil(target / float(EVENT_CAPACITY_ALIGNMENT)) * EVENT_CAPACITY_ALIGNMENT)


def align_capacity(value: int, alignment: int, *, minimum: int = 1) -> int:
    value = max(int(value), int(minimum))
    alignment = max(int(alignment), 1)
    return int(math.ceil(float(value) / float(alignment)) * alignment)


def auto_input_precompute_workers(num_steps: int, requested_workers: int) -> int:
    if int(requested_workers) > 0:
        return max(1, min(int(requested_workers), max(1, int(num_steps))))
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(num_steps), cpu_count, 8))

