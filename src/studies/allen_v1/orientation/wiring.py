#!/usr/bin/env python
"""Train sampled Allen V1 recurrent gains and a local decoder under wiring-length
constraints.

Use oriented-energy LGN-proxy inputs with fixed retinotopic drive. Compare
the Allen graph with longer-range candidate edges and evaluate tuning from
stimulus-driven spikes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


def _read_cli_option(argv: Sequence[str], option: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == option and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(option + "="):
            return arg.split("=", 1)[1]
    return None


def _configure_runtime_environment(argv: Sequence[str]) -> None:
    gpu = _read_cli_option(argv, "--gpu")
    if gpu is not None and str(gpu) not in {"", "all"}:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    elif gpu is not None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    xla_memory_env = _read_cli_option(argv, "--xla-memory-env") or "off"
    if str(xla_memory_env) != "off":
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.88")
        os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-enactome")


_configure_runtime_environment(sys.argv[1:])

import h5py  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


from enactome.paths import PACKAGE_ROOT, OUTPUTS
ROOT = PACKAGE_ROOT

import enactome.api as glif3  # noqa: E402
from enactome.core import CSRSpec, SynapseParams, WindowBatch  # noqa: E402
from enactome.dynamics import (  # noqa: E402
    apply_event_updates,
    build_events,
    build_step_events,
    glif_step,
    initial_state,
)
from enactome.inputs import build_bundle, build_window_batch  # noqa: E402
from enactome.studies.allen_v1.orientation.optim import (  # noqa: E402
    AdamState,
    _frame_inputs_to_step_inputs,
    _segment_abs_sum_by_index,
    _structured_external_drive,
    adam_update,
    build_simulation_spec,
    clip_grads,
    init_adam,
)
from enactome.sonata import build_processed_cache, resolve_sonata_model_paths  # noqa: E402


OUT_ROOT = OUTPUTS / "orientation"
DEFAULT_MODEL_CONFIG = PACKAGE_ROOT / "configs" / "allen.json"


@dataclass(frozen=True)
class CsrEdgeTable:
    rows: np.ndarray
    cols: np.ndarray
    data: np.ndarray
    source: np.ndarray
    target: np.ndarray
    delay: np.ndarray
    receptor: np.ndarray
    distance_um: np.ndarray
    is_added: np.ndarray
    shape: Tuple[int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--xla-memory-env", choices=("off", "default"), default="off")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=OUTPUTS / "orientation" / "cache")
    parser.add_argument("--network-sample-size", type=int, default=768)
    parser.add_argument("--network-sample-seed", type=int, default=20260724)
    parser.add_argument("--dt-ms", type=float, default=1.0)
    parser.add_argument("--sampling-rate", type=float, default=20.0)
    parser.add_argument("--window-frames", type=int, default=8)
    parser.add_argument("--warmup-ms", type=float, default=0.0)
    parser.add_argument("--rate-tau-ms", type=float, default=50.0)
    parser.add_argument("--rate-scale", type=float, default=100.0)
    parser.add_argument("--max-events-per-step", type=int, default=2048)
    parser.add_argument("--event-capacity", type=int, default=None)
    parser.add_argument("--edge-block-size", type=int, default=256)
    parser.add_argument("--train-windows", type=int, default=8)
    parser.add_argument("--holdout-windows", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--condition", action="append", default=None, help="Condition(s): original_train, longer_train, long_random_frozen.")
    parser.add_argument("--feature-grid-x", type=int, default=6)
    parser.add_argument("--feature-grid-y", type=int, default=4)
    parser.add_argument("--orientations", type=int, default=6)
    parser.add_argument("--feature-components", type=int, default=5)
    parser.add_argument("--feature-seed", type=int, default=101)
    parser.add_argument("--input-fan-in", type=int, default=32)
    parser.add_argument("--input-radius-um", type=float, default=450.0)
    parser.add_argument("--input-scale", type=float, default=7.5)
    parser.add_argument("--input-seed", type=int, default=202)
    parser.add_argument("--decoder-radius-um", type=float, default=450.0)
    parser.add_argument("--decoder-seed", type=int, default=303)
    parser.add_argument("--decoder-init", type=str, default="random", choices=("random", "tied_input"))
    parser.add_argument("--decoder-init-scale", type=float, default=0.01)
    parser.add_argument("--decoder-lr", type=float, default=2.0e-3)
    parser.add_argument("--recurrent-lr", type=float, default=2.0e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--spike-weight", type=float, default=1.0e-3)
    parser.add_argument("--homeostasis-weight", type=float, default=1.0e-2)
    parser.add_argument("--target-rate-hz", type=float, default=1.0)
    parser.add_argument("--decoder-l2-weight", type=float, default=1.0e-5)
    parser.add_argument("--gain-l2-weight", type=float, default=1.0e-5)
    parser.add_argument("--budget-weight", type=float, default=2.0e-2)
    parser.add_argument("--wire-weight", type=float, default=2.0e-2)
    parser.add_argument("--longer-length-factor", type=float, default=3.0)
    parser.add_argument("--longer-add-fanout", type=int, default=24)
    parser.add_argument("--longer-min-distance-um", type=float, default=200.0)
    parser.add_argument("--longer-init-gain", type=float, default=0.05)
    parser.add_argument("--longer-weight-scale", type=float, default=0.35)
    parser.add_argument("--longer-weight-low-percentile", type=float, default=25.0)
    parser.add_argument("--longer-weight-high-percentile", type=float, default=95.0)
    parser.add_argument("--longer-added-input-budget-fraction", type=float, default=0.25)
    parser.add_argument("--longer-seed", type=int, default=404)
    parser.add_argument("--longer-wire-budget-factor", type=float, default=2.0)
    parser.add_argument("--probe-repeats", type=int, default=2)
    parser.add_argument("--force-cache-rebuild", action="store_true")
    return parser.parse_args()


def softplus_inverse(value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    return np.where(value > 20.0, value, np.log(np.expm1(np.maximum(value, 1.0e-8)))).astype(np.float32)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return str(value)


def load_selected_node_coords(model_config: Path, selected_node_ids: np.ndarray) -> pd.DataFrame:
    paths = resolve_sonata_model_paths(model_config)
    selected = np.asarray(selected_node_ids, dtype=np.int64)
    selected_set = set(int(x) for x in selected)
    rows: List[Dict[str, float]] = []
    with h5py.File(paths.node_files["v1"], "r") as h5:
        grp = h5["nodes/v1"]
        node_ids = np.asarray(grp["node_id"][:], dtype=np.int64)
        group_ids = np.asarray(grp["node_group_id"][:], dtype=np.int64)
        group_index = np.asarray(grp["node_group_index"][:], dtype=np.int64)
        for pos, node_id in enumerate(node_ids):
            if int(node_id) not in selected_set:
                continue
            g = grp[str(int(group_ids[pos]))]
            gi = int(group_index[pos])
            rows.append(
                {
                    "node_id": int(node_id),
                    "x": float(g["x"][gi]),
                    "y": float(g["y"][gi]),
                    "z": float(g["z"][gi]),
                    "tuning_angle": float(g["tuning_angle"][gi]) if "tuning_angle" in g else float("nan"),
                }
            )
    df = pd.DataFrame(rows).set_index("node_id").loc[selected].reset_index()
    return df


def select_l23_excitatory_indices(bundle: Any) -> np.ndarray:
    labels = np.asarray(bundle.layer_labels).astype(str)
    lower = np.char.lower(labels)
    is_l23 = (np.char.find(lower, "2/3") >= 0) | (np.char.find(lower, "l23") >= 0)
    idx = np.flatnonzero(np.asarray(bundle.is_excitatory, dtype=bool) & is_l23).astype(np.int32)
    if idx.size:
        return idx
    # If the sampled network lacks L2/3E cells, use all excitatory cells and record the selection.
    idx = np.flatnonzero(np.asarray(bundle.is_excitatory, dtype=bool)).astype(np.int32)
    if idx.size == 0:
        raise ValueError("No excitatory neurons found in sampled Allen-V1 bundle.")
    return idx


def build_empty_batches(total_windows: int, *, total_steps: int, max_events_per_step: int) -> Tuple[WindowBatch, ...]:
    empty = (
        np.empty((0,), dtype=np.int32),
        np.empty((0,), dtype=np.int32),
        np.empty((0,), dtype=np.float32),
        0,
    )
    batch, _, _ = build_window_batch([empty], total_steps=int(total_steps), max_events_per_step=int(max_events_per_step))
    return tuple(batch for _ in range(int(total_windows)))


def build_sim_spec(bundle: Any, sample_indices: np.ndarray, args: argparse.Namespace) -> Tuple[glif3.SimulationSpec, CSRSpec]:
    max_events = int(args.event_capacity) if args.event_capacity is not None else glif3.auto_event_capacity(1)
    spec, csr = build_simulation_spec(
        bundle,
        sample_neuron_indices=np.asarray(sample_indices, dtype=np.int32),
        window_frames=int(args.window_frames),
        sampling_rate=float(args.sampling_rate),
        dt_ms=float(args.dt_ms),
        warmup_ms=float(args.warmup_ms),
        rate_tau_ms=float(args.rate_tau_ms),
        rate_scale=float(args.rate_scale),
        max_events=max_events,
        temporal_context_bins=1,
        edge_block_size=int(args.edge_block_size),
        include_sonata_virtual=False,
    )
    return spec, csr


def csr_to_edge_table(csr: CSRSpec, num_neurons: int, coords_xz: np.ndarray, *, is_added: bool = False) -> CsrEdgeTable:
    indptr = np.asarray(jax.device_get(csr.indptr), dtype=np.int64)
    cols = np.asarray(jax.device_get(csr.cols), dtype=np.int32)
    data = np.asarray(jax.device_get(csr.data), dtype=np.float32)
    row_counts = np.diff(indptr)
    rows = np.repeat(np.arange(row_counts.shape[0], dtype=np.int32), row_counts)
    source = (rows % int(num_neurons)).astype(np.int32, copy=False)
    delay = (rows // int(num_neurons) + 1).astype(np.int32, copy=False)
    target = (cols % int(num_neurons)).astype(np.int32, copy=False)
    receptor = (cols // int(num_neurons)).astype(np.int32, copy=False)
    dist = np.empty(data.shape, dtype=np.float32)
    chunk = 5_000_000
    coords = np.asarray(coords_xz, dtype=np.float32)
    for start in range(0, int(data.shape[0]), chunk):
        stop = min(start + chunk, int(data.shape[0]))
        delta = coords[source[start:stop]] - coords[target[start:stop]]
        dist[start:stop] = np.sqrt(np.sum(delta * delta, axis=1)).astype(np.float32, copy=False)
    return CsrEdgeTable(
        rows=rows.astype(np.int32, copy=False),
        cols=cols.astype(np.int32, copy=False),
        data=data,
        source=source,
        target=target,
        delay=delay,
        receptor=receptor,
        distance_um=dist,
        is_added=np.full(data.shape, bool(is_added), dtype=bool),
        shape=tuple(int(v) for v in csr.shape),
    )


def edge_table_to_csr(table: CsrEdgeTable) -> CSRSpec:
    if table.rows.size <= 1 or bool(np.all(table.rows[1:] >= table.rows[:-1])):
        rows = table.rows
        cols = table.cols
        data = table.data
    else:
        order = np.lexsort((table.cols, table.rows))
        rows = table.rows[order]
        cols = table.cols[order]
        data = table.data[order]
    n_rows = int(table.shape[0])
    counts = np.bincount(rows, minlength=n_rows).astype(np.int64, copy=False)
    indptr = np.empty((n_rows + 1,), dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return CSRSpec(
        indptr=jnp.asarray(indptr.astype(np.int32, copy=False), dtype=jnp.int32),
        cols=jnp.asarray(cols.astype(np.int32, copy=False), dtype=jnp.int32),
        shape=table.shape,
        data=jnp.asarray(data.astype(np.float32, copy=False), dtype=jnp.float32),
    )


def merge_edge_tables(base: CsrEdgeTable, added: CsrEdgeTable) -> CsrEdgeTable:
    return CsrEdgeTable(
        rows=np.concatenate([base.rows, added.rows]),
        cols=np.concatenate([base.cols, added.cols]),
        data=np.concatenate([base.data, added.data]),
        source=np.concatenate([base.source, added.source]),
        target=np.concatenate([base.target, added.target]),
        delay=np.concatenate([base.delay, added.delay]),
        receptor=np.concatenate([base.receptor, added.receptor]),
        distance_um=np.concatenate([base.distance_um, added.distance_um]),
        is_added=np.concatenate([base.is_added, added.is_added]),
        shape=base.shape,
    )


def estimate_length_constant(distances: np.ndarray) -> float:
    distances = np.asarray(distances, dtype=np.float64)
    distances = distances[np.isfinite(distances) & (distances > 0.0)]
    if distances.size == 0:
        return 150.0
    # For an exponential distance law, the MLE of the scale is the mean.  This
    # is a descriptive baseline for the sampled CSR, not a formal fit of p(d).
    return float(np.clip(np.mean(distances), 50.0, 600.0))


def robust_base_weight_samples(
    weights: np.ndarray,
    *,
    low_percentile: float,
    high_percentile: float,
) -> np.ndarray:
    abs_w = np.abs(np.asarray(weights, dtype=np.float64))
    abs_w = abs_w[np.isfinite(abs_w) & (abs_w > 0.0)]
    if abs_w.size == 0:
        return np.asarray([1.0], dtype=np.float32)
    lo_p = float(np.clip(low_percentile, 0.0, 99.0))
    hi_p = float(np.clip(high_percentile, lo_p + 0.1, 100.0))
    lo = float(np.percentile(abs_w, lo_p))
    hi = float(np.percentile(abs_w, hi_p))
    central = abs_w[(abs_w >= lo) & (abs_w <= hi)]
    if central.size < max(16, min(64, abs_w.size // 10)):
        central = np.clip(abs_w, lo, hi)
    return np.asarray(central, dtype=np.float32)


def scale_added_edges_to_input_budget(
    data: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    *,
    base: CsrEdgeTable,
    is_excitatory: np.ndarray,
    fraction: float,
) -> np.ndarray:
    fraction = float(fraction)
    if data.size == 0 or fraction < 0.0:
        return data
    n = int(is_excitatory.shape[0])
    base_budget = np.zeros((n, 2), dtype=np.float64)
    added_budget = np.zeros((n, 2), dtype=np.float64)
    base_group = np.where(np.asarray(is_excitatory[base.source], dtype=bool), 0, 1)
    np.add.at(base_budget, (base.target, base_group), np.abs(base.data).astype(np.float64))
    added_group = np.where(np.asarray(is_excitatory[source], dtype=bool), 0, 1)
    np.add.at(added_budget, (target, added_group), np.abs(data).astype(np.float64))
    target_budget = float(fraction) * base_budget
    scaled = np.asarray(data, dtype=np.float32).copy()
    for idx in range(scaled.size):
        g = int(added_group[idx])
        t = int(target[idx])
        denom = float(added_budget[t, g])
        if denom <= 0.0 or target_budget[t, g] <= 0.0:
            scaled[idx] = 0.0
        else:
            scaled[idx] *= float(target_budget[t, g] / denom)
    return scaled.astype(np.float32, copy=False)


def build_long_candidate_edges(
    base: CsrEdgeTable,
    coords_xz: np.ndarray,
    is_excitatory: np.ndarray,
    *,
    add_fanout: int,
    length_factor: float,
    min_distance_um: float,
    init_gain: float,
    weight_scale: float,
    weight_low_percentile: float,
    weight_high_percentile: float,
    added_input_budget_fraction: float,
    seed: int,
) -> CsrEdgeTable:
    n = int(coords_xz.shape[0])
    rng = np.random.default_rng(int(seed))
    existing = set(
        (
            int(s),
            int(t),
            int(r),
            int(d),
        )
        for s, t, r, d in zip(base.source, base.target, base.receptor, base.delay)
    )
    base_ell = estimate_length_constant(base.distance_um)
    ell = max(1.0, float(length_factor) * base_ell)
    weight_samples = robust_base_weight_samples(
        base.data,
        low_percentile=float(weight_low_percentile),
        high_percentile=float(weight_high_percentile),
    )
    delay_vals = base.delay if base.delay.size else np.asarray([1], dtype=np.int32)
    receptor_vals = base.receptor if base.receptor.size else np.asarray([0], dtype=np.int32)

    all_rows: List[int] = []
    all_cols: List[int] = []
    all_data: List[float] = []
    all_source: List[int] = []
    all_target: List[int] = []
    all_delay: List[int] = []
    all_receptor: List[int] = []
    all_dist: List[float] = []
    for source in range(n):
        delta = coords_xz - coords_xz[source]
        d = np.sqrt(np.sum(delta * delta, axis=1))
        valid = (np.arange(n) != source) & (d >= float(min_distance_um))
        if not np.any(valid):
            continue
        prob = np.exp(-d / ell) * valid.astype(np.float64)
        prob_sum = float(np.sum(prob))
        if prob_sum <= 0.0:
            continue
        prob /= prob_sum
        candidate_count = min(max(0, int(add_fanout)), int(np.sum(valid)))
        if candidate_count <= 0:
            continue
        chosen = rng.choice(np.arange(n), size=candidate_count, replace=False, p=prob)
        for target in chosen:
            delay = int(rng.choice(delay_vals))
            receptor = int(rng.choice(receptor_vals))
            key = (int(source), int(target), int(receptor), int(delay))
            if key in existing:
                continue
            existing.add(key)
            sign = 1.0 if bool(is_excitatory[source]) else -1.0
            magnitude = float(rng.choice(weight_samples) * float(weight_scale))
            row = (delay - 1) * n + int(source)
            col = receptor * n + int(target)
            all_rows.append(row)
            all_cols.append(col)
            all_data.append(sign * magnitude * float(init_gain))
            all_source.append(int(source))
            all_target.append(int(target))
            all_delay.append(delay)
            all_receptor.append(receptor)
            all_dist.append(float(d[int(target)]))

    if not all_rows:
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_f = np.zeros((0,), dtype=np.float32)
        return CsrEdgeTable(empty_i, empty_i, empty_f, empty_i, empty_i, empty_i, empty_i, empty_f, np.zeros((0,), dtype=bool), base.shape)
    data = np.asarray(all_data, dtype=np.float32)
    source = np.asarray(all_source, dtype=np.int32)
    target = np.asarray(all_target, dtype=np.int32)
    data = scale_added_edges_to_input_budget(
        data,
        source,
        target,
        base=base,
        is_excitatory=np.asarray(is_excitatory, dtype=bool),
        fraction=float(added_input_budget_fraction),
    )
    return CsrEdgeTable(
        rows=np.asarray(all_rows, dtype=np.int32),
        cols=np.asarray(all_cols, dtype=np.int32),
        data=data,
        source=source,
        target=target,
        delay=np.asarray(all_delay, dtype=np.int32),
        receptor=np.asarray(all_receptor, dtype=np.int32),
        distance_um=np.asarray(all_dist, dtype=np.float32),
        is_added=np.ones((len(all_rows),), dtype=bool),
        shape=base.shape,
    )


def update_spec_csr(spec: glif3.SimulationSpec, csr: CSRSpec) -> glif3.SimulationSpec:
    return glif3.SimulationSpec(
        csr_shape=csr.shape,
        csr_indptr=csr.indptr,
        csr_cols=csr.cols,
        num_virtual_sources=0,
        sample_neuron_indices=spec.sample_neuron_indices,
        frame_step_index=spec.frame_step_index,
        frame_counts=spec.frame_counts,
        total_steps=int(spec.total_steps),
        warmup_steps=int(spec.warmup_steps),
        frames_per_window=int(spec.frames_per_window),
        temporal_context_bins=int(spec.temporal_context_bins),
        rate_filter_alpha=float(spec.rate_filter_alpha),
        dt_sec=float(spec.dt_sec),
        rate_scale=float(spec.rate_scale),
        max_events=int(spec.max_events),
        edge_block_size=int(spec.edge_block_size),
    )


def feature_channel_table(coords_xz: np.ndarray, nx: int, ny: int, n_orient: int) -> pd.DataFrame:
    x_min, z_min = np.min(coords_xz, axis=0)
    x_max, z_max = np.max(coords_xz, axis=0)
    xs = np.linspace(float(x_min), float(x_max), int(nx), dtype=np.float32)
    zs = np.linspace(float(z_min), float(z_max), int(ny), dtype=np.float32)
    orientations = np.linspace(0.0, 180.0, int(n_orient), endpoint=False, dtype=np.float32)
    rows = []
    channel = 0
    for gy, z in enumerate(zs):
        for gx, x in enumerate(xs):
            for oi, theta in enumerate(orientations):
                rows.append(
                    {
                        "channel": channel,
                        "grid_x": int(gx),
                        "grid_y": int(gy),
                        "orient_index": int(oi),
                        "orientation_deg": float(theta),
                        "x": float(x),
                        "z": float(z),
                    }
                )
                channel += 1
    return pd.DataFrame(rows)


def circ_orient_weight(theta_deg: np.ndarray, center_deg: float, sigma_deg: float = 25.0) -> np.ndarray:
    delta = np.deg2rad(2.0 * (theta_deg - float(center_deg)))
    return np.exp((np.cos(delta) - 1.0) / max(1.0e-6, np.deg2rad(2.0 * sigma_deg) ** 2)).astype(np.float32)


def generate_feature_windows(
    channel_df: pd.DataFrame,
    *,
    total_windows: int,
    window_frames: int,
    components: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    xy = channel_df[["x", "z"]].to_numpy(np.float32)
    theta = channel_df["orientation_deg"].to_numpy(np.float32)
    x_min, z_min = np.min(xy, axis=0)
    x_max, z_max = np.max(xy, axis=0)
    span = max(float(x_max - x_min), float(z_max - z_min), 1.0)
    sigma_space = 0.16 * span
    sigma_move = 0.035 * span
    total_frames = int(total_windows) * int(window_frames)
    out = np.zeros((total_frames, int(channel_df.shape[0])), dtype=np.float32)
    centers = rng.uniform([x_min, z_min], [x_max, z_max], size=(int(components), 2)).astype(np.float32)
    orient = rng.uniform(0.0, 180.0, size=(int(components),)).astype(np.float32)
    amp = rng.uniform(0.6, 1.2, size=(int(components),)).astype(np.float32)
    for t in range(total_frames):
        if t > 0:
            centers += rng.normal(0.0, sigma_move, size=centers.shape).astype(np.float32)
            centers[:, 0] = np.clip(centers[:, 0], x_min, x_max)
            centers[:, 1] = np.clip(centers[:, 1], z_min, z_max)
            orient = (orient + rng.normal(0.0, 8.0, size=orient.shape).astype(np.float32)) % 180.0
            amp = np.clip(0.95 * amp + 0.05 * rng.uniform(0.3, 1.4, size=amp.shape), 0.2, 1.5).astype(np.float32)
        frame = np.zeros((int(channel_df.shape[0]),), dtype=np.float32)
        for k in range(int(components)):
            d2 = np.sum((xy - centers[k]) ** 2, axis=1)
            spatial = np.exp(-0.5 * d2 / (sigma_space**2)).astype(np.float32)
            ow = circ_orient_weight(theta, float(orient[k]))
            frame += amp[k] * spatial * ow
        frame += 0.03 * rng.standard_normal(frame.shape).astype(np.float32)
        out[t] = np.maximum(frame, 0.0)
    mean = out.mean(axis=0, keepdims=True)
    std = out.std(axis=0, keepdims=True)
    z = (out - mean) / np.maximum(std, 1.0e-4)
    return z.reshape((int(total_windows), int(window_frames), -1)).astype(np.float32, copy=False)


def build_local_projection(
    channel_df: pd.DataFrame,
    coords_xz: np.ndarray,
    *,
    fan_in: int,
    radius_um: float,
    scale: float,
    seed: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    rng = np.random.default_rng(int(seed))
    channels: List[int] = []
    targets: List[int] = []
    weights: List[float] = []
    channel_xy = channel_df[["x", "z"]].to_numpy(np.float32)
    for channel, center in enumerate(channel_xy):
        d = np.sqrt(np.sum((coords_xz - center[None, :]) ** 2, axis=1))
        valid = np.flatnonzero(d <= float(radius_um))
        if valid.size == 0:
            valid = np.argsort(d)[: max(1, int(fan_in))]
        count = min(int(fan_in), int(valid.size))
        prob = np.exp(-d[valid] / max(float(radius_um), 1.0))
        prob = prob / np.sum(prob)
        chosen = rng.choice(valid, size=count, replace=False, p=prob)
        w = np.abs(rng.normal(loc=float(scale), scale=0.25 * float(scale), size=count)).astype(np.float32)
        channels.extend([int(channel)] * count)
        targets.extend([int(v) for v in chosen])
        weights.extend([float(v) for v in w])
    return (
        jnp.asarray(np.asarray(channels, dtype=np.int32), dtype=jnp.int32),
        jnp.asarray(np.asarray(targets, dtype=np.int32), dtype=jnp.int32),
        jnp.asarray(np.asarray(weights, dtype=np.float32), dtype=jnp.float32),
    )


def build_decoder_mask(
    channel_df: pd.DataFrame,
    coords_xz: np.ndarray,
    sample_indices: np.ndarray,
    *,
    radius_um: float,
) -> np.ndarray:
    centers = channel_df[["x", "z"]].to_numpy(np.float32)
    sample_xy = coords_xz[np.asarray(sample_indices, dtype=np.int32)]
    mask = np.zeros((centers.shape[0], sample_xy.shape[0]), dtype=np.float32)
    for k, center in enumerate(centers):
        d = np.sqrt(np.sum((sample_xy - center[None, :]) ** 2, axis=1))
        local = d <= float(radius_um)
        if not np.any(local):
            local[np.argsort(d)[: min(8, d.size)]] = True
        mask[k, local] = 1.0
    return mask


def init_decoder(
    mask: np.ndarray,
    seed: int,
    *,
    init_mode: str,
    init_scale: float,
    projection_channels: jnp.ndarray | None = None,
    projection_targets: jnp.ndarray | None = None,
    projection_weights: jnp.ndarray | None = None,
    sample_indices: np.ndarray | None = None,
) -> Dict[str, jnp.ndarray]:
    rng = np.random.default_rng(int(seed))
    scale = float(init_scale)
    random_weight = rng.normal(0.0, scale, size=mask.shape).astype(np.float32) * mask
    if init_mode == "random":
        weight = random_weight
    elif init_mode == "tied_input":
        if projection_channels is None or projection_targets is None or projection_weights is None or sample_indices is None:
            raise ValueError("tied_input decoder initialization requires projection arrays and sample_indices.")
        channels = np.asarray(jax.device_get(projection_channels), dtype=np.int64)
        targets = np.asarray(jax.device_get(projection_targets), dtype=np.int64)
        proj_w = np.asarray(jax.device_get(projection_weights), dtype=np.float32)
        sample = np.asarray(sample_indices, dtype=np.int64)
        lookup_size = int(max(np.max(targets) if targets.size else 0, np.max(sample) if sample.size else 0) + 1)
        sample_lookup = np.full((lookup_size,), -1, dtype=np.int64)
        sample_lookup[sample] = np.arange(sample.size, dtype=np.int64)
        weight = np.zeros_like(mask, dtype=np.float32)
        valid = (targets >= 0) & (targets < lookup_size)
        valid &= sample_lookup[targets] >= 0
        if np.any(valid):
            np.add.at(weight, (channels[valid], sample_lookup[targets[valid]]), proj_w[valid])
        weight *= mask.astype(np.float32, copy=False)
        row_norm = np.sqrt(np.sum(weight * weight, axis=1, keepdims=True))
        has_tied = row_norm[:, 0] > 1.0e-8
        weight = np.where(has_tied[:, None], scale * weight / np.maximum(row_norm, 1.0e-8), random_weight)
    else:
        raise ValueError(f"Unknown decoder init mode: {init_mode}")
    return {
        "weight": jnp.asarray(weight, dtype=jnp.float32),
        "bias": jnp.zeros((mask.shape[0],), dtype=jnp.float32),
    }


def simulate_rate_features_with_drive(
    recurrent_weights: jnp.ndarray,
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    window_batch: WindowBatch,
    frame_inputs_ti: jnp.ndarray,
    projection_channels: jnp.ndarray,
    projection_targets: jnp.ndarray,
    projection_weights: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    batch_size = int(window_batch.event_indices.shape[0])
    if batch_size != 1:
        raise ValueError(f"Expected batch_size=1, got {batch_size}.")
    state = initial_state(constants, batch_size, event_capacity=spec.max_events)
    sampled_count = int(spec.sample_neuron_indices.shape[0])
    state["rate_trace"] = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
    frame_acc0 = jnp.zeros((batch_size, int(spec.frames_per_window), sampled_count), dtype=jnp.float32)
    spike_counts0 = jnp.zeros((int(constants.num_neurons),), dtype=jnp.float32)
    step_inputs = _frame_inputs_to_step_inputs(frame_inputs_ti, spec)
    params = SynapseParams(weights=recurrent_weights)

    def scan_step(carry, step_idx):
        state, frame_acc, spike_sum, sampled_spike_sum, spike_counts = carry
        event_batch, event_row, event_value, event_count = build_step_events(
            state,
            window_batch,
            step_idx,
            constants,
            spec,
        )
        updates, _ = apply_event_updates(
            event_batch,
            event_row,
            event_value,
            event_count,
            params,
            spec,
            (batch_size, int(spec.csr_shape[1])),
        )
        syn_updates = updates.reshape((batch_size, constants.num_receptors, constants.num_neurons))
        membrane_drive = _structured_external_drive(
            step_inputs[step_idx],
            projection_channels,
            projection_targets,
            projection_weights,
            num_neurons=int(constants.num_neurons),
        )
        state, spikes = glif_step(constants, state, syn_updates, membrane_input=membrane_drive[None, :])
        write_slot = state["buffer_step"]
        state = dict(state)
        spike_batch, spike_row, spike_value, spike_count = build_events(
            jax.lax.stop_gradient(spikes),
            max_events=spec.max_events,
        )
        state["event_batch_ring"] = state["event_batch_ring"].at[write_slot].set(spike_batch)
        state["event_row_ring"] = state["event_row_ring"].at[write_slot].set(spike_row)
        state["event_value_ring"] = state["event_value_ring"].at[write_slot].set(spike_value)
        state["event_count_ring"] = state["event_count_ring"].at[write_slot].set(spike_count)
        state["buffer_step"] = (state["buffer_step"] + 1) % (constants.recurrent_max_delay + 1)

        sampled_spikes = spikes[:, spec.sample_neuron_indices]
        spike_rates = sampled_spikes / spec.dt_sec
        updated_trace = (
            spec.rate_filter_alpha * state["rate_trace"]
            + (1.0 - spec.rate_filter_alpha) * spike_rates
        )
        active = step_idx >= spec.warmup_steps
        state["rate_trace"] = jnp.where(active, updated_trace, state["rate_trace"])
        frame_idx = spec.frame_step_index[step_idx]
        frame_valid = frame_idx >= 0
        safe_idx = jnp.maximum(frame_idx, 0)
        add_value = jnp.where(frame_valid, state["rate_trace"], jnp.zeros_like(state["rate_trace"]))
        frame_acc = frame_acc.at[:, safe_idx, :].add(add_value)
        spike_sum = spike_sum + jnp.sum(spikes)
        sampled_spike_sum = sampled_spike_sum + jnp.sum(sampled_spikes)
        spike_counts = spike_counts + spikes[0]
        return (state, frame_acc, spike_sum, sampled_spike_sum, spike_counts), None

    final, _ = jax.lax.scan(
        jax.checkpoint(scan_step),
        (state, frame_acc0, jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32), spike_counts0),
        jnp.arange(int(spec.total_steps), dtype=jnp.int32),
    )
    _, frame_acc, spike_sum, sampled_spike_sum, spike_counts = final
    features = frame_acc / spec.frame_counts[None, :, None] / spec.rate_scale
    return features, spike_sum, sampled_spike_sum, spike_counts


def projected_weights(gain_raw: jnp.ndarray, base_weights: jnp.ndarray) -> jnp.ndarray:
    return jnp.sign(base_weights) * jnp.abs(base_weights) * jax.nn.softplus(gain_raw)


def segment_budget(values: jnp.ndarray, indices: jnp.ndarray, size: int) -> jnp.ndarray:
    return jnp.zeros((int(size),), dtype=jnp.float32).at[indices].add(jnp.abs(values))


def make_steps(
    *,
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    empty_batch: WindowBatch,
    base_weights: jnp.ndarray,
    decoder_mask: jnp.ndarray,
    projection_channels: jnp.ndarray,
    projection_targets: jnp.ndarray,
    projection_weights: jnp.ndarray,
    source_indices: jnp.ndarray,
    target_indices: jnp.ndarray,
    distances: jnp.ndarray,
    original_input_budget: jnp.ndarray,
    original_output_budget: jnp.ndarray,
    original_wire_cost: float,
    wire_budget_factor: float,
    args: argparse.Namespace,
):
    mask = jnp.asarray(decoder_mask, dtype=jnp.float32)
    duration_s = max(float(spec.total_steps) * float(spec.dt_sec), float(spec.dt_sec))
    sampled_count = int(spec.sample_neuron_indices.shape[0])
    n_neurons = int(constants.num_neurons)
    wire_target = jnp.asarray(float(original_wire_cost) * float(wire_budget_factor), dtype=jnp.float32)

    def loss_fn(params: Dict[str, Any], frame_inputs_ti: jnp.ndarray, target_tc: jnp.ndarray):
        weights = projected_weights(params["gain_raw"], base_weights)
        features_bts, spike_sum, sampled_spike_sum, _ = simulate_rate_features_with_drive(
            weights,
            constants,
            spec,
            empty_batch,
            frame_inputs_ti,
            projection_channels,
            projection_targets,
            projection_weights,
        )
        rates_ts = features_bts[0]
        decoder_weight = params["decoder"]["weight"] * mask
        pred_tc = rates_ts @ decoder_weight.T + params["decoder"]["bias"][None, :]
        mse = jnp.mean(jnp.square(pred_tc - target_tc))
        target_power = jnp.mean(jnp.square(target_tc)) + 1.0e-6
        recon = mse / target_power
        sampled_rate_hz = sampled_spike_sum / (duration_s * float(max(1, sampled_count)))
        network_rate_hz = spike_sum / (duration_s * float(max(1, n_neurons)))
        spike_loss = sampled_rate_hz / max(float(args.target_rate_hz), 1.0e-6)
        homeostasis = jnp.square(sampled_rate_hz - float(args.target_rate_hz)) / max(float(args.target_rate_hz) ** 2, 1.0e-6)
        decoder_l2 = jnp.mean(jnp.square(decoder_weight))
        gain_l2 = jnp.mean(jnp.square(jax.nn.softplus(params["gain_raw"]) - 1.0))
        input_budget = segment_budget(weights, target_indices, n_neurons)
        output_budget = segment_budget(weights, source_indices, n_neurons)
        input_budget_l2 = jnp.mean(jnp.square((input_budget - original_input_budget) / jnp.maximum(original_input_budget, 1.0)))
        output_budget_l2 = jnp.mean(jnp.square((output_budget - original_output_budget) / jnp.maximum(original_output_budget, 1.0)))
        wire_cost = jnp.sum(jnp.abs(weights) * distances)
        wire_over = jax.nn.relu((wire_cost - wire_target) / jnp.maximum(wire_target, 1.0))
        wire_loss = jnp.square(wire_over)
        total = (
            recon
            + float(args.spike_weight) * spike_loss
            + float(args.homeostasis_weight) * homeostasis
            + float(args.decoder_l2_weight) * decoder_l2
            + float(args.gain_l2_weight) * gain_l2
            + float(args.budget_weight) * (input_budget_l2 + output_budget_l2)
            + float(args.wire_weight) * wire_loss
        )
        terms = {
            "loss": total,
            "recon_loss": recon,
            "mse": mse,
            "sampled_rate_hz": sampled_rate_hz,
            "network_rate_hz": network_rate_hz,
            "spike_loss": spike_loss,
            "homeostasis_loss": homeostasis,
            "decoder_l2": decoder_l2,
            "gain_l2": gain_l2,
            "input_budget_l2": input_budget_l2,
            "output_budget_l2": output_budget_l2,
            "wire_cost": wire_cost,
            "wire_target": wire_target,
            "wire_loss": wire_loss,
        }
        return total, terms

    @jax.jit
    def train_step(params: Dict[str, Any], opt_state: AdamState, frame_inputs_ti: jnp.ndarray, target_tc: jnp.ndarray):
        (loss, terms), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, frame_inputs_ti, target_tc)
        grads, grad_norm, nonfinite_count, clip_scale, grad_max_abs = clip_grads(grads, float(args.grad_clip_norm))
        lr = {"default": 0.0, "gain_raw": float(args.recurrent_lr), "decoder": float(args.decoder_lr)}
        new_params, new_opt_state = adam_update(params, grads, opt_state, learning_rate=lr)
        new_params = jax.tree_util.tree_map(lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)), new_params)
        terms = dict(terms)
        terms.update(
            {
                "grad_norm": grad_norm,
                "grad_nonfinite": nonfinite_count,
                "grad_clip_scale": clip_scale,
                "grad_max_abs": grad_max_abs,
            }
        )
        return new_params, new_opt_state, terms

    @jax.jit
    def eval_step(params: Dict[str, Any], frame_inputs_ti: jnp.ndarray, target_tc: jnp.ndarray):
        _, terms = loss_fn(params, frame_inputs_ti, target_tc)
        return terms

    @jax.jit
    def probe_step(params: Dict[str, Any], frame_inputs_ti: jnp.ndarray):
        weights = projected_weights(params["gain_raw"], base_weights)
        features_bts, spike_sum, sampled_spike_sum, spike_counts = simulate_rate_features_with_drive(
            weights,
            constants,
            spec,
            empty_batch,
            frame_inputs_ti,
            projection_channels,
            projection_targets,
            projection_weights,
        )
        return features_bts[0], spike_sum, sampled_spike_sum, spike_counts, weights

    return train_step, eval_step, probe_step


def terms_to_float(terms: Mapping[str, Any]) -> Dict[str, float]:
    return {key: float(np.asarray(jax.device_get(value))) for key, value in terms.items()}


def evaluate_windows(eval_step, params: Dict[str, Any], windows: np.ndarray, indices: Sequence[int]) -> Dict[str, float]:
    rows = []
    for idx in indices:
        arr = jnp.asarray(windows[int(idx)], dtype=jnp.float32)
        rows.append(terms_to_float(eval_step(params, arr, arr)))
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def make_probe_inputs(channel_df: pd.DataFrame, *, window_frames: int, repeats: int) -> Tuple[np.ndarray, np.ndarray]:
    orientations = np.sort(channel_df["orientation_deg"].unique().astype(np.float32))
    probes = []
    labels = []
    for _rep in range(int(repeats)):
        for theta in orientations:
            frame = np.zeros((int(channel_df.shape[0]),), dtype=np.float32)
            frame[np.isclose(channel_df["orientation_deg"].to_numpy(np.float32), theta)] = 1.0
            seq = np.repeat(frame[None, :], int(window_frames), axis=0)
            probes.append(seq)
            labels.append(float(theta))
    return np.asarray(probes, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def evaluate_orientation_probe(
    probe_step,
    params: Dict[str, Any],
    probe_inputs: np.ndarray,
    probe_labels: np.ndarray,
    *,
    sample_indices: np.ndarray,
    coords_df: pd.DataFrame,
) -> pd.DataFrame:
    responses = []
    for seq in probe_inputs:
        features_ts, *_ = probe_step(params, jnp.asarray(seq, dtype=jnp.float32))
        responses.append(np.asarray(jax.device_get(features_ts), dtype=np.float32).mean(axis=0))
    responses = np.asarray(responses, dtype=np.float32)
    labels = np.asarray(probe_labels, dtype=np.float32)
    unique = np.sort(np.unique(labels))
    tuning = []
    for theta in unique:
        tuning.append(responses[np.isclose(labels, theta)].mean(axis=0))
    tuning = np.asarray(tuning, dtype=np.float32)
    baseline = np.min(tuning, axis=0, keepdims=True)
    positive = np.maximum(tuning - baseline, 0.0)
    theta_rad = np.deg2rad(unique)
    vec = np.sum(positive * np.exp(2j * theta_rad[:, None]), axis=0)
    denom = np.sum(positive, axis=0) + 1.0e-8
    pref = (0.5 * np.rad2deg(np.angle(vec)) + 180.0) % 180.0
    osi = np.abs(vec) / denom
    peak = unique[np.argmax(tuning, axis=0)]
    rows = coords_df.iloc[np.asarray(sample_indices, dtype=np.int32)].reset_index(drop=True).copy()
    rows["sample_index"] = np.asarray(sample_indices, dtype=np.int32)
    rows["pref_orientation_deg"] = pref.astype(np.float32)
    rows["peak_orientation_deg"] = peak.astype(np.float32)
    rows["osi_proxy"] = osi.astype(np.float32)
    rows["mean_probe_rate_feature"] = tuning.mean(axis=0).astype(np.float32)
    return rows


def local_orientation_homogeneity(probe_df: pd.DataFrame, radius_um: float = 150.0) -> float:
    xy = probe_df[["x", "z"]].to_numpy(np.float32)
    theta = np.deg2rad(probe_df["pref_orientation_deg"].to_numpy(np.float32))
    vals = []
    for i in range(xy.shape[0]):
        d = np.sqrt(np.sum((xy - xy[i]) ** 2, axis=1))
        m = (d > 0.0) & (d <= float(radius_um))
        if np.any(m):
            vals.append(float(np.mean(np.cos(2.0 * (theta[m] - theta[i])))))
    return float(np.mean(vals)) if vals else float("nan")


def wiring_stats(weights: np.ndarray, table: CsrEdgeTable) -> Dict[str, float]:
    abs_w = np.abs(np.asarray(weights, dtype=np.float64))
    dist = np.asarray(table.distance_um, dtype=np.float64)
    added = np.asarray(table.is_added, dtype=bool)
    total_abs = float(np.sum(abs_w))
    out = {
        "edges": int(abs_w.size),
        "added_edges": int(np.sum(added)),
        "total_abs_weight": total_abs,
        "wire_cost_abs_um": float(np.sum(abs_w * dist)),
        "weighted_mean_distance_um": float(np.sum(abs_w * dist) / max(total_abs, 1.0e-12)),
        "unweighted_mean_distance_um": float(np.mean(dist)) if dist.size else float("nan"),
    }
    if np.any(added):
        added_abs = abs_w[added]
        added_dist = dist[added]
        out.update(
            {
                "added_total_abs_weight": float(np.sum(added_abs)),
                "added_weight_fraction": float(np.sum(added_abs) / max(total_abs, 1.0e-12)),
                "added_weighted_mean_distance_um": float(np.sum(added_abs * added_dist) / max(np.sum(added_abs), 1.0e-12)),
            }
        )
    else:
        out.update({"added_total_abs_weight": 0.0, "added_weight_fraction": 0.0, "added_weighted_mean_distance_um": float("nan")})
    return out


def plot_training_curves(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, col, label in [
        (axes[0, 0], "recon_loss", "reconstruction"),
        (axes[0, 1], "sampled_rate_hz", "sampled rate (Hz)"),
        (axes[1, 0], "wire_cost", "wiring cost"),
        (axes[1, 1], "loss", "total loss"),
    ]:
        if col in history:
            ax.plot(history["step"], history[col], lw=1.8)
        ax.set_title(label)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_orientation_map(probe_df: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    sc = ax.scatter(
        probe_df["x"],
        probe_df["z"],
        c=probe_df["pref_orientation_deg"],
        s=12.0 + 70.0 * np.clip(probe_df["osi_proxy"], 0.0, 1.0),
        cmap="hsv",
        vmin=0.0,
        vmax=180.0,
        linewidths=0.0,
        alpha=0.88,
    )
    ax.set_title(title)
    ax.set_xlabel("cortical x (um)")
    ax.set_ylabel("cortical z (um)")
    ax.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("response-derived orientation (deg)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_wiring_distance(base_weights: np.ndarray, final_weights: np.ndarray, table: CsrEdgeTable, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    bins = np.linspace(0.0, max(1.0, float(np.percentile(table.distance_um, 99.5))), 50)
    ax.hist(table.distance_um, bins=bins, weights=np.abs(base_weights), alpha=0.5, label="initial |w|", density=True)
    ax.hist(table.distance_um, bins=bins, weights=np.abs(final_weights), alpha=0.5, label="final |w|", density=True)
    ax.set_title(title)
    ax.set_xlabel("edge distance (um)")
    ax.set_ylabel("weighted density")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_condition(
    condition: str,
    *,
    args: argparse.Namespace,
    out_dir: Path,
    constants: glif3.GlifConstants,
    base_spec: glif3.SimulationSpec,
    base_table: CsrEdgeTable,
    base_csr: CSRSpec,
    coords_df: pd.DataFrame,
    coords_xz: np.ndarray,
    is_excitatory: np.ndarray,
    sample_indices: np.ndarray,
    channel_df: pd.DataFrame,
    feature_windows: np.ndarray,
    projection_channels: jnp.ndarray,
    projection_targets: jnp.ndarray,
    projection_weights: jnp.ndarray,
    decoder_mask: np.ndarray,
) -> Dict[str, Any]:
    condition_dir = out_dir / condition
    condition_dir.mkdir(parents=True, exist_ok=True)
    use_long = condition in {"longer_train", "long_random_frozen"}
    train = condition in {"original_train", "longer_train"}
    if use_long:
        added = build_long_candidate_edges(
            base_table,
            coords_xz,
            is_excitatory,
            add_fanout=int(args.longer_add_fanout),
            length_factor=float(args.longer_length_factor),
            min_distance_um=float(args.longer_min_distance_um),
            init_gain=1.0,
            weight_scale=float(args.longer_weight_scale),
            weight_low_percentile=float(args.longer_weight_low_percentile),
            weight_high_percentile=float(args.longer_weight_high_percentile),
            added_input_budget_fraction=float(args.longer_added_input_budget_fraction),
            seed=int(args.longer_seed),
        )
        table = merge_edge_tables(base_table, added)
    else:
        table = base_table
    csr = edge_table_to_csr(table)
    spec = update_spec_csr(base_spec, csr)
    empty_batch = build_empty_batches(1, total_steps=int(spec.total_steps), max_events_per_step=int(args.max_events_per_step))[0]
    base_weights_np = np.asarray(table.data, dtype=np.float32)
    init_factor = np.ones_like(base_weights_np, dtype=np.float32)
    if np.any(table.is_added):
        init_factor[table.is_added] = float(args.longer_init_gain)
    gain_raw_np = softplus_inverse(init_factor)
    params: Dict[str, Any] = {
        "gain_raw": jnp.asarray(gain_raw_np, dtype=jnp.float32),
        "decoder": init_decoder(
            decoder_mask,
            int(args.decoder_seed),
            init_mode=str(args.decoder_init),
            init_scale=float(args.decoder_init_scale),
            projection_channels=projection_channels,
            projection_targets=projection_targets,
            projection_weights=projection_weights,
            sample_indices=sample_indices,
        ),
    }
    opt_state = init_adam(params)
    source_j = jnp.asarray(table.source, dtype=jnp.int32)
    target_j = jnp.asarray(table.target, dtype=jnp.int32)
    dist_j = jnp.asarray(table.distance_um, dtype=jnp.float32)
    base_weights_j = jnp.asarray(base_weights_np, dtype=jnp.float32)
    original_input_budget = _segment_abs_sum_by_index(jnp.asarray(base_table.data), jnp.asarray(base_table.target), int(constants.num_neurons))
    original_output_budget = _segment_abs_sum_by_index(jnp.asarray(base_table.data), jnp.asarray(base_table.source), int(constants.num_neurons))
    original_wire_cost = float(np.sum(np.abs(base_table.data.astype(np.float64)) * base_table.distance_um.astype(np.float64)))
    wire_factor = float(args.longer_wire_budget_factor) if use_long else 1.0
    train_step, eval_step, probe_step = make_steps(
        constants=constants,
        spec=spec,
        empty_batch=empty_batch,
        base_weights=base_weights_j,
        decoder_mask=jnp.asarray(decoder_mask, dtype=jnp.float32),
        projection_channels=projection_channels,
        projection_targets=projection_targets,
        projection_weights=projection_weights,
        source_indices=source_j,
        target_indices=target_j,
        distances=dist_j,
        original_input_budget=original_input_budget,
        original_output_budget=original_output_budget,
        original_wire_cost=original_wire_cost,
        wire_budget_factor=wire_factor,
        args=args,
    )
    train_indices = list(range(int(args.train_windows)))
    holdout_indices = list(range(int(args.train_windows), int(args.train_windows) + int(args.holdout_windows)))
    history_rows: List[Dict[str, float]] = []
    step = 0
    if train:
        for epoch in range(int(args.epochs)):
            for idx in train_indices:
                arr = jnp.asarray(feature_windows[int(idx)], dtype=jnp.float32)
                params, opt_state, terms = train_step(params, opt_state, arr, arr)
                row = {"epoch": float(epoch + 1), "window": float(idx), "step": float(step)}
                row.update(terms_to_float(terms))
                history_rows.append(row)
                step += 1
            mean_recon = float(np.mean([row["recon_loss"] for row in history_rows[-len(train_indices) :]]))
            mean_rate = float(np.mean([row["sampled_rate_hz"] for row in history_rows[-len(train_indices) :]]))
            print(f"{condition} epoch {epoch + 1}/{args.epochs}: recon={mean_recon:.4g} sampled_rate={mean_rate:.4g}Hz", flush=True)
    else:
        eval_rows = []
        for idx in train_indices:
            arr = jnp.asarray(feature_windows[int(idx)], dtype=jnp.float32)
            eval_rows.append(terms_to_float(eval_step(params, arr, arr)))
        row = {"epoch": 0.0, "window": -1.0, "step": 0.0}
        for key in eval_rows[0]:
            row[key] = float(np.mean([r[key] for r in eval_rows]))
        history_rows.append(row)

    history = pd.DataFrame(history_rows)
    history.to_csv(condition_dir / "training_curve.csv", index=False)
    train_eval = evaluate_windows(eval_step, params, feature_windows, train_indices)
    holdout_eval = evaluate_windows(eval_step, params, feature_windows, holdout_indices)
    probes, labels = make_probe_inputs(channel_df, window_frames=int(args.window_frames), repeats=int(args.probe_repeats))
    probe_df = evaluate_orientation_probe(
        probe_step,
        params,
        probes,
        labels,
        sample_indices=sample_indices,
        coords_df=coords_df,
    )
    probe_df.to_csv(condition_dir / "orientation_probe_response_derived.csv", index=False)
    features_probe0, _, _, _, final_weights_j = probe_step(params, jnp.asarray(probes[0], dtype=jnp.float32))
    del features_probe0
    final_weights = np.asarray(jax.device_get(final_weights_j), dtype=np.float32)
    np.savez_compressed(
        condition_dir / "checkpoint_final.npz",
        gain_raw=np.asarray(jax.device_get(params["gain_raw"]), dtype=np.float32),
        decoder_weight=np.asarray(jax.device_get(params["decoder"]["weight"]), dtype=np.float32),
        decoder_bias=np.asarray(jax.device_get(params["decoder"]["bias"]), dtype=np.float32),
        base_weights=base_weights_np,
        final_weights=final_weights,
        csr_rows=table.rows,
        csr_cols=table.cols,
        csr_source=table.source,
        csr_target=table.target,
        csr_distance_um=table.distance_um,
        csr_is_added=table.is_added,
        sample_indices=np.asarray(sample_indices, dtype=np.int32),
    )
    stats_initial = wiring_stats(base_weights_np * init_factor, table)
    stats_final = wiring_stats(final_weights, table)
    homogeneity = local_orientation_homogeneity(probe_df)
    summary = {
        "condition": condition,
        "trained": bool(train),
        "use_long_candidate_graph": bool(use_long),
        "decoder": {
            "init": str(args.decoder_init),
            "learning_rate": float(args.decoder_lr),
        },
        "train_eval": train_eval,
        "holdout_eval": holdout_eval,
        "orientation_probe": {
            "n_neurons": int(probe_df.shape[0]),
            "mean_osi_proxy": float(probe_df["osi_proxy"].mean()),
            "median_osi_proxy": float(probe_df["osi_proxy"].median()),
            "local_homogeneity_150um": homogeneity,
        },
        "wiring_initial": stats_initial,
        "wiring_final": stats_final,
        "edge_table": {
            "edges": int(table.data.size),
            "base_edges": int(base_table.data.size),
            "added_edges": int(np.sum(table.is_added)),
            "base_length_constant_mle_um": estimate_length_constant(base_table.distance_um),
        },
    }
    (condition_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    plot_training_curves(history, condition_dir / "training_curves.png")
    plot_orientation_map(probe_df, condition_dir / "orientation_probe_map.png", title=condition)
    plot_wiring_distance(base_weights_np * init_factor, final_weights, table, condition_dir / "wiring_distance_weighted.png", title=condition)
    return summary


def write_combined_summary(out_dir: Path, summaries: Sequence[Dict[str, Any]], args: argparse.Namespace) -> None:
    rows = []
    for summary in summaries:
        row = {
            "condition": summary["condition"],
            "trained": summary["trained"],
            "holdout_recon_loss": summary.get("holdout_eval", {}).get("recon_loss", float("nan")),
            "train_recon_loss": summary.get("train_eval", {}).get("recon_loss", float("nan")),
            "sampled_rate_hz": summary.get("holdout_eval", {}).get("sampled_rate_hz", float("nan")),
            "mean_osi_proxy": summary["orientation_probe"]["mean_osi_proxy"],
            "local_homogeneity_150um": summary["orientation_probe"]["local_homogeneity_150um"],
            "weighted_mean_distance_um": summary["wiring_final"]["weighted_mean_distance_um"],
            "added_weight_fraction": summary["wiring_final"]["added_weight_fraction"],
            "edges": summary["wiring_final"]["edges"],
            "added_edges": summary["wiring_final"]["added_edges"],
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "condition_comparison.csv", index=False)
    readme = [
        "# Wiring-Length Reconstruction Training Results",
        "",
        "This run trains sampled Allen-V1 GLIF3 recurrent weights/gains on a local sparse reconstruction task.",
        "The reconstruction target is a synthetic oriented-energy/LGN proxy feature map.",
        "",
        "## Conditions",
        "",
        df.to_markdown(index=False),
        "",
        "## Interpretation Notes",
        "",
        "- `original_train` uses the sampled Allen recurrent CSR only.",
        "- `longer_train` adds distance-decayed long candidate recurrent edges and trains the same objective.",
        "- `long_random_frozen` evaluates the longer candidate graph without training and is an artifact control.",
        "- Orientation values in `orientation_probe_response_derived.csv` come from held-out probe responses, not from SONATA `tuning_angle`.",
        "- These results characterize proxy-input reconstruction; natural-image or movie responses require separate Allen LGN simulations.",
        "",
        "## Run Configuration",
        "",
        "```json",
        json.dumps(vars(args), indent=2, ensure_ascii=False, default=json_default),
        "```",
    ]
    (out_dir / "RESULTS_README.md").write_text("\n".join(readme), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.condition is None:
        conditions = ["original_train", "longer_train", "long_random_frozen"]
    else:
        conditions = list(args.condition)
    valid = {"original_train", "longer_train", "long_random_frozen"}
    bad = [c for c in conditions if c not in valid]
    if bad:
        raise ValueError(f"Unknown conditions {bad}; valid={sorted(valid)}")
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = OUT_ROOT / f"run_{stamp}"
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")

    print(f"Building/loading processed Allen-V1 cache in {args.cache_dir}", flush=True)
    cache_file = build_processed_cache(
        model_config_path=Path(args.model_config).expanduser().resolve(),
        cache_dir=Path(args.cache_dir).expanduser().resolve() / "processed_networks",
        network_sample_size=int(args.network_sample_size),
        network_sample_seed=int(args.network_sample_seed),
        dt_ms=float(args.dt_ms),
        rebuild=bool(args.force_cache_rebuild),
    )
    bundle = build_bundle(cache_file, Path(args.model_config).expanduser().resolve())
    constants = glif3.compute_glif_constants(bundle.processed_data, dt_ms=float(args.dt_ms))
    coords_df = load_selected_node_coords(Path(args.model_config).expanduser().resolve(), np.asarray(bundle.selected_node_ids))
    coords_xz = coords_df[["x", "z"]].to_numpy(np.float32)
    sample_indices = select_l23_excitatory_indices(bundle)
    base_spec, base_csr = build_sim_spec(bundle, sample_indices, args)
    base_table = csr_to_edge_table(base_csr, int(constants.num_neurons), coords_xz, is_added=False)
    channel_df = feature_channel_table(coords_xz, int(args.feature_grid_x), int(args.feature_grid_y), int(args.orientations))
    channel_df.to_csv(output_dir / "feature_channels.csv", index=False)
    total_windows = int(args.train_windows) + int(args.holdout_windows)
    feature_windows = generate_feature_windows(
        channel_df,
        total_windows=total_windows,
        window_frames=int(args.window_frames),
        components=int(args.feature_components),
        seed=int(args.feature_seed),
    )
    np.savez_compressed(output_dir / "feature_windows_lgn_proxy.npz", windows=feature_windows)
    projection_channels, projection_targets, projection_weights = build_local_projection(
        channel_df,
        coords_xz,
        fan_in=int(args.input_fan_in),
        radius_um=float(args.input_radius_um),
        scale=float(args.input_scale),
        seed=int(args.input_seed),
    )
    decoder_mask = build_decoder_mask(channel_df, coords_xz, sample_indices, radius_um=float(args.decoder_radius_um))
    np.savez_compressed(
        output_dir / "masks_and_projection.npz",
        decoder_mask=decoder_mask,
        projection_channels=np.asarray(jax.device_get(projection_channels), dtype=np.int32),
        projection_targets=np.asarray(jax.device_get(projection_targets), dtype=np.int32),
        projection_weights=np.asarray(jax.device_get(projection_weights), dtype=np.float32),
        sample_indices=sample_indices,
    )
    metadata = {
        "cache_file": str(cache_file),
        "num_neurons": int(constants.num_neurons),
        "sampled_readout_neurons": int(sample_indices.shape[0]),
        "base_edges": int(base_table.data.size),
        "base_weighted_mean_distance_um": wiring_stats(base_table.data, base_table)["weighted_mean_distance_um"],
        "base_length_constant_mle_um": estimate_length_constant(base_table.distance_um),
        "feature_channels": int(channel_df.shape[0]),
        "conditions": conditions,
        "note": "Prototype uses synthetic naturalistic oriented-energy/LGN-proxy windows; no SONATA tuning_angle is used for training.",
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)

    summaries = []
    for condition in conditions:
        print(f"Running condition: {condition}", flush=True)
        summaries.append(
            run_condition(
                condition,
                args=args,
                out_dir=output_dir,
                constants=constants,
                base_spec=base_spec,
                base_table=base_table,
                base_csr=base_csr,
                coords_df=coords_df,
                coords_xz=coords_xz,
                is_excitatory=np.asarray(bundle.is_excitatory, dtype=bool),
                sample_indices=sample_indices,
                channel_df=channel_df,
                feature_windows=feature_windows,
                projection_channels=projection_channels,
                projection_targets=projection_targets,
                projection_weights=projection_weights,
                decoder_mask=decoder_mask,
            )
        )
    write_combined_summary(output_dir, summaries, args)
    print(f"Done. Results written to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
