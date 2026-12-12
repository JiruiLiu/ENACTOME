#!/usr/bin/env python
"""Train response-derived orientation-map organization with fixed LGN afferents.

Compare recurrent gain training on the Allen graph with additional long-range
E/I candidate edges. Estimate L2/3E orientation preference from drifting-grating
responses.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _read_cli_option(argv: Sequence[str], option: str) -> Optional[str]:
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
        os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.86")
        os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-enactome")


_configure_runtime_environment(sys.argv[1:])

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


from enactome.paths import PACKAGE_ROOT, OUTPUTS
CORE = PACKAGE_ROOT
HERE = Path(__file__).resolve().parent

import enactome.api as glif3  # noqa: E402
import enactome.studies.allen_v1.lgn as run_LGN  # noqa: E402
from enactome.core import CSRSpec, ScheduleStep, SynapseParams, WindowBatch  # noqa: E402
from enactome.dynamics import apply_event_updates, build_events, build_step_events, glif_step, initial_state  # noqa: E402
from enactome.inputs import (  # noqa: E402
    build_bundle,
    build_spike_cache,
    build_window_batch,
    build_window_events,
    resolve_spike_inputs,
    resolve_virtual_maps,
)
from enactome.studies.allen_v1.orientation.optim import AdamState, adam_update, clip_grads, init_adam  # noqa: E402
from enactome.studies.allen_v1.orientation.stimuli import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_MODEL_CONFIG,
    generate_bkg_spikes,
    generate_drifting_gratings_movie,
    run_lgn,
    write_v1_config,
    write_wrapper_lgn_config,
)
from enactome.studies.allen_v1.orientation.wiring import (  # noqa: E402
    CsrEdgeTable,
    csr_to_edge_table,
    edge_table_to_csr,
    estimate_length_constant,
    merge_edge_tables,
    robust_base_weight_samples,
    scale_added_edges_to_input_budget,
    softplus_inverse,
    wiring_stats,
)
from enactome.weights import merge_csr_specs  # noqa: E402
from enactome.sonata import resolve_sonata_model_paths  # noqa: E402


OUT_ROOT = OUTPUTS / "orientation"


def log(message: str) -> None:
    elapsed = time.strftime("%H:%M:%S")
    print(f"[{elapsed}] {message}", flush=True)


def load_selected_node_coords(model_config: Path, selected_node_ids: np.ndarray, cache_path: Optional[Path] = None) -> pd.DataFrame:
    selected = np.asarray(selected_node_ids, dtype=np.int64)
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_csv(cache_path)
        if "node_id" in cached.columns and cached.shape[0] == selected.size:
            cached_ids = cached["node_id"].to_numpy(np.int64)
            if np.array_equal(cached_ids, selected):
                return cached

    paths = resolve_sonata_model_paths(model_config)
    selected_order = {int(node_id): i for i, node_id in enumerate(selected.tolist())}
    rows: List[Dict[str, float]] = []
    with h5py.File(paths.node_files["v1"], "r") as h5:
        grp = h5["nodes/v1"]
        node_ids = np.asarray(grp["node_id"][:], dtype=np.int64)
        group_ids = np.asarray(grp["node_group_id"][:], dtype=np.int64)
        group_index = np.asarray(grp["node_group_index"][:], dtype=np.int64)
        selected_mask = np.isin(node_ids, selected, assume_unique=False)
        for group_id in np.unique(group_ids[selected_mask]).tolist():
            group_mask = selected_mask & (group_ids == int(group_id))
            positions = np.flatnonzero(group_mask)
            if positions.size == 0:
                continue
            group = grp[str(int(group_id))]
            group_indices = group_index[positions]
            x = np.asarray(group["x"][group_indices], dtype=np.float32)
            y = np.asarray(group["y"][group_indices], dtype=np.float32)
            z = np.asarray(group["z"][group_indices], dtype=np.float32)
            if "tuning_angle" in group:
                tuning = np.asarray(group["tuning_angle"][group_indices], dtype=np.float32)
            else:
                tuning = np.full((positions.size,), np.nan, dtype=np.float32)
            for node_id, xi, yi, zi, ti in zip(node_ids[positions].tolist(), x.tolist(), y.tolist(), z.tolist(), tuning.tolist()):
                rows.append(
                    {
                        "node_id": int(node_id),
                        "x": float(xi),
                        "y": float(yi),
                        "z": float(zi),
                        "tuning_angle": float(ti),
                    }
                )
    if len(rows) != selected.size:
        found = {int(row["node_id"]) for row in rows}
        missing = [int(node_id) for node_id in selected.tolist() if int(node_id) not in found]
        raise RuntimeError(f"Could not load coordinates for {len(missing)} selected V1 nodes; first missing={missing[:5]}")
    rows.sort(key=lambda row: selected_order[int(row["node_id"])])
    df = pd.DataFrame(rows)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
    return df


@dataclass(frozen=True)
class TrialBatchData:
    batch: WindowBatch
    trials: pd.DataFrame
    trial_indices: np.ndarray
    orientation_weight: np.ndarray
    orientations_deg: np.ndarray
    response_mask: np.ndarray
    total_steps: int
    window_duration_ms: float
    response_duration_ms: float
    batch_stats: Dict[str, Any]


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--processed-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--local-cache-copy-dir", type=Path, default=None)
    parser.add_argument("--xla-memory-env", choices=("off", "default"), default="off")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--condition",
        action="append",
        choices=("current_untrained", "current_loss_train", "long_ei_untrained", "long_ei_loss_train"),
        default=None,
    )

    parser.add_argument("--n-directions", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--train-repeat-count", type=int, default=1)
    parser.add_argument("--width", type=int, default=240)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--frame-rate-hz", type=float, default=60.0)
    parser.add_argument("--baseline-ms", type=float, default=500.0)
    parser.add_argument("--stim-ms", type=float, default=2500.0)
    parser.add_argument("--response-latency-ms", type=float, default=250.0)
    parser.add_argument("--response-window-ms", type=float, default=2250.0)
    parser.add_argument("--spatial-frequency-cpd", type=float, default=0.04)
    parser.add_argument("--temporal-frequency-hz", type=float, default=2.0)
    parser.add_argument("--pixels-per-degree", type=float, default=10.0)
    parser.add_argument("--contrast", type=float, default=1.0)
    parser.add_argument("--random-seed", type=int, default=2026072901)
    parser.add_argument("--lgn-batch-size", type=int, default=256)
    parser.add_argument("--lgn-spike-workers", type=int, default=8)
    parser.add_argument("--full-lgn", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--bkg-rate-hz", type=float, default=1000.0)

    parser.add_argument("--dt-ms", type=float, default=1.0)
    parser.add_argument("--v1-dt-ms", type=float, default=None)
    parser.add_argument("--rate-tau-ms", type=float, default=50.0)
    parser.add_argument("--rate-scale", type=float, default=100.0)
    parser.add_argument("--response-rate-mode", choices=("spike_count", "filtered"), default="spike_count")
    parser.add_argument("--event-capacity", type=int, default=32768)
    parser.add_argument("--max-events-per-step", type=int, default=4096)
    parser.add_argument("--edge-block-size", type=int, default=256)
    parser.add_argument("--max-l23e-readout", type=int, default=1024)
    parser.add_argument("--l23e-readout-seed", type=int, default=2026072902)
    parser.add_argument("--l23e-readout-mode", choices=("spread", "random"), default="spread")
    parser.add_argument("--max-train-trials", type=int, default=0)
    parser.add_argument("--max-eval-trials", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=1)
    parser.add_argument("--skip-initial-eval", action="store_true")
    parser.add_argument("--recurrent-lr", type=float, default=2.0e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--recurrent-event-stop-gradient", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--op-smooth-weight", type=float, default=1.0)
    parser.add_argument("--op-diversity-weight", type=float, default=0.20)
    parser.add_argument("--local-op-diversity-weight", type=float, default=0.0)
    parser.add_argument("--osi-weight", type=float, default=0.10)
    parser.add_argument("--target-osi", type=float, default=0.25)
    parser.add_argument("--rate-homeostasis-weight", type=float, default=2.0e-2)
    parser.add_argument("--target-rate-hz", type=float, default=5.0)
    parser.add_argument("--silent-rate-hz", type=float, default=0.1)
    parser.add_argument("--silent-weight", type=float, default=1.0e-2)
    parser.add_argument("--gain-l2-weight", type=float, default=1.0e-4)
    parser.add_argument("--budget-weight", type=float, default=2.0e-4)
    parser.add_argument("--wire-budget-weight", type=float, default=1.0e-3)

    parser.add_argument("--neighbor-radius-um", type=float, default=120.0)
    parser.add_argument("--neighbor-k", type=int, default=8)
    parser.add_argument("--neighbor-sigma-um", type=float, default=80.0)
    parser.add_argument("--local-diversity-radius-um", type=float, default=350.0)
    parser.add_argument("--local-diversity-k", type=int, default=64)
    parser.add_argument("--local-diversity-sigma-um", type=float, default=220.0)

    parser.add_argument("--longer-edge-scope", choices=("all", "l23_to_l23", "l23e_to_l23e", "l23e_to_l23", "l23i_to_l23e"), default="l23_to_l23")
    parser.add_argument("--longer-add-fanout", type=int, default=16)
    parser.add_argument("--longer-length-factor", type=float, default=3.0)
    parser.add_argument("--longer-min-distance-um", type=float, default=150.0)
    parser.add_argument("--longer-init-gain", type=float, default=0.05)
    parser.add_argument("--longer-weight-scale", type=float, default=0.35)
    parser.add_argument("--longer-weight-low-percentile", type=float, default=25.0)
    parser.add_argument("--longer-weight-high-percentile", type=float, default=95.0)
    parser.add_argument("--longer-added-edge-max-abs", type=float, default=0.0)
    parser.add_argument("--longer-added-input-budget-fraction", type=float, default=0.25)
    parser.add_argument("--longer-wire-budget-factor", type=float, default=2.0)
    parser.add_argument("--longer-reallocate-base-budget", action="store_true")
    parser.add_argument("--longer-base-scale", type=float, default=-1.0)
    parser.add_argument("--longer-seed", type=int, default=2026072903)

    parser.add_argument("--op-field-grid-size", type=int, default=96)
    parser.add_argument("--op-field-smooth-sigma", type=float, default=1.0)
    parser.add_argument("--open-images", action="store_true", help="Best-effort xdg-open of summary figures after the run.")
    args = parser.parse_args()
    if args.v1_dt_ms is None:
        args.v1_dt_ms = float(args.dt_ms)
    orientation_bins = np.unique(np.round(np.linspace(0.0, 360.0, int(args.n_directions), endpoint=False) % 180.0, decimals=6))
    if orientation_bins.size < 3:
        parser.error(
            f"--n-directions={args.n_directions} gives only {orientation_bins.size} unique 0-180 deg orientation bins; "
            "response-derived OP training needs at least 3, use --n-directions 8 or larger."
        )
    return args


def local_processed_cache_path(source: Path, cache_dir: Optional[Path]) -> Path:
    if cache_dir is None or str(cache_dir) == "":
        return Path(source).expanduser()
    source = Path(source).expanduser().resolve()
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        log(f"Checking processed cache metadata: {source}")
        stat = source.stat()
    except OSError:
        log(f"Could not stat processed cache, using source path directly: {source}")
        return source
    local_name = f"{source.stem}.{int(stat.st_size)}.{int(stat.st_mtime_ns)}{source.suffix}"
    local = cache_dir / local_name
    if local.exists() and int(local.stat().st_size) == int(stat.st_size):
        return local
    tmp = local.with_suffix(local.suffix + f".{os.getpid()}.tmp")
    log(f"Copying processed cache to local scratch: {source} -> {local}")
    shutil.copy2(source, tmp)
    os.replace(tmp, local)
    return local


def select_l23e_indices(bundle: Any) -> np.ndarray:
    labels = np.char.lower(np.asarray(bundle.layer_labels).astype(str))
    is_l23 = (np.char.find(labels, "l23") >= 0) | (np.char.find(labels, "l2/3") >= 0) | (np.char.find(labels, "2/3") >= 0)
    sample = np.flatnonzero(np.asarray(bundle.is_excitatory, dtype=bool) & is_l23).astype(np.int32)
    if sample.size == 0:
        sample = np.asarray(bundle.excitatory_indices, dtype=np.int32)
    return sample


def subsample_spread(sample_indices: np.ndarray, sample_coords: np.ndarray, *, max_count: int, seed: int, mode: str) -> np.ndarray:
    sample_indices = np.asarray(sample_indices, dtype=np.int32)
    sample_coords = np.asarray(sample_coords, dtype=np.float32)
    if int(max_count) <= 0 or sample_indices.size <= int(max_count):
        return sample_indices
    rng = np.random.default_rng(int(seed))
    if str(mode) == "random":
        return np.sort(rng.choice(sample_indices, size=int(max_count), replace=False).astype(np.int32))

    finite = np.isfinite(sample_coords).all(axis=1)
    if not np.all(finite):
        valid_pos = np.flatnonzero(finite)
        if valid_pos.size < int(max_count):
            return sample_indices[: int(max_count)]
        coords = sample_coords[valid_pos].astype(np.float64)
        source_indices = sample_indices[valid_pos]
    else:
        coords = sample_coords.astype(np.float64)
        source_indices = sample_indices
    start = int(rng.integers(0, coords.shape[0]))
    chosen = [start]
    min_d2 = np.sum((coords - coords[start][None, :]) ** 2, axis=1)
    min_d2[start] = -1.0
    while len(chosen) < int(max_count):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((coords - coords[nxt][None, :]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[np.asarray(chosen, dtype=np.int32)] = -1.0
    return np.sort(source_indices[np.asarray(chosen, dtype=np.int32)]).astype(np.int32)


def build_recurrent_virtual_csrs(bundle: Any) -> Tuple[CSRSpec, CSRSpec]:
    processed = bundle.processed_data
    recurrent = glif3.build_fused_csr_spec(
        processed.connectivity.csr_triplets,
        {},
        prefix=("network", "recurrent_conn"),
        num_sources=int(processed.population.num_neurons),
        num_targets=int(processed.population.num_neurons),
        num_receptors=int(processed.connectivity.num_receptors),
        max_delay=int(processed.connectivity.recurrent_max_delay),
    )
    virtual = glif3.build_fused_csr_spec(
        processed.connectivity.virtual_csr_triplets,
        {},
        prefix=("network", "virtual_conn"),
        num_sources=len(processed.connectivity.virtual_id_list),
        num_targets=int(processed.population.num_neurons),
        num_receptors=int(processed.connectivity.num_receptors),
        max_delay=int(processed.connectivity.virtual_max_delay),
    )
    return recurrent, virtual


def build_neighbor_pairs(coords_xz: np.ndarray, *, radius_um: float, k: int, sigma_um: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.asarray(coords_xz, dtype=np.float32)
    if coords.shape[0] < 2 or int(k) <= 0 or float(radius_um) <= 0.0:
        return np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.float32)
    pair_i: List[int] = []
    pair_j: List[int] = []
    pair_w: List[float] = []
    sigma2 = max(float(sigma_um) ** 2, 1.0)
    for i in range(coords.shape[0]):
        d = np.sqrt(np.sum((coords - coords[i][None, :]) ** 2, axis=1))
        order = np.argsort(d, kind="stable")
        chosen = [int(j) for j in order.tolist() if int(j) != i and float(d[int(j)]) <= float(radius_um)]
        if not chosen:
            chosen = [int(j) for j in order.tolist() if int(j) != i][: int(k)]
        else:
            chosen = chosen[: int(k)]
        for j in chosen:
            pair_i.append(int(i))
            pair_j.append(int(j))
            pair_w.append(float(math.exp(-(float(d[j]) ** 2) / (2.0 * sigma2))))
    if not pair_i:
        return np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.float32)
    return np.asarray(pair_i, dtype=np.int32), np.asarray(pair_j, dtype=np.int32), np.asarray(pair_w, dtype=np.float32)


def receptor_for_typed_pair(source_is_exc: bool, target_is_exc: bool) -> int:
    if bool(source_is_exc) and bool(target_is_exc):
        return 0
    if (not bool(source_is_exc)) and bool(target_is_exc):
        return 1
    if bool(source_is_exc) and (not bool(target_is_exc)):
        return 2
    return 3


def layer_scope_masks(bundle: Any, scope: str) -> Tuple[np.ndarray, np.ndarray]:
    n = int(np.asarray(bundle.is_excitatory).shape[0])
    all_mask = np.ones((n,), dtype=bool)
    exc = np.asarray(bundle.is_excitatory, dtype=bool)
    labels = np.char.lower(np.asarray(bundle.layer_labels).astype(str))
    l23 = (np.char.find(labels, "l23") >= 0) | (np.char.find(labels, "l2/3") >= 0) | (np.char.find(labels, "2/3") >= 0)
    l23e = l23 & exc
    l23i = l23 & (~exc)
    if str(scope) == "all":
        return all_mask, all_mask
    if str(scope) == "l23_to_l23":
        return l23, l23
    if str(scope) == "l23e_to_l23e":
        return l23e, l23e
    if str(scope) == "l23e_to_l23":
        return l23e, l23
    if str(scope) == "l23i_to_l23e":
        return l23i, l23e
    raise ValueError(f"Unknown long-edge scope: {scope}")


def scaled_edge_table(table: CsrEdgeTable, scale: float) -> CsrEdgeTable:
    return CsrEdgeTable(
        rows=table.rows,
        cols=table.cols,
        data=(np.asarray(table.data, dtype=np.float32) * float(scale)).astype(np.float32, copy=False),
        source=table.source,
        target=table.target,
        delay=table.delay,
        receptor=table.receptor,
        distance_um=table.distance_um,
        is_added=table.is_added,
        shape=table.shape,
    )


def sort_edge_table_for_csr(table: CsrEdgeTable) -> CsrEdgeTable:
    """Keep edge metadata in the same order as the fused CSR value vector."""
    if table.rows.size <= 1 or bool(np.all(table.rows[1:] >= table.rows[:-1])):
        return table
    order = np.lexsort((table.cols, table.rows))
    return CsrEdgeTable(
        rows=np.asarray(table.rows[order], dtype=np.int32),
        cols=np.asarray(table.cols[order], dtype=np.int32),
        data=np.asarray(table.data[order], dtype=np.float32),
        source=np.asarray(table.source[order], dtype=np.int32),
        target=np.asarray(table.target[order], dtype=np.int32),
        delay=np.asarray(table.delay[order], dtype=np.int32),
        receptor=np.asarray(table.receptor[order], dtype=np.int32),
        distance_um=np.asarray(table.distance_um[order], dtype=np.float32),
        is_added=np.asarray(table.is_added[order], dtype=bool),
        shape=table.shape,
    )


def build_long_ei_candidate_edges(
    base: CsrEdgeTable,
    coords_xz: np.ndarray,
    is_excitatory: np.ndarray,
    *,
    allowed_source_mask: np.ndarray,
    allowed_target_mask: np.ndarray,
    add_fanout: int,
    length_factor: float,
    min_distance_um: float,
    init_gain: float,
    weight_scale: float,
    weight_low_percentile: float,
    weight_high_percentile: float,
    edge_max_abs: float,
    added_input_budget_fraction: float,
    seed: int,
) -> Tuple[CsrEdgeTable, Dict[str, Any]]:
    coords = np.asarray(coords_xz, dtype=np.float32)
    n = int(coords.shape[0])
    is_exc = np.asarray(is_excitatory, dtype=bool)
    allowed_source = np.asarray(allowed_source_mask, dtype=bool)
    allowed_target = np.asarray(allowed_target_mask, dtype=bool)
    if allowed_source.shape[0] != n or allowed_target.shape[0] != n:
        raise ValueError("Long-edge source/target masks do not match network size.")
    if int(add_fanout) <= 0 or float(added_input_budget_fraction) <= 0.0:
        return (
            CsrEdgeTable(
                rows=np.zeros((0,), dtype=np.int32),
                cols=np.zeros((0,), dtype=np.int32),
                data=np.zeros((0,), dtype=np.float32),
                source=np.zeros((0,), dtype=np.int32),
                target=np.zeros((0,), dtype=np.int32),
                delay=np.zeros((0,), dtype=np.int32),
                receptor=np.zeros((0,), dtype=np.int32),
                distance_um=np.zeros((0,), dtype=np.float32),
                is_added=np.zeros((0,), dtype=bool),
                shape=base.shape,
            ),
            {"added_edges": 0, "reason": "disabled"},
        )

    existing = set((int(s), int(t), int(r), int(d)) for s, t, r, d in zip(base.source, base.target, base.receptor, base.delay))
    base_ell = estimate_length_constant(base.distance_um)
    ell = max(1.0, float(length_factor) * float(base_ell))
    rng = np.random.default_rng(int(seed))
    delay_by_receptor: Dict[int, np.ndarray] = {}
    weight_by_receptor: Dict[int, np.ndarray] = {}
    for receptor in range(4):
        mask = np.asarray(base.receptor, dtype=np.int32) == int(receptor)
        delay_by_receptor[receptor] = np.asarray(base.delay[mask], dtype=np.int32) if np.any(mask) else np.asarray([1], dtype=np.int32)
        samples = robust_base_weight_samples(
            base.data[mask] if np.any(mask) else base.data,
            low_percentile=float(weight_low_percentile),
            high_percentile=float(weight_high_percentile),
        )
        weight_by_receptor[receptor] = np.abs(np.asarray(samples, dtype=np.float32))

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    sources: List[int] = []
    targets: List[int] = []
    delays: List[int] = []
    receptors: List[int] = []
    distances: List[float] = []

    all_nodes = np.arange(n, dtype=np.int32)
    for source in all_nodes[allowed_source].tolist():
        delta = coords - coords[int(source)][None, :]
        d = np.sqrt(np.sum(delta * delta, axis=1))
        valid = (all_nodes != int(source)) & allowed_target & (d >= float(min_distance_um))
        if not np.any(valid):
            continue
        prob = np.exp(-d.astype(np.float64) / float(ell)) * valid.astype(np.float64)
        prob_sum = float(np.sum(prob))
        if prob_sum <= 0.0:
            continue
        prob /= prob_sum
        count = min(int(add_fanout), int(np.count_nonzero(valid)))
        chosen = rng.choice(all_nodes, size=count, replace=False, p=prob)
        for target in np.asarray(chosen, dtype=np.int32).tolist():
            receptor = receptor_for_typed_pair(bool(is_exc[int(source)]), bool(is_exc[int(target)]))
            delay = int(rng.choice(delay_by_receptor[int(receptor)]))
            key = (int(source), int(target), int(receptor), int(delay))
            if key in existing:
                continue
            existing.add(key)
            sign = 1.0 if bool(is_exc[int(source)]) else -1.0
            magnitude = float(rng.choice(weight_by_receptor[int(receptor)])) * float(weight_scale) * float(init_gain)
            if float(edge_max_abs) > 0.0:
                magnitude = min(magnitude, float(edge_max_abs))
            rows.append((int(delay) - 1) * n + int(source))
            cols.append(int(receptor) * n + int(target))
            data.append(float(sign) * abs(float(magnitude)))
            sources.append(int(source))
            targets.append(int(target))
            delays.append(int(delay))
            receptors.append(int(receptor))
            distances.append(float(d[int(target)]))

    if not rows:
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_f = np.zeros((0,), dtype=np.float32)
        return (
            CsrEdgeTable(empty_i, empty_i, empty_f, empty_i, empty_i, empty_i, empty_i, empty_f, np.zeros((0,), dtype=bool), base.shape),
            {"added_edges": 0, "reason": "all sampled candidates already existed"},
        )

    data_arr = np.asarray(data, dtype=np.float32)
    source_arr = np.asarray(sources, dtype=np.int32)
    target_arr = np.asarray(targets, dtype=np.int32)
    data_arr = scale_added_edges_to_input_budget(
        data_arr,
        source_arr,
        target_arr,
        base=base,
        is_excitatory=is_exc,
        fraction=float(added_input_budget_fraction),
    )
    added = CsrEdgeTable(
        rows=np.asarray(rows, dtype=np.int32),
        cols=np.asarray(cols, dtype=np.int32),
        data=data_arr.astype(np.float32, copy=False),
        source=source_arr,
        target=target_arr,
        delay=np.asarray(delays, dtype=np.int32),
        receptor=np.asarray(receptors, dtype=np.int32),
        distance_um=np.asarray(distances, dtype=np.float32),
        is_added=np.ones((len(rows),), dtype=bool),
        shape=base.shape,
    )
    sizes = {key: int(np.asarray(getattr(added, key)).shape[0]) for key in ("rows", "cols", "data", "source", "target", "delay", "receptor", "distance_um", "is_added")}
    if len(set(sizes.values())) != 1:
        raise RuntimeError(f"Internal long-edge table size mismatch: {sizes}")
    meta = {
        "added_edges": int(added.data.size),
        "scope": "recurrent_ei",
        "length_factor": float(length_factor),
        "base_length_constant_mle_um": float(base_ell),
        "candidate_length_constant_um": float(ell),
        "min_distance_um": float(min_distance_um),
        "init_gain": float(init_gain),
        "weight_scale": float(weight_scale),
        "added_input_budget_fraction": float(added_input_budget_fraction),
        "weighted_mean_distance_um": float(np.sum(np.abs(added.data.astype(np.float64)) * added.distance_um.astype(np.float64)) / max(np.sum(np.abs(added.data.astype(np.float64))), 1.0e-12)),
        "e_source_edges": int(np.count_nonzero(is_exc[added.source])),
        "i_source_edges": int(np.count_nonzero(~is_exc[added.source])),
    }
    return added, meta


def make_op_design(trials: pd.DataFrame, trial_indices: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    used = trials.iloc[np.asarray(trial_indices, dtype=np.int32)].reset_index(drop=True).copy()
    orientations = np.sort(used["orientation_deg"].to_numpy(np.float32))
    orientations = np.unique(np.round(orientations.astype(np.float64), decimals=6)).astype(np.float32)
    if orientations.size < 3:
        raise ValueError("Need at least three orientations for response-derived OP training.")
    weights = np.zeros((int(orientations.size), int(used.shape[0])), dtype=np.float32)
    values = used["orientation_deg"].to_numpy(np.float32)
    for k, theta in enumerate(orientations.tolist()):
        mask = np.isclose(values, float(theta))
        if not np.any(mask):
            raise RuntimeError(f"Empty orientation bin {theta}")
        weights[k, mask] = 1.0 / float(np.count_nonzero(mask))
    return used, weights, orientations


def limit_trials_balanced(trials: pd.DataFrame, indices: np.ndarray, max_trials: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int32)
    if int(max_trials) <= 0 or indices.size <= int(max_trials):
        return indices
    used = trials.iloc[indices]
    orientations = np.sort(np.unique(np.round(used["orientation_deg"].to_numpy(np.float64), decimals=6)))
    if int(max_trials) < int(orientations.size):
        raise ValueError(f"max_trials={max_trials} is smaller than the number of orientations={orientations.size}.")
    per = int(max_trials) // int(orientations.size)
    extra = int(max_trials) - per * int(orientations.size)
    chosen: List[int] = []
    for k, theta in enumerate(orientations.tolist()):
        local = indices[np.isclose(trials.iloc[indices]["orientation_deg"].to_numpy(np.float64), float(theta))]
        take = min(local.size, per + (1 if k < extra else 0))
        chosen.extend(int(v) for v in local[:take].tolist())
    return np.asarray(sorted(chosen), dtype=np.int32)


def select_train_eval_indices(trials: pd.DataFrame, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    repeats = trials["repeat"].to_numpy(np.int32)
    train_repeat_count = int(args.train_repeat_count)
    if train_repeat_count <= 0:
        train_idx = trials.index.to_numpy(np.int32)
    else:
        train_idx = trials.index[repeats < train_repeat_count].to_numpy(np.int32)
    if train_idx.size == 0:
        raise ValueError("No training grating trials selected. Increase --train-repeat-count.")
    eval_idx = trials.index[~np.isin(trials.index.to_numpy(np.int32), train_idx)].to_numpy(np.int32)
    if eval_idx.size == 0:
        eval_idx = trials.index.to_numpy(np.int32)
    train_idx = limit_trials_balanced(trials, train_idx, int(args.max_train_trials))
    eval_idx = limit_trials_balanced(trials, eval_idx, int(args.max_eval_trials))
    return train_idx.astype(np.int32), eval_idx.astype(np.int32)


def build_response_mask(trial_row: pd.Series, *, total_steps: int, dt_ms: float, window_start_ms: float) -> np.ndarray:
    response_start = float(trial_row["start_ms"]) - float(window_start_ms)
    response_stop = float(trial_row["stop_ms"]) - float(window_start_ms)
    step_start = np.arange(int(total_steps), dtype=np.float32) * float(dt_ms)
    step_stop = step_start + float(dt_ms)
    mask = (step_start >= response_start) & (step_stop <= response_stop)
    if not np.any(mask):
        raise ValueError(f"Empty response mask: response [{response_start}, {response_stop}] ms, total_steps={total_steps}, dt={dt_ms}")
    return mask.astype(bool)


def build_batched_trial_data(
    *,
    config_path: Path,
    bundle: Any,
    trials: pd.DataFrame,
    trial_indices: np.ndarray,
    dt_ms: float,
    requested_capacity: int,
    cache_dir: Path,
    include_bkg: bool = True,
) -> TrialBatchData:
    log(f"Building batched trial events for {len(trial_indices)} trials from {config_path.name}")
    used_trials, orientation_weight, orientations_deg = make_op_design(trials, trial_indices)
    first = used_trials.iloc[0]
    if "baseline_start_ms" in used_trials.columns:
        window_start = float(first["baseline_start_ms"])
    else:
        window_start = float(first["stim_start_ms"])
    if "stim_stop_ms" in used_trials.columns:
        window_stop = float(first["stim_stop_ms"])
    else:
        window_stop = float(first["stop_ms"])
    window_duration_ms = float(window_stop - window_start)
    total_steps = int(round(window_duration_ms / float(dt_ms)))
    response_mask = build_response_mask(first, total_steps=total_steps, dt_ms=float(dt_ms), window_start_ms=window_start)

    spike_files = resolve_spike_inputs(config_path)
    virtual_maps = resolve_virtual_maps(config_path)
    if "lgn" not in spike_files:
        raise FileNotFoundError(f"No LGN spike input found in {config_path}")
    lgn_cache = build_spike_cache(
        spike_files["lgn"],
        bundle.sparse_virtual_ids,
        population="lgn",
        virtual_id_to_node_id=virtual_maps.get("lgn", {}),
        index_cache_dir=cache_dir / "spike_index",
    )
    bkg_cache = None
    if bool(include_bkg) and "bkg" in spike_files and bundle.background_virtual_ids:
        bkg_cache = build_spike_cache(
            spike_files["bkg"],
            bundle.background_virtual_ids,
            population="bkg",
            virtual_id_to_node_id=virtual_maps.get("bkg", {}),
            index_cache_dir=cache_dir / "spike_index",
        )

    chunks = []
    observed_max = 0
    actual_counts = []
    for row in used_trials.itertuples(index=False):
        if "baseline_start_ms" in used_trials.columns:
            start_ms = float(getattr(row, "baseline_start_ms"))
        else:
            start_ms = float(getattr(row, "stim_start_ms"))
        step = ScheduleStep(
            tag=f"op_train_trial_{int(getattr(row, 'trial_id')):05d}",
            start_sec=start_ms / 1000.0,
            duration_sec=float(window_duration_ms) / 1000.0,
        )
        rows, indices, weights, actual_count = build_window_events(
            lgn_cache,
            bundle.sparse_virtual_ids,
            bundle.all_virtual_id_to_col,
            step,
            total_steps=int(total_steps),
            dt_ms=float(dt_ms),
            background_spike_cache=bkg_cache,
            background_virtual_ids=bundle.background_virtual_ids,
        )
        if rows.size:
            counts = np.bincount(rows.astype(np.intp), minlength=int(total_steps) + 1)
            observed_max = max(observed_max, int(counts.max()))
        chunks.append((rows, indices, weights, int(actual_count)))
        actual_counts.append(int(actual_count))

    capacity = max(int(requested_capacity), int(math.ceil(max(1, observed_max) / 64.0) * 64))
    log(
        "Packing window batch: "
        f"trials={len(chunks)} total_steps={total_steps} "
        f"observed_max_events_per_step={observed_max} capacity={capacity}"
    )
    batch, _, stats = build_window_batch(chunks, total_steps=int(total_steps), max_events_per_step=int(capacity))
    if int(stats["sparse_input_row_overflow_count"]) != 0:
        raise RuntimeError(f"Sparse input overflow at capacity={capacity}: {stats}")
    batch_stats = {
        **stats,
        "trial_count": int(len(chunks)),
        "requested_capacity": int(requested_capacity),
        "observed_max_events_per_step": int(observed_max),
        "actual_events_total": int(np.sum(actual_counts)),
        "actual_events_mean_per_trial": float(np.mean(actual_counts)) if actual_counts else 0.0,
        "include_bkg": bool(include_bkg),
    }
    return TrialBatchData(
        batch=batch,
        trials=used_trials,
        trial_indices=np.asarray(trial_indices, dtype=np.int32),
        orientation_weight=orientation_weight,
        orientations_deg=orientations_deg,
        response_mask=response_mask,
        total_steps=int(total_steps),
        window_duration_ms=float(window_duration_ms),
        response_duration_ms=float(np.count_nonzero(response_mask) * float(dt_ms)),
        batch_stats=batch_stats,
    )


def build_op_sim_spec(bundle: Any, csr: CSRSpec, *, sample_indices: np.ndarray, total_steps: int, dt_ms: float, rate_tau_ms: float, rate_scale: float, event_capacity: int, edge_block_size: int) -> glif3.SimulationSpec:
    dt_sec = float(dt_ms) / 1000.0
    tau_sec = max(float(rate_tau_ms) / 1000.0, dt_sec)
    return glif3.SimulationSpec(
        csr_shape=csr.shape,
        csr_indptr=csr.indptr,
        csr_cols=csr.cols,
        num_virtual_sources=len(bundle.processed_data.connectivity.virtual_id_list),
        sample_neuron_indices=jnp.asarray(sample_indices, dtype=jnp.int32),
        frame_step_index=jnp.full((int(total_steps),), -1, dtype=jnp.int32),
        frame_counts=jnp.ones((1,), dtype=jnp.float32),
        total_steps=int(total_steps),
        warmup_steps=0,
        frames_per_window=1,
        temporal_context_bins=1,
        rate_filter_alpha=float(math.exp(-dt_sec / tau_sec)),
        dt_sec=float(dt_sec),
        rate_scale=float(rate_scale),
        max_events=int(event_capacity),
        edge_block_size=int(edge_block_size),
    )


def projected_weights(gain_raw: jnp.ndarray, base_weights: jnp.ndarray) -> jnp.ndarray:
    return jnp.sign(base_weights) * jnp.abs(base_weights) * jax.nn.softplus(gain_raw)


def segment_budget(values: jnp.ndarray, indices: jnp.ndarray, size: int) -> jnp.ndarray:
    return jnp.zeros((int(size),), dtype=jnp.float32).at[indices].add(jnp.abs(values))


def simulate_response_rates_batched(
    recurrent_weights: jnp.ndarray,
    virtual_weights: jnp.ndarray,
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    window_batch: WindowBatch,
    response_mask: jnp.ndarray,
    *,
    response_rate_mode: str,
    recurrent_event_stop_gradient: bool,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    batch_size = int(window_batch.event_indices.shape[0])
    sampled_count = int(spec.sample_neuron_indices.shape[0])
    weights = jnp.concatenate([recurrent_weights, virtual_weights], axis=0)
    params = SynapseParams(weights=weights)
    state = initial_state(constants, batch_size, event_capacity=int(spec.max_events))
    state["rate_trace"] = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
    sampled_response_spikes0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
    filtered_response_sum0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)

    def scan_step(carry, step_idx):
        state, sampled_response_spikes, filtered_response_sum, spike_sum, sampled_spike_sum, response_spike_sum, response_network_spike_sum, event_sum, event_max, event_overflow = carry
        event_batch, event_row, event_value, event_count = build_step_events(
            state,
            window_batch,
            step_idx,
            constants,
            spec,
        )
        updates, event_count_f = apply_event_updates(
            event_batch,
            event_row,
            event_value,
            event_count,
            params,
            spec,
            (batch_size, int(spec.csr_shape[1])),
        )
        syn_updates = updates.reshape((batch_size, constants.num_receptors, constants.num_neurons))
        state, spikes = glif_step(constants, state, syn_updates)
        write_slot = state["buffer_step"]
        state = dict(state)
        event_spikes = jax.lax.stop_gradient(spikes) if bool(recurrent_event_stop_gradient) else spikes
        spike_batch, spike_row, spike_value, spike_count = build_events(event_spikes, max_events=int(spec.max_events))
        state["event_batch_ring"] = state["event_batch_ring"].at[write_slot].set(spike_batch)
        state["event_row_ring"] = state["event_row_ring"].at[write_slot].set(spike_row)
        state["event_value_ring"] = state["event_value_ring"].at[write_slot].set(spike_value)
        state["event_count_ring"] = state["event_count_ring"].at[write_slot].set(spike_count)
        state["buffer_step"] = (state["buffer_step"] + 1) % (constants.recurrent_max_delay + 1)

        sampled_spikes = spikes[:, spec.sample_neuron_indices]
        spike_rates = sampled_spikes / spec.dt_sec
        rate_trace = spec.rate_filter_alpha * state["rate_trace"] + (1.0 - spec.rate_filter_alpha) * spike_rates
        state["rate_trace"] = rate_trace
        active = response_mask[step_idx]
        active_f = active.astype(jnp.float32)
        sampled_response_spikes = sampled_response_spikes + active_f * sampled_spikes
        filtered_response_sum = filtered_response_sum + active_f * rate_trace
        spike_sum = spike_sum + jnp.sum(spikes)
        sampled_spike_sum = sampled_spike_sum + jnp.sum(sampled_spikes)
        response_spike_sum = response_spike_sum + active_f * jnp.sum(sampled_spikes)
        response_network_spike_sum = response_network_spike_sum + active_f * jnp.sum(spikes)
        event_sum = event_sum + event_count_f
        event_max = jnp.maximum(event_max, event_count_f)
        event_overflow = event_overflow + (event_count_f > float(spec.max_events)).astype(jnp.float32)
        return (
            state,
            sampled_response_spikes,
            filtered_response_sum,
            spike_sum,
            sampled_spike_sum,
            response_spike_sum,
            response_network_spike_sum,
            event_sum,
            event_max,
            event_overflow,
        ), None

    final, _ = jax.lax.scan(
        jax.checkpoint(scan_step),
        (
            state,
            sampled_response_spikes0,
            filtered_response_sum0,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        ),
        jnp.arange(int(spec.total_steps), dtype=jnp.int32),
    )
    _, sampled_response_spikes, filtered_response_sum, spike_sum, sampled_spike_sum, response_spike_sum, response_network_spike_sum, event_sum, event_max, event_overflow = final
    response_steps = jnp.maximum(jnp.sum(response_mask.astype(jnp.float32)), 1.0)
    response_duration_s = response_steps * spec.dt_sec
    if str(response_rate_mode) == "filtered":
        response_rates = filtered_response_sum / response_steps / max(float(spec.rate_scale), 1.0e-6)
    else:
        response_rates = sampled_response_spikes / response_duration_s
    stats = {
        "spike_sum": spike_sum,
        "sampled_spike_sum": sampled_spike_sum,
        "response_spike_sum": response_spike_sum,
        "response_network_spike_sum": response_network_spike_sum,
        "event_sum": event_sum,
        "event_max": event_max,
        "event_overflow": event_overflow,
        "response_duration_s": response_duration_s,
    }
    return response_rates, stats


def make_train_eval_steps(
    *,
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    recurrent_base: jnp.ndarray,
    virtual_base: jnp.ndarray,
    source_indices: jnp.ndarray,
    target_indices: jnp.ndarray,
    distances: jnp.ndarray,
    original_input_budget: jnp.ndarray,
    original_output_budget: jnp.ndarray,
    original_wire_cost: float,
    wire_budget_factor: float,
    smooth_i: jnp.ndarray,
    smooth_j: jnp.ndarray,
    smooth_w: jnp.ndarray,
    local_i: jnp.ndarray,
    local_j: jnp.ndarray,
    local_w: jnp.ndarray,
    response_mask: jnp.ndarray,
    args: argparse.Namespace,
):
    n_neurons = int(constants.num_neurons)
    n_sample = int(spec.sample_neuron_indices.shape[0])
    duration_s = float(spec.total_steps) * float(spec.dt_sec)
    response_mask = jnp.asarray(response_mask, dtype=bool)
    smooth_w = jnp.asarray(smooth_w, dtype=jnp.float32)
    smooth_w = smooth_w / jnp.maximum(jnp.mean(jnp.abs(smooth_w)), 1.0e-6)
    local_w = jnp.asarray(local_w, dtype=jnp.float32)
    local_w = local_w / jnp.maximum(jnp.mean(jnp.abs(local_w)), 1.0e-6)
    smooth_weight_sum = jnp.maximum(jnp.sum(jnp.abs(smooth_w)), 1.0e-6)
    wire_target = jnp.asarray(float(original_wire_cost) * float(wire_budget_factor), dtype=jnp.float32)

    def orientation_terms(response_rates: jnp.ndarray, orientation_weight: jnp.ndarray, orientations_deg: jnp.ndarray) -> Tuple[Dict[str, jnp.ndarray], Dict[str, jnp.ndarray]]:
        tuning = orientation_weight @ response_rates
        baseline = jnp.min(tuning, axis=0, keepdims=True)
        positive = jax.nn.relu(tuning - baseline)
        theta_rad = jnp.deg2rad(orientations_deg)
        cos2 = jnp.cos(2.0 * theta_rad)
        sin2 = jnp.sin(2.0 * theta_rad)
        raw_r = jnp.sum(positive * cos2[:, None], axis=0)
        raw_i = jnp.sum(positive * sin2[:, None], axis=0)
        denom = jnp.sum(positive, axis=0) + 1.0e-6
        mag = jnp.sqrt(raw_r * raw_r + raw_i * raw_i + 1.0e-8)
        osi = jnp.clip(mag / denom, 0.0, 1.0)
        unit_r = raw_r / mag
        unit_i = raw_i / mag
        valid = (denom > 1.0e-5).astype(jnp.float32)
        valid_n = jnp.maximum(jnp.sum(valid), 1.0)

        pair_valid = valid[smooth_i] * valid[smooth_j]
        smooth = (
            jnp.sum(
                smooth_w
                * pair_valid
                * (jnp.square(unit_r[smooth_i] - unit_r[smooth_j]) + jnp.square(unit_i[smooth_i] - unit_i[smooth_j]))
            )
            / jnp.maximum(jnp.sum(jnp.abs(smooth_w) * pair_valid), 1.0e-6)
        )
        mean_r = jnp.sum(valid * unit_r) / valid_n
        mean_i = jnp.sum(valid * unit_i) / valid_n
        fourth_r = jnp.sum(valid * (unit_r * unit_r - unit_i * unit_i)) / valid_n
        fourth_i = jnp.sum(valid * (2.0 * unit_r * unit_i)) / valid_n
        diversity = mean_r * mean_r + mean_i * mean_i + 0.5 * (fourth_r * fourth_r + fourth_i * fourth_i)

        local_valid_j = valid[local_j]
        local_norm = (
            jnp.zeros((n_sample,), dtype=jnp.float32)
            .at[local_i]
            .add(local_w * local_valid_j)
            .at[local_j]
            .add(local_w * valid[local_i])
        )
        local_mean_r = (
            jnp.zeros((n_sample,), dtype=jnp.float32)
            .at[local_i]
            .add(local_w * local_valid_j * unit_r[local_j])
            .at[local_j]
            .add(local_w * valid[local_i] * unit_r[local_i])
        ) / jnp.maximum(local_norm, 1.0e-6)
        local_mean_i = (
            jnp.zeros((n_sample,), dtype=jnp.float32)
            .at[local_i]
            .add(local_w * local_valid_j * unit_i[local_j])
            .at[local_j]
            .add(local_w * valid[local_i] * unit_i[local_i])
        ) / jnp.maximum(local_norm, 1.0e-6)
        local4_r = local_mean_r * local_mean_r - local_mean_i * local_mean_i
        local4_i = 2.0 * local_mean_r * local_mean_i
        local_has = (local_norm > 1.0e-6).astype(jnp.float32) * valid
        local_diversity = jnp.sum(local_has * (local_mean_r * local_mean_r + local_mean_i * local_mean_i + 0.5 * (local4_r * local4_r + local4_i * local4_i))) / jnp.maximum(jnp.sum(local_has), 1.0)
        osi_loss = jnp.sum(valid * jnp.square(jax.nn.relu(float(args.target_osi) - osi))) / valid_n
        pref_deg = (0.5 * jnp.rad2deg(jnp.arctan2(raw_i, raw_r)) + 180.0) % 180.0
        metrics = {
            "op_smooth": smooth,
            "op_diversity": diversity,
            "local_op_diversity": local_diversity,
            "osi_loss": osi_loss,
            "mean_osi": jnp.sum(valid * osi) / valid_n,
            "valid_fraction": jnp.mean(valid),
            "mean_response_rate_hz": jnp.mean(response_rates),
            "silent_fraction": jnp.mean((response_rates < float(args.silent_rate_hz)).astype(jnp.float32)),
        }
        aux = {"tuning": tuning, "pref_orientation_deg": pref_deg, "osi": osi, "valid": valid}
        return metrics, aux

    def loss_fn(params: Dict[str, Any], batch: WindowBatch, orientation_weight: jnp.ndarray, orientations_deg: jnp.ndarray):
        recurrent = projected_weights(params["gain_raw"], recurrent_base)
        response_rates, sim_stats = simulate_response_rates_batched(
            recurrent,
            virtual_base,
            constants,
            spec,
            batch,
            response_mask,
            response_rate_mode=str(args.response_rate_mode),
            recurrent_event_stop_gradient=bool(args.recurrent_event_stop_gradient),
        )
        op, _ = orientation_terms(response_rates, orientation_weight, orientations_deg)
        sampled_rate_hz = sim_stats["sampled_spike_sum"] / (duration_s * float(max(1, n_sample)) * float(max(1, int(batch.event_indices.shape[0]))))
        network_rate_hz = sim_stats["spike_sum"] / (duration_s * float(max(1, n_neurons)) * float(max(1, int(batch.event_indices.shape[0]))))
        response_rate_hz = sim_stats["response_spike_sum"] / (sim_stats["response_duration_s"] * float(max(1, n_sample)) * float(max(1, int(batch.event_indices.shape[0]))))
        response_network_rate_hz = sim_stats["response_network_spike_sum"] / (sim_stats["response_duration_s"] * float(max(1, n_neurons)) * float(max(1, int(batch.event_indices.shape[0]))))
        homeostasis = jnp.square(response_rate_hz - float(args.target_rate_hz)) / max(float(args.target_rate_hz) ** 2, 1.0e-6)
        silent_loss = op["silent_fraction"]
        gain = jax.nn.softplus(params["gain_raw"])
        gain_l2 = jnp.mean(jnp.square(gain - 1.0))
        input_budget = segment_budget(recurrent, target_indices, n_neurons)
        output_budget = segment_budget(recurrent, source_indices, n_neurons)
        input_budget_l2 = jnp.mean(jnp.square((input_budget - original_input_budget) / jnp.maximum(original_input_budget, 1.0)))
        output_budget_l2 = jnp.mean(jnp.square((output_budget - original_output_budget) / jnp.maximum(original_output_budget, 1.0)))
        wire_cost = jnp.sum(jnp.abs(recurrent) * distances)
        wire_over = jax.nn.relu((wire_cost - wire_target) / jnp.maximum(wire_target, 1.0))
        wire_budget_loss = jnp.square(wire_over)
        total = (
            float(args.op_smooth_weight) * op["op_smooth"]
            + float(args.op_diversity_weight) * op["op_diversity"]
            + float(args.local_op_diversity_weight) * op["local_op_diversity"]
            + float(args.osi_weight) * op["osi_loss"]
            + float(args.rate_homeostasis_weight) * homeostasis
            + float(args.silent_weight) * silent_loss
            + float(args.gain_l2_weight) * gain_l2
            + float(args.budget_weight) * (input_budget_l2 + output_budget_l2)
            + float(args.wire_budget_weight) * wire_budget_loss
        )
        terms = {
            "loss": total,
            **op,
            "sampled_rate_hz_total_window": sampled_rate_hz,
            "network_rate_hz_total_window": network_rate_hz,
            "response_rate_hz": response_rate_hz,
            "response_network_rate_hz": response_network_rate_hz,
            "homeostasis_loss": homeostasis,
            "silent_loss": silent_loss,
            "gain_l2": gain_l2,
            "input_budget_l2": input_budget_l2,
            "output_budget_l2": output_budget_l2,
            "wire_cost": wire_cost,
            "wire_target": wire_target,
            "wire_budget_loss": wire_budget_loss,
            "event_mean": sim_stats["event_sum"] / jnp.maximum(float(spec.total_steps), 1.0),
            "event_max": sim_stats["event_max"],
            "event_overflow": sim_stats["event_overflow"],
            "smooth_weight_sum": smooth_weight_sum,
        }
        return total, terms

    @jax.jit
    def train_step(params: Dict[str, Any], opt_state: AdamState, batch: WindowBatch, orientation_weight: jnp.ndarray, orientations_deg: jnp.ndarray):
        (loss, terms), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch, orientation_weight, orientations_deg)
        del loss
        grads, grad_norm, nonfinite_count, clip_scale, grad_max_abs = clip_grads(grads, float(args.grad_clip_norm))
        lr = {"default": 0.0, "gain_raw": float(args.recurrent_lr)}
        new_params, new_opt_state = adam_update(params, grads, opt_state, learning_rate=lr)
        new_params = jax.tree_util.tree_map(lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)), new_params)
        terms = dict(terms)
        terms.update({"grad_norm": grad_norm, "grad_nonfinite": nonfinite_count, "grad_clip_scale": clip_scale, "grad_max_abs": grad_max_abs})
        return new_params, new_opt_state, terms

    @jax.jit
    def eval_step(params: Dict[str, Any], batch: WindowBatch, orientation_weight: jnp.ndarray, orientations_deg: jnp.ndarray):
        _, terms = loss_fn(params, batch, orientation_weight, orientations_deg)
        return terms

    @jax.jit
    def predict_step(params: Dict[str, Any], batch: WindowBatch, orientation_weight: jnp.ndarray, orientations_deg: jnp.ndarray):
        recurrent = projected_weights(params["gain_raw"], recurrent_base)
        response_rates, sim_stats = simulate_response_rates_batched(
            recurrent,
            virtual_base,
            constants,
            spec,
            batch,
            response_mask,
            response_rate_mode=str(args.response_rate_mode),
            recurrent_event_stop_gradient=bool(args.recurrent_event_stop_gradient),
        )
        op, aux = orientation_terms(response_rates, orientation_weight, orientations_deg)
        return response_rates, aux["tuning"], aux["pref_orientation_deg"], aux["osi"], aux["valid"], op, sim_stats, recurrent

    return train_step, eval_step, predict_step


def terms_to_float(terms: Mapping[str, Any]) -> Dict[str, float]:
    return {key: float(np.asarray(jax.device_get(value))) for key, value in terms.items()}


def valid_orientation_rows(probe_df: pd.DataFrame) -> pd.DataFrame:
    if "valid_response" not in probe_df.columns:
        return probe_df
    valid = probe_df["valid_response"].to_numpy(bool)
    return probe_df.loc[valid].reset_index(drop=True)


def local_orientation_homogeneity(probe_df: pd.DataFrame, radius_um: float = 150.0) -> float:
    probe_df = valid_orientation_rows(probe_df)
    if probe_df.shape[0] < 2:
        return float("nan")
    xy = probe_df[["x", "z"]].to_numpy(np.float32)
    theta = np.deg2rad(probe_df["pref_orientation_deg"].to_numpy(np.float32))
    vals = []
    for i in range(xy.shape[0]):
        d = np.sqrt(np.sum((xy - xy[i][None, :]) ** 2, axis=1))
        mask = (d > 0.0) & (d <= float(radius_um))
        if np.any(mask):
            vals.append(float(np.mean(np.cos(2.0 * (theta[mask] - theta[i])))))
    return float(np.mean(vals)) if vals else float("nan")


def interpolate_orientation_field(probe_df: pd.DataFrame, *, grid_size: int, smooth_sigma: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    source_df = probe_df
    valid_df = valid_orientation_rows(probe_df)
    use_valid = valid_df.shape[0] >= 3
    probe_df = valid_df if use_valid else source_df
    points = probe_df[["x", "z"]].to_numpy(np.float32)
    theta = np.deg2rad(probe_df["pref_orientation_deg"].to_numpy(np.float32))
    osi = np.clip(probe_df["osi"].to_numpy(np.float32), 0.0, 1.0)
    values = osi * np.exp(2j * theta)
    x_grid = np.linspace(float(points[:, 0].min()), float(points[:, 0].max()), int(grid_size), dtype=np.float32)
    z_grid = np.linspace(float(points[:, 1].min()), float(points[:, 1].max()), int(grid_size), dtype=np.float32)
    gx, gz = np.meshgrid(x_grid, z_grid, indexing="xy")
    try:
        from scipy.interpolate import griddata
        from scipy.ndimage import gaussian_filter

        real = griddata(points, values.real, (gx, gz), method="linear")
        imag = griddata(points, values.imag, (gx, gz), method="linear")
        real_near = griddata(points, values.real, (gx, gz), method="nearest")
        imag_near = griddata(points, values.imag, (gx, gz), method="nearest")
        real = np.where(np.isfinite(real), real, real_near)
        imag = np.where(np.isfinite(imag), imag, imag_near)
        if float(smooth_sigma) > 0.0:
            real = gaussian_filter(real, sigma=float(smooth_sigma))
            imag = gaussian_filter(imag, sigma=float(smooth_sigma))
    except Exception:
        real = np.zeros_like(gx, dtype=np.float32)
        imag = np.zeros_like(gx, dtype=np.float32)
        for iz in range(gz.shape[0]):
            for ix in range(gx.shape[1]):
                d2 = np.sum((points - np.asarray([gx[iz, ix], gz[iz, ix]], dtype=np.float32)[None, :]) ** 2, axis=1)
                idx = int(np.argmin(d2))
                real[iz, ix] = float(values.real[idx])
                imag[iz, ix] = float(values.imag[idx])
    phase = np.angle(real + 1j * imag)
    area_mm2 = max(float((x_grid.max() - x_grid.min()) * (z_grid.max() - z_grid.min())) / 1.0e6, 1.0e-12)
    meta = {
        "area_mm2": float(area_mm2),
        "grid_size": int(grid_size),
        "smooth_sigma": float(smooth_sigma),
        "valid_point_count": int(valid_df.shape[0]),
        "used_valid_points_only": bool(use_valid),
    }
    return x_grid, z_grid, phase.astype(np.float32), meta


def pinwheel_metrics(phase: np.ndarray, area_mm2: float) -> Dict[str, float]:
    def wrap(delta: np.ndarray) -> np.ndarray:
        return (delta + np.pi) % (2.0 * np.pi) - np.pi

    charges = []
    for iz in range(int(phase.shape[0]) - 1):
        for ix in range(int(phase.shape[1]) - 1):
            p = np.asarray([phase[iz, ix], phase[iz, ix + 1], phase[iz + 1, ix + 1], phase[iz + 1, ix], phase[iz, ix]], dtype=np.float64)
            charge = float(np.sum(wrap(np.diff(p)))) / (2.0 * np.pi)
            if abs(charge) > 0.45:
                charges.append(charge)
    charges_arr = np.asarray(charges, dtype=np.float32)
    return {
        "pinwheel_count": int(charges_arr.size),
        "positive_pinwheels": int(np.count_nonzero(charges_arr > 0.0)) if charges_arr.size else 0,
        "negative_pinwheels": int(np.count_nonzero(charges_arr < 0.0)) if charges_arr.size else 0,
        "pinwheel_density_per_mm2": float(charges_arr.size / max(float(area_mm2), 1.0e-12)),
        "mean_abs_charge": float(np.mean(np.abs(charges_arr))) if charges_arr.size else 0.0,
    }


def plot_orientation_map(probe_df: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.0), constrained_layout=True)
    plot_df = probe_df
    if "valid_response" in probe_df.columns:
        invalid = probe_df.loc[~probe_df["valid_response"].to_numpy(bool)]
        if invalid.shape[0]:
            ax.scatter(
                invalid["x"],
                invalid["z"],
                c="0.75",
                s=7.0,
                linewidths=0.0,
                alpha=0.45,
            )
        valid = valid_orientation_rows(probe_df)
        if valid.shape[0]:
            plot_df = valid
    sc = ax.scatter(
        plot_df["x"],
        plot_df["z"],
        c=plot_df["pref_orientation_deg"],
        s=8.0 + 44.0 * np.clip(plot_df["osi"], 0.0, 1.0),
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
    cbar.set_label("response-derived preferred orientation (deg)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_interpolated_orientation_field(x_grid: np.ndarray, z_grid: np.ndarray, phase: np.ndarray, path: Path, title: str) -> None:
    orientation = (0.5 * np.rad2deg(phase) + 180.0) % 180.0
    fig, ax = plt.subplots(figsize=(7.0, 6.0), constrained_layout=True)
    im = ax.imshow(
        orientation,
        origin="lower",
        extent=[float(x_grid.min()), float(x_grid.max()), float(z_grid.min()), float(z_grid.max())],
        cmap="hsv",
        vmin=0.0,
        vmax=180.0,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(title)
    ax.set_xlabel("cortical x (um)")
    ax.set_ylabel("cortical z (um)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("interpolated OP (deg)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_training_curves(history: pd.DataFrame, path: Path) -> None:
    metrics = ["loss", "op_smooth", "op_diversity", "local_op_diversity", "mean_osi", "response_rate_hz", "wire_budget_loss", "grad_norm"]
    cols = 4
    rows = int(math.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.0 * rows), constrained_layout=True)
    flat = np.asarray(axes).reshape(-1)
    for ax, metric in zip(flat, metrics):
        if metric in history.columns:
            ax.plot(history["step"], history[metric], linewidth=1.2)
        ax.set_title(metric)
        ax.grid(alpha=0.25)
    for ax in flat[len(metrics) :]:
        ax.axis("off")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_condition_comparison(out_dir: Path, rows: Sequence[Dict[str, Any]]) -> None:
    maps = []
    labels = []
    for row in rows:
        path = out_dir / str(row["condition"]) / "orientation_eval_response_derived.csv"
        if path.exists():
            maps.append(pd.read_csv(path))
            labels.append(str(row["condition"]))
    if not maps:
        return
    fig, axes = plt.subplots(1, len(maps), figsize=(5.0 * len(maps), 4.6), constrained_layout=True)
    if len(maps) == 1:
        axes = [axes]
    for ax, df, label in zip(axes, maps, labels):
        plot_df = df
        if "valid_response" in df.columns:
            invalid = df.loc[~df["valid_response"].to_numpy(bool)]
            if invalid.shape[0]:
                ax.scatter(
                    invalid["x"],
                    invalid["z"],
                    c="0.75",
                    s=6.0,
                    linewidths=0.0,
                    alpha=0.35,
                )
            valid = valid_orientation_rows(df)
            if valid.shape[0]:
                plot_df = valid
        sc = ax.scatter(
            plot_df["x"],
            plot_df["z"],
            c=plot_df["pref_orientation_deg"],
            s=7.0 + 36.0 * np.clip(plot_df["osi"], 0.0, 1.0),
            cmap="hsv",
            vmin=0.0,
            vmax=180.0,
            linewidths=0.0,
        )
        ax.set_title(label)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (um)")
        ax.set_ylabel("z (um)")
    fig.colorbar(sc, ax=axes, label="response-derived OP (deg)")
    fig.savefig(out_dir / "condition_op_map_comparison.png", dpi=180)
    plt.close(fig)


def prepare_stimulus_inputs(args: argparse.Namespace, run_dir: Path, bundle: Any) -> Tuple[Path, pd.DataFrame, Dict[str, Any]]:
    stim_dir = run_dir / "drifting_grating_input"
    stim_dir.mkdir(parents=True, exist_ok=True)
    log("Generating drifting-grating stimulus movie")
    movie_path, trials_path, stim_summary = generate_drifting_gratings_movie(args, stim_dir)
    log("Writing LGN wrapper config")
    wrapper_path = write_wrapper_lgn_config(args, stim_dir, movie_path, stim_summary)
    log("Running LGN for drifting-grating stimulus")
    lgn_h5, lgn_summary = run_lgn(args, {"run_LGN": run_LGN}, wrapper_path, bundle, stim_dir)
    bkg_h5 = stim_dir / "spikes_bkg_drifting_gratings.h5"
    log(f"Generating BKG spikes at {float(args.bkg_rate_hz):.1f} Hz")
    bkg_summary = generate_bkg_spikes(
        bkg_h5,
        duration_ms=float(stim_summary["duration_s"]) * 1000.0,
        seed=int(args.random_seed) + 101,
        rate_hz=float(args.bkg_rate_hz),
        force=bool(args.force),
    )
    log("Writing V1 config")
    v1_config = write_v1_config(args, stim_dir, lgn_h5, bkg_h5, duration_ms=float(stim_summary["duration_s"]) * 1000.0)
    trials = pd.read_csv(trials_path)
    summary = {"stimulus": stim_summary, "lgn": lgn_summary, "bkg": bkg_summary, "v1_config": str(v1_config)}
    (stim_dir / "response_op_input_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    return v1_config, trials, summary


def build_condition_table(
    *,
    condition: str,
    args: argparse.Namespace,
    bundle: Any,
    base_recurrent_table: CsrEdgeTable,
    coords_xz: np.ndarray,
) -> Tuple[CsrEdgeTable, Dict[str, Any], float]:
    use_long = str(condition).startswith("long_ei")
    if not use_long:
        return base_recurrent_table, {"added_edges": 0, "reason": "current Allen recurrent graph"}, 1.0
    recurrent_table = base_recurrent_table
    if bool(args.longer_reallocate_base_budget):
        if float(args.longer_base_scale) >= 0.0:
            base_scale = float(args.longer_base_scale)
        else:
            base_scale = max(0.0, 1.0 - float(args.longer_added_input_budget_fraction))
        recurrent_table = scaled_edge_table(recurrent_table, base_scale)
    allowed_source, allowed_target = layer_scope_masks(bundle, str(args.longer_edge_scope))
    added, meta = build_long_ei_candidate_edges(
        base_recurrent_table,
        coords_xz,
        np.asarray(bundle.is_excitatory, dtype=bool),
        allowed_source_mask=allowed_source,
        allowed_target_mask=allowed_target,
        add_fanout=int(args.longer_add_fanout),
        length_factor=float(args.longer_length_factor),
        min_distance_um=float(args.longer_min_distance_um),
        init_gain=float(args.longer_init_gain),
        weight_scale=float(args.longer_weight_scale),
        weight_low_percentile=float(args.longer_weight_low_percentile),
        weight_high_percentile=float(args.longer_weight_high_percentile),
        edge_max_abs=float(args.longer_added_edge_max_abs),
        added_input_budget_fraction=float(args.longer_added_input_budget_fraction),
        seed=int(args.longer_seed),
    )
    recurrent_table = merge_edge_tables(recurrent_table, added) if added.data.size else recurrent_table
    meta = {**meta, "longer_edge_scope": str(args.longer_edge_scope)}
    return recurrent_table, meta, float(args.longer_wire_budget_factor)


def run_orientation_eval(
    *,
    condition_dir: Path,
    label: str,
    predict_step,
    params: Dict[str, Any],
    trial_data: TrialBatchData,
    coords_df: pd.DataFrame,
    sample_indices: np.ndarray,
    grid_size: int,
    smooth_sigma: float,
) -> Tuple[Dict[str, Any], np.ndarray]:
    response_rates, tuning, pref, osi, valid, op_terms, sim_stats, final_recurrent = predict_step(
        params,
        trial_data.batch,
        jnp.asarray(trial_data.orientation_weight, dtype=jnp.float32),
        jnp.asarray(trial_data.orientations_deg, dtype=jnp.float32),
    )
    response_rates_np = np.asarray(jax.device_get(response_rates), dtype=np.float32)
    tuning_np = np.asarray(jax.device_get(tuning), dtype=np.float32)
    pref_np = np.asarray(jax.device_get(pref), dtype=np.float32)
    osi_np = np.asarray(jax.device_get(osi), dtype=np.float32)
    valid_np = np.asarray(jax.device_get(valid), dtype=np.float32) > 0.5
    rows = coords_df.iloc[np.asarray(sample_indices, dtype=np.int32)].reset_index(drop=True).copy()
    rows["sample_index"] = np.asarray(sample_indices, dtype=np.int32)
    rows["pref_orientation_deg"] = pref_np
    rows["osi"] = np.where(valid_np, osi_np, 0.0)
    rows["valid_response"] = valid_np
    rows["mean_response_rate_hz"] = response_rates_np.mean(axis=0)
    rows["peak_orientation_deg"] = trial_data.orientations_deg[np.argmax(tuning_np, axis=0)]
    rows.to_csv(condition_dir / f"orientation_{label}_response_derived.csv", index=False)
    np.savez_compressed(
        condition_dir / f"orientation_{label}_responses.npz",
        response_rates_hz=response_rates_np,
        tuning_hz=tuning_np,
        pref_orientation_deg=pref_np,
        osi=osi_np,
        valid_response=valid_np.astype(np.bool_),
        orientations_deg=trial_data.orientations_deg.astype(np.float32, copy=False),
        trial_indices=trial_data.trial_indices.astype(np.int32, copy=False),
    )
    x_grid, z_grid, phase, field_meta = interpolate_orientation_field(rows, grid_size=int(grid_size), smooth_sigma=float(smooth_sigma))
    np.savez_compressed(
        condition_dir / f"orientation_{label}_interpolated_field.npz",
        x_grid=x_grid,
        z_grid=z_grid,
        phase=phase,
        orientation_deg=(0.5 * np.rad2deg(phase) + 180.0) % 180.0,
    )
    plot_orientation_map(rows, condition_dir / f"orientation_{label}_map.png", f"{condition_dir.name} {label}")
    plot_interpolated_orientation_field(x_grid, z_grid, phase, condition_dir / f"orientation_{label}_interpolated_field.png", f"{condition_dir.name} {label}")
    terms = terms_to_float(op_terms)
    pinwheel = pinwheel_metrics(phase, float(field_meta["area_mm2"]))
    valid_osi = osi_np[valid_np]
    final_recurrent_np = np.asarray(jax.device_get(final_recurrent), dtype=np.float32)
    summary = {
        "label": str(label),
        "n_neurons": int(rows.shape[0]),
        "valid_neurons": int(np.count_nonzero(valid_np)),
        "valid_fraction": float(np.mean(valid_np)),
        "mean_osi": float(np.mean(valid_osi)) if valid_osi.size else float("nan"),
        "median_osi": float(np.median(valid_osi)) if valid_osi.size else float("nan"),
        "mean_response_rate_hz": float(np.mean(response_rates_np)),
        "median_response_rate_hz": float(np.median(response_rates_np)),
        "silent_fraction": float(np.mean(response_rates_np < 0.1)),
        "local_homogeneity_150um": local_orientation_homogeneity(rows, radius_um=150.0),
        "interpolation": field_meta,
        **pinwheel,
        "loss_terms": terms,
        "sim_stats": terms_to_float(sim_stats),
    }
    return summary, final_recurrent_np


def run_condition(
    *,
    condition: str,
    args: argparse.Namespace,
    out_dir: Path,
    bundle: Any,
    constants: glif3.GlifConstants,
    coords_df: pd.DataFrame,
    coords_xz: np.ndarray,
    sample_indices: np.ndarray,
    train_data: TrialBatchData,
    eval_data: TrialBatchData,
    base_recurrent_table: CsrEdgeTable,
    base_virtual_csr: CSRSpec,
    smooth_pairs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    local_pairs: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, Any]:
    condition_dir = out_dir / condition
    condition_dir.mkdir(parents=True, exist_ok=True)
    log(f"[{condition}] Preparing recurrent graph")
    train = str(condition).endswith("loss_train")
    recurrent_table, long_meta, wire_factor = build_condition_table(
        condition=condition,
        args=args,
        bundle=bundle,
        base_recurrent_table=base_recurrent_table,
        coords_xz=coords_xz,
    )
    recurrent_table = sort_edge_table_for_csr(recurrent_table)
    recurrent_csr = edge_table_to_csr(recurrent_table)
    full_csr = merge_csr_specs(recurrent_csr, base_virtual_csr)
    log(f"[{condition}] Building simulation spec: recurrent_edges={recurrent_table.data.size}")
    train_spec = build_op_sim_spec(
        bundle,
        full_csr,
        sample_indices=sample_indices,
        total_steps=int(train_data.total_steps),
        dt_ms=float(args.dt_ms),
        rate_tau_ms=float(args.rate_tau_ms),
        rate_scale=float(args.rate_scale),
        event_capacity=int(args.event_capacity),
        edge_block_size=int(args.edge_block_size),
    )
    if int(eval_data.total_steps) != int(train_data.total_steps):
        raise ValueError("Train/eval trial windows must use the same duration in this first implementation.")
    recurrent_base_np = np.asarray(recurrent_table.data, dtype=np.float32)
    recurrent_base = jnp.asarray(recurrent_base_np, dtype=jnp.float32)
    virtual_base = jnp.asarray(np.asarray(base_virtual_csr.data, dtype=np.float32), dtype=jnp.float32)
    params = {"gain_raw": jnp.asarray(softplus_inverse(np.ones_like(recurrent_base_np, dtype=np.float32)), dtype=jnp.float32)}
    opt_state = init_adam(params)
    initial_input_budget = segment_budget(recurrent_base, jnp.asarray(recurrent_table.target, dtype=jnp.int32), int(constants.num_neurons))
    initial_output_budget = segment_budget(recurrent_base, jnp.asarray(recurrent_table.source, dtype=jnp.int32), int(constants.num_neurons))
    original_wire_cost = float(np.sum(np.abs(np.asarray(base_recurrent_table.data, dtype=np.float64)) * np.asarray(base_recurrent_table.distance_um, dtype=np.float64)))
    train_step, eval_step, predict_step = make_train_eval_steps(
        constants=constants,
        spec=train_spec,
        recurrent_base=recurrent_base,
        virtual_base=virtual_base,
        source_indices=jnp.asarray(recurrent_table.source, dtype=jnp.int32),
        target_indices=jnp.asarray(recurrent_table.target, dtype=jnp.int32),
        distances=jnp.asarray(recurrent_table.distance_um, dtype=jnp.float32),
        original_input_budget=initial_input_budget,
        original_output_budget=initial_output_budget,
        original_wire_cost=original_wire_cost,
        wire_budget_factor=float(wire_factor),
        smooth_i=jnp.asarray(smooth_pairs[0], dtype=jnp.int32),
        smooth_j=jnp.asarray(smooth_pairs[1], dtype=jnp.int32),
        smooth_w=jnp.asarray(smooth_pairs[2], dtype=jnp.float32),
        local_i=jnp.asarray(local_pairs[0], dtype=jnp.int32),
        local_j=jnp.asarray(local_pairs[1], dtype=jnp.int32),
        local_w=jnp.asarray(local_pairs[2], dtype=jnp.float32),
        response_mask=jnp.asarray(train_data.response_mask, dtype=bool),
        args=args,
    )

    history_rows: List[Dict[str, float]] = []
    if bool(args.skip_initial_eval):
        log(f"[{condition}] Skipping initial response-derived OP map")
        initial_eval = {"label": "initial", "skipped": True}
    else:
        log(f"[{condition}] Evaluating initial response-derived OP map")
        initial_eval, _ = run_orientation_eval(
            condition_dir=condition_dir,
            label="initial",
            predict_step=predict_step,
            params=params,
            trial_data=eval_data,
            coords_df=coords_df,
            sample_indices=sample_indices,
            grid_size=int(args.op_field_grid_size),
            smooth_sigma=float(args.op_field_smooth_sigma),
        )
    start = time.perf_counter()
    if train:
        for epoch in range(int(args.epochs)):
            epoch_rows = []
            for inner in range(int(args.steps_per_epoch)):
                params, opt_state, terms = train_step(
                    params,
                    opt_state,
                    train_data.batch,
                    jnp.asarray(train_data.orientation_weight, dtype=jnp.float32),
                    jnp.asarray(train_data.orientations_deg, dtype=jnp.float32),
                )
                row = {"epoch": float(epoch + 1), "inner_step": float(inner), "step": float(epoch * int(args.steps_per_epoch) + inner)}
                row.update(terms_to_float(terms))
                history_rows.append(row)
                epoch_rows.append(row)
            mean_loss = float(np.mean([r["loss"] for r in epoch_rows]))
            mean_smooth = float(np.mean([r["op_smooth"] for r in epoch_rows]))
            mean_osi = float(np.mean([r["mean_osi"] for r in epoch_rows]))
            mean_rate = float(np.mean([r["response_rate_hz"] for r in epoch_rows]))
            log(f"{condition} epoch {epoch + 1}/{args.epochs}: loss={mean_loss:.4g} smooth={mean_smooth:.4g} osi={mean_osi:.3g} rate={mean_rate:.3g}Hz")
    else:
        terms = eval_step(
            params,
            eval_data.batch,
            jnp.asarray(eval_data.orientation_weight, dtype=jnp.float32),
            jnp.asarray(eval_data.orientations_deg, dtype=jnp.float32),
        )
        row = {"epoch": 0.0, "inner_step": 0.0, "step": 0.0}
        row.update(terms_to_float(terms))
        history_rows.append(row)
    elapsed = time.perf_counter() - start
    history = pd.DataFrame(history_rows)
    history.to_csv(condition_dir / "training_curve.csv", index=False)
    plot_training_curves(history, condition_dir / "training_curves.png")

    log(f"[{condition}] Evaluating final response-derived OP map")
    final_eval, final_recurrent_np = run_orientation_eval(
        condition_dir=condition_dir,
        label="eval",
        predict_step=predict_step,
        params=params,
        trial_data=eval_data,
        coords_df=coords_df,
        sample_indices=sample_indices,
        grid_size=int(args.op_field_grid_size),
        smooth_sigma=float(args.op_field_smooth_sigma),
    )
    np.savez_compressed(
        condition_dir / "checkpoint_final.npz",
        gain_raw=np.asarray(jax.device_get(params["gain_raw"]), dtype=np.float32),
        recurrent_base_weights=recurrent_base_np,
        recurrent_final_weights=final_recurrent_np,
        virtual_base_weights=np.asarray(base_virtual_csr.data, dtype=np.float32),
        csr_rows=recurrent_table.rows,
        csr_cols=recurrent_table.cols,
        csr_source=recurrent_table.source,
        csr_target=recurrent_table.target,
        csr_receptor=recurrent_table.receptor,
        csr_delay=recurrent_table.delay,
        csr_distance_um=recurrent_table.distance_um,
        csr_is_added=recurrent_table.is_added,
        sample_indices=np.asarray(sample_indices, dtype=np.int32),
        selected_node_ids=np.asarray(bundle.selected_node_ids, dtype=np.int64),
    )
    summary = {
        "condition": str(condition),
        "trained": bool(train),
        "elapsed_sec": float(elapsed),
        "long_edge_meta": long_meta,
        "initial_orientation_eval": initial_eval,
        "orientation_eval": final_eval,
        "wiring_initial": wiring_stats(recurrent_base_np, recurrent_table),
        "wiring_final": wiring_stats(final_recurrent_np, recurrent_table),
        "edge_table": {
            "base_edges": int(base_recurrent_table.data.size),
            "condition_edges": int(recurrent_table.data.size),
            "added_edges": int(np.count_nonzero(recurrent_table.is_added)),
            "base_length_constant_mle_um": float(estimate_length_constant(base_recurrent_table.distance_um)),
            "condition_length_constant_mle_um": float(estimate_length_constant(recurrent_table.distance_um)),
            "wire_budget_factor": float(wire_factor),
            "longer_edge_scope": str(args.longer_edge_scope) if str(condition).startswith("long_ei") else "none",
        },
    }
    (condition_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    return summary


def write_combined_outputs(out_dir: Path, summaries: Sequence[Dict[str, Any]], args: argparse.Namespace, input_summary: Dict[str, Any], train_data: TrialBatchData, eval_data: TrialBatchData) -> None:
    rows = []
    for summary in summaries:
        orient = summary.get("orientation_eval", {}) or {}
        init_orient = summary.get("initial_orientation_eval", {}) or {}
        wiring = summary.get("wiring_final", {}) or {}
        rows.append(
            {
                "condition": summary.get("condition"),
                "trained": bool(summary.get("trained", False)),
                "mean_osi_initial": init_orient.get("mean_osi", float("nan")),
                "mean_osi_final": orient.get("mean_osi", float("nan")),
                "h150_initial": init_orient.get("local_homogeneity_150um", float("nan")),
                "h150_final": orient.get("local_homogeneity_150um", float("nan")),
                "pinwheel_count_initial": init_orient.get("pinwheel_count", float("nan")),
                "pinwheel_count_final": orient.get("pinwheel_count", float("nan")),
                "pinwheel_density_final": orient.get("pinwheel_density_per_mm2", float("nan")),
                "response_rate_hz_final": orient.get("mean_response_rate_hz", float("nan")),
                "weighted_mean_distance_um": wiring.get("weighted_mean_distance_um", float("nan")),
                "added_weight_fraction": wiring.get("added_weight_fraction", float("nan")),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "condition_comparison.csv", index=False)
    plot_condition_comparison(out_dir, rows)
    try:
        comparison_table = df.to_markdown(index=False)
    except Exception:
        comparison_table = df.to_csv(index=False)
    readme = [
        "# Response-Derived OP Wiring Training",
        "",
        "This run optimizes Allen-V1 recurrent sign-preserving gains using only a response-derived orientation-map organization loss.",
        "LGN->V1 virtual afferents are fixed; no LGN RF candidate edges or image reconstruction objective are used.",
        "",
        "## Conditions",
        "",
        comparison_table,
        "",
        "## Training Stimulus",
        "",
        f"- Drifting grating directions: {int(args.n_directions)}",
        f"- Repeats in generated movie: {int(args.repeats)}",
        f"- Training trials: {int(train_data.trials.shape[0])}",
        f"- Eval trials: {int(eval_data.trials.shape[0])}",
        f"- Trial window: {float(train_data.window_duration_ms):.1f} ms, including gray pre-period",
        f"- Response window used for OP/rate: {float(train_data.response_duration_ms):.1f} ms",
        f"- Response rate mode: `{args.response_rate_mode}`",
        f"- BKG rate: {float(args.bkg_rate_hz):.1f} Hz",
        "",
        "## Loss",
        "",
        "Preferred orientation and OSI are recomputed from grating response rates at every optimization step.",
        "The total loss combines local OP smoothness, global diversity, optional local diversity, OSI floor, rate homeostasis, silence penalty, gain regularization, input/output budget, and recurrent wire budget.",
        "",
        "## Input Summary",
        "",
        "```json",
        json.dumps(input_summary, indent=2, ensure_ascii=False, default=json_default),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def maybe_open_figures(out_dir: Path, args: argparse.Namespace) -> None:
    if not bool(args.open_images):
        return
    targets = [out_dir / "condition_op_map_comparison.png"]
    for path in targets:
        if path.exists():
            os.system(f"xdg-open {path} >/dev/null 2>&1 &")


def main() -> None:
    args = parse_args()
    conditions = args.condition or ["current_untrained", "current_loss_train", "long_ei_loss_train"]
    run_name = args.run_name or time.strftime("run15_response_op_%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root).expanduser().resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")

    log(f"Output directory: {out_dir}")
    processed_cache = local_processed_cache_path(Path(args.processed_cache), Path(args.local_cache_copy_dir) if args.local_cache_copy_dir is not None else None)
    log(f"Building ENACTOME Allen-V1 bundle from {processed_cache}")
    bundle = build_bundle(processed_cache, Path(args.model_config).expanduser().resolve())
    log("Computing GLIF constants and loading cortical coordinates")
    constants = glif3.compute_glif_constants(bundle.processed_data, dt_ms=float(args.dt_ms))
    coords_df = load_selected_node_coords(
        Path(args.model_config).expanduser().resolve(),
        np.asarray(bundle.selected_node_ids),
        cache_path=out_dir / "selected_node_coords.csv",
    )
    coords_xz = coords_df[["x", "z"]].to_numpy(np.float32)
    full_l23e = select_l23e_indices(bundle)
    sample_coords_full = coords_df.iloc[full_l23e][["x", "z"]].to_numpy(np.float32)
    sample_indices = subsample_spread(
        full_l23e,
        sample_coords_full,
        max_count=int(args.max_l23e_readout),
        seed=int(args.l23e_readout_seed),
        mode=str(args.l23e_readout_mode),
    )
    sample_coords = coords_df.iloc[sample_indices][["x", "z"]].to_numpy(np.float32)
    np.savez_compressed(
        out_dir / "sampled_l23e_readout.npz",
        sample_indices=np.asarray(sample_indices, dtype=np.int32),
        selected_node_ids=np.asarray(bundle.selected_node_ids, dtype=np.int64),
        sample_coords=sample_coords,
        full_l23e_count=np.asarray(int(full_l23e.size), dtype=np.int32),
    )
    log(f"Sampled L2/3E readout: {sample_indices.size}/{full_l23e.size}")

    v1_config, trials, input_summary = prepare_stimulus_inputs(args, out_dir, bundle)
    train_idx, eval_idx = select_train_eval_indices(trials, args)
    log(f"Selected train/eval trials: train={train_idx.size} eval={eval_idx.size}")
    train_data = build_batched_trial_data(
        config_path=v1_config,
        bundle=bundle,
        trials=trials,
        trial_indices=train_idx,
        dt_ms=float(args.dt_ms),
        requested_capacity=int(args.max_events_per_step),
        cache_dir=out_dir / "train_input_cache",
        include_bkg=True,
    )
    eval_data = build_batched_trial_data(
        config_path=v1_config,
        bundle=bundle,
        trials=trials,
        trial_indices=eval_idx,
        dt_ms=float(args.dt_ms),
        requested_capacity=int(args.max_events_per_step),
        cache_dir=out_dir / "eval_input_cache",
        include_bkg=True,
    )
    split = {
        "train_indices": train_idx.tolist(),
        "eval_indices": eval_idx.tolist(),
        "train_orientations_deg": train_data.orientations_deg.tolist(),
        "eval_orientations_deg": eval_data.orientations_deg.tolist(),
        "train_batch_stats": train_data.batch_stats,
        "eval_batch_stats": eval_data.batch_stats,
    }
    (out_dir / "trial_split.json").write_text(json.dumps(split, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")

    log("Building recurrent and virtual CSR specs")
    recurrent_csr, virtual_csr = build_recurrent_virtual_csrs(bundle)
    base_recurrent_table = csr_to_edge_table(recurrent_csr, int(constants.num_neurons), coords_xz, is_added=False)
    log(f"Base graph: recurrent_edges={base_recurrent_table.data.size} virtual_edges={virtual_csr.data.size}")
    smooth_pairs = build_neighbor_pairs(
        sample_coords,
        radius_um=float(args.neighbor_radius_um),
        k=int(args.neighbor_k),
        sigma_um=float(args.neighbor_sigma_um),
    )
    local_pairs = build_neighbor_pairs(
        sample_coords,
        radius_um=float(args.local_diversity_radius_um),
        k=int(args.local_diversity_k),
        sigma_um=float(args.local_diversity_sigma_um),
    )
    np.savez_compressed(
        out_dir / "op_loss_neighborhoods.npz",
        smooth_i=smooth_pairs[0],
        smooth_j=smooth_pairs[1],
        smooth_w=smooth_pairs[2],
        local_i=local_pairs[0],
        local_j=local_pairs[1],
        local_w=local_pairs[2],
    )

    summaries = []
    for condition in conditions:
        log(f"Running condition: {condition}")
        summaries.append(
            run_condition(
                condition=str(condition),
                args=args,
                out_dir=out_dir,
                bundle=bundle,
                constants=constants,
                coords_df=coords_df,
                coords_xz=coords_xz,
                sample_indices=sample_indices,
                train_data=train_data,
                eval_data=eval_data,
                base_recurrent_table=base_recurrent_table,
                base_virtual_csr=virtual_csr,
                smooth_pairs=smooth_pairs,
                local_pairs=local_pairs,
            )
        )
    write_combined_outputs(out_dir, summaries, args, input_summary, train_data, eval_data)
    maybe_open_figures(out_dir, args)
    log(f"Done. Results written to {out_dir}")


if __name__ == "__main__":
    main()
