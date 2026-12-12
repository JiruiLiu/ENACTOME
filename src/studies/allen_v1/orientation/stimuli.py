#!/usr/bin/env python
"""Generate drifting gratings, cache LGN/background spikes and save V1 responses in SONATA
HDF5.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd


from enactome.paths import PACKAGE_ROOT, OUTPUTS, ALLEN_ROOT, EXPERIMENT_DATA, relative_config_paths
ROOT = PACKAGE_ROOT
CORE = PACKAGE_ROOT
OUT_ROOT = OUTPUTS / "orientation"
DEFAULT_MODEL_CONFIG = PACKAGE_ROOT / "configs" / "allen.json"
DEFAULT_CACHE = EXPERIMENT_DATA / "orientation" / "initial_reference" / "processed_patch.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="3", help="CUDA_VISIBLE_DEVICES value used before importing JAX.")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--processed-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--n-directions", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=10)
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
    parser.add_argument("--random-seed", type=int, default=20260721)
    parser.add_argument("--lgn-batch-size", type=int, default=256)
    parser.add_argument("--lgn-spike-workers", type=int, default=8)
    parser.add_argument("--v1-dt-ms", type=float, default=1.0)
    parser.add_argument("--v1-input-capacity", type=int, default=1024)
    parser.add_argument("--v1-event-capacity", type=int, default=65536)
    parser.add_argument("--bkg-rate-hz", type=float, default=1000.0)
    parser.add_argument("--edge-block-size", type=int, default=256)
    parser.add_argument("--max-sampled-neurons", type=int, default=0)
    parser.add_argument("--full-lgn", action="store_true", help="Evaluate all LGN nodes, not only LGN nodes used by the processed V1 cache.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def import_core_modules(gpu: str) -> Dict[str, Any]:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.80")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome_matplotlib")

    import jax
    import jax.numpy as jnp
    import enactome.api as glif3
    from enactome.dynamics import apply_event_updates, build_step_events, glif_step, initial_state
    from enactome.inputs import (
        build_bundle,
        build_spike_cache,
        build_window_batch,
        resolve_spike_inputs,
        resolve_virtual_maps,
    )
    import enactome.studies.allen_v1.lgn as run_LGN

    return {
        "jax": jax,
        "jnp": jnp,
        "glif3": glif3,
        "apply_event_updates": apply_event_updates,
        "build_step_events": build_step_events,
        "glif_step": glif_step,
        "initial_state": initial_state,
        "build_bundle": build_bundle,
        "build_spike_cache": build_spike_cache,
        "build_window_batch": build_window_batch,
        "resolve_spike_inputs": resolve_spike_inputs,
        "resolve_virtual_maps": resolve_virtual_maps,
        "run_LGN": run_LGN,
    }


def frames_for_ms(ms: float, frame_rate_hz: float) -> int:
    frames = int(round(float(ms) * float(frame_rate_hz) / 1000.0))
    return max(1, frames)


def drifting_grating_frames(
    direction_deg: float,
    *,
    stim_frames: int,
    frame_rate_hz: float,
    width: int,
    height: int,
    spatial_frequency_cpd: float,
    temporal_frequency_hz: float,
    pixels_per_degree: float,
    contrast: float,
) -> np.ndarray:
    x_deg = (np.arange(int(width), dtype=np.float32) - (int(width) - 1) / 2.0) / float(pixels_per_degree)
    y_deg = (np.arange(int(height), dtype=np.float32) - (int(height) - 1) / 2.0) / float(pixels_per_degree)
    yy, xx = np.meshgrid(y_deg, x_deg, indexing="ij")
    theta = np.deg2rad(float(direction_deg))
    carrier = xx * np.cos(theta) + yy * np.sin(theta)
    t_s = np.arange(int(stim_frames), dtype=np.float32) / float(frame_rate_hz)
    phase = 2.0 * np.pi * (
        float(spatial_frequency_cpd) * carrier[None, :, :]
        - float(temporal_frequency_hz) * t_s[:, None, None]
    )
    return (float(contrast) * np.cos(phase)).astype(np.float32, copy=False)


def generate_drifting_gratings_movie(args: argparse.Namespace, run_dir: Path) -> Tuple[Path, Path, Dict[str, Any]]:
    movie_path = run_dir / "movie_drifting_gratings.npz"
    trials_path = run_dir / "trials_drifting_gratings.csv"
    summary_path = run_dir / "stimulus_drifting_gratings_summary.json"
    if movie_path.exists() and trials_path.exists() and summary_path.exists() and not args.force:
        return movie_path, trials_path, json.loads(summary_path.read_text(encoding="utf-8"))

    rng = np.random.default_rng(int(args.random_seed))
    baseline_frames = frames_for_ms(args.baseline_ms, args.frame_rate_hz)
    stim_frames = frames_for_ms(args.stim_ms, args.frame_rate_hz)
    baseline_ms = 1000.0 * baseline_frames / float(args.frame_rate_hz)
    stim_ms = 1000.0 * stim_frames / float(args.frame_rate_hz)
    trial_frames = baseline_frames + stim_frames
    trial_ms = baseline_ms + stim_ms

    directions = np.linspace(0.0, 360.0, int(args.n_directions), endpoint=False, dtype=np.float64)
    conditions = [(float(direction), int(rep)) for rep in range(int(args.repeats)) for direction in directions]
    order = rng.permutation(len(conditions))
    ordered = [conditions[int(i)] for i in order]

    n_trials = len(ordered)
    n_frames = n_trials * trial_frames + 1
    movie = np.zeros((n_frames, int(args.height), int(args.width)), dtype=np.float32)
    gratings = {
        float(direction): drifting_grating_frames(
            float(direction),
            stim_frames=stim_frames,
            frame_rate_hz=float(args.frame_rate_hz),
            width=int(args.width),
            height=int(args.height),
            spatial_frequency_cpd=float(args.spatial_frequency_cpd),
            temporal_frequency_hz=float(args.temporal_frequency_hz),
            pixels_per_degree=float(args.pixels_per_degree),
            contrast=float(args.contrast),
        )
        for direction in directions
    }

    rows = []
    for trial_id, (direction, rep) in enumerate(ordered):
        frame0 = trial_id * trial_frames
        stim0 = frame0 + baseline_frames
        stim1 = stim0 + stim_frames
        movie[stim0:stim1] = gratings[float(direction)]
        trial_start_ms = 1000.0 * frame0 / float(args.frame_rate_hz)
        stim_start_ms = 1000.0 * stim0 / float(args.frame_rate_hz)
        stim_stop_ms = 1000.0 * stim1 / float(args.frame_rate_hz)
        trial_stop_ms = trial_start_ms + trial_ms
        response_start_ms = stim_start_ms + float(args.response_latency_ms)
        response_stop_ms = min(response_start_ms + float(args.response_window_ms), stim_stop_ms, trial_stop_ms)
        rows.append(
            {
                "trial_id": int(trial_id),
                "repeat": int(rep),
                "direction_deg": float(direction),
                "orientation_deg": float(direction % 180.0),
                "spatial_frequency_cpd": float(args.spatial_frequency_cpd),
                "temporal_frequency_hz": float(args.temporal_frequency_hz),
                "baseline_start_ms": float(trial_start_ms),
                "baseline_stop_ms": float(trial_start_ms + baseline_ms),
                "stim_start_ms": float(stim_start_ms),
                "stim_stop_ms": float(stim_stop_ms),
                "start_ms": float(response_start_ms),
                "stop_ms": float(response_stop_ms),
            }
        )

    np.savez_compressed(movie_path, movie=movie)
    trials = pd.DataFrame(rows)
    trials.to_csv(trials_path, index=False)
    summary = {
        "movie_npz": str(movie_path),
        "trials_csv": str(trials_path),
        "movie_shape_fhw": [int(v) for v in movie.shape],
        "frame_rate_hz": float(args.frame_rate_hz),
        "duration_s": float(n_frames / float(args.frame_rate_hz)),
        "n_directions": int(args.n_directions),
        "directions_deg": [float(v) for v in directions],
        "repeats": int(args.repeats),
        "baseline_ms_actual": float(baseline_ms),
        "stim_ms_actual": float(stim_ms),
        "trial_ms_actual": float(trial_ms),
        "response_latency_ms": float(args.response_latency_ms),
        "response_window_ms": float(args.response_window_ms),
        "spatial_frequency_cpd": float(args.spatial_frequency_cpd),
        "temporal_frequency_hz": float(args.temporal_frequency_hz),
        "pixels_per_degree": float(args.pixels_per_degree),
        "contrast": float(args.contrast),
        "intensity": {"gray": 0.0, "min": float(movie.min()), "max": float(movie.max())},
        "note": "Full-field drifting sinusoidal gratings; gray baseline frames are exactly 0.",
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return movie_path, trials_path, summary

def write_wrapper_lgn_config(args: argparse.Namespace, run_dir: Path, movie_path: Path, stim_summary: Dict[str, Any]) -> Path:
    network_path = run_dir / "lgn_network_drifting_gratings.json"
    simulation_path = run_dir / "lgn_simulation_drifting_gratings.json"
    wrapper_path = run_dir / "config_lgn_drifting_gratings.wrapper.json"
    allen_dir = ALLEN_ROOT
    network = {
        "manifest": {
            "$BASE_DIR": str(allen_dir),
            "$NETWORK_DIR": str(allen_dir / "network"),
            "$COMPONENTS_DIR": str(allen_dir / "components"),
        },
        "components": {"filter_models_dir": str(allen_dir / "components" / "filter_models")},
        "networks": {
            "nodes": [
                {
                    "nodes_file": str(allen_dir / "network" / "lgn_nodes.h5"),
                    "node_types_file": str(allen_dir / "network" / "lgn_node_types.csv"),
                }
            ]
        },
    }
    simulation = {
        "manifest": {"$OUTPUT_DIR": str(run_dir)},
        "run": {"tstop": float(stim_summary["duration_s"]) * 1000.0, "dt": 0.25},
        "conditions": {"jitter_lower": 0.75, "jitter_upper": 1.25},
        "inputs": {
            "movie": {
                "input_type": "movie",
                "module": "movie",
                "data_file": str(movie_path),
                "frame_rate": float(args.frame_rate_hz),
                "evaluation_options": {"separable": True},
            }
        },
        "output": {
            "output_dir": str(run_dir),
            "rates_h5": str(run_dir / "rates_lgn_drifting_gratings.h5"),
            "spikes_file": str(run_dir / "spikes_lgn_drifting_gratings.h5"),
        },
    }
    wrapper = {"network": network_path.name, "simulation": simulation_path.name}
    network_path.write_text(json.dumps(relative_config_paths(network, run_dir), indent=2, ensure_ascii=False), encoding="utf-8")
    simulation_path.write_text(json.dumps(relative_config_paths(simulation, run_dir), indent=2, ensure_ascii=False), encoding="utf-8")
    wrapper_path.write_text(json.dumps(wrapper, indent=2, ensure_ascii=False), encoding="utf-8")
    return wrapper_path


def write_spike_h5(path: Path, population: str, spike_data: Dict[int, Sequence[float]]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    node_chunks = []
    time_chunks = []
    for node_id in sorted(int(k) for k in spike_data.keys()):
        times = np.asarray(spike_data.get(node_id, ()), dtype=np.float64)
        if times.size == 0:
            continue
        times = np.sort(times)
        node_chunks.append(np.full(times.shape, int(node_id), dtype=np.int64))
        time_chunks.append(times.astype(np.float64, copy=False))
    if node_chunks:
        node_ids = np.concatenate(node_chunks)
        timestamps = np.concatenate(time_chunks)
    else:
        node_ids = np.empty((0,), dtype=np.int64)
        timestamps = np.empty((0,), dtype=np.float64)

    with h5py.File(path, "w") as h5:
        grp = h5.create_group(f"spikes/{population}")
        grp.create_dataset("node_ids", data=node_ids, compression="gzip", shuffle=True)
        grp.create_dataset("timestamps", data=timestamps, compression="gzip", shuffle=True)
        grp["node_ids"].attrs["sorting"] = "by_id"
        grp["timestamps"].attrs["units"] = "ms"
    return {
        "spikes_h5": str(path),
        "population": str(population),
        "spike_count": int(node_ids.size),
        "spiking_nodes": int(np.unique(node_ids).size) if node_ids.size else 0,
        "timestamp_min_ms": float(timestamps.min()) if timestamps.size else None,
        "timestamp_max_ms": float(timestamps.max()) if timestamps.size else None,
    }




def rate_to_spike_train_safe(
    t_ms: np.ndarray,
    rate_hz: np.ndarray,
    random_seed: int,
    *,
    max_spike_probability: float = 0.1,
) -> List[float]:
    spike_times: List[float] = []
    rng = random.Random(int(random_seed))
    t_ms = np.asarray(t_ms, dtype=np.float64)
    rate_hz = np.asarray(rate_hz, dtype=np.float64)
    for k in range(0, len(rate_hz) - 1):
        delta_t = float(t_ms[k + 1] - t_ms[k])
        expected_spikes = float(rate_hz[k]) / 1000.0 * delta_t
        if expected_spikes <= 0.0 or not np.isfinite(expected_spikes):
            continue
        n_bins = 1 if expected_spikes <= max_spike_probability else int(math.ceil(expected_spikes / max_spike_probability))
        t_base = float(t_ms[k])
        t_bin = delta_t / float(n_bins)
        p_spike_bin = expected_spikes / float(n_bins)
        for _ in range(n_bins):
            if rng.random() < p_spike_bin:
                spike_times.append(t_base + rng.random() * t_bin)
            t_base += t_bin
    return spike_times


def rates_to_spikes_safe(
    times_s: np.ndarray,
    rates: np.ndarray,
    node_ids: Sequence[int],
    random_seed: int,
) -> Dict[int, List[float]]:
    rng = np.random.RandomState(int(random_seed))
    seeds = np.asarray([int(rng.randint(10000)) for _ in range(len(node_ids))], dtype=np.int64)
    times_ms = np.asarray(times_s, dtype=np.float64) * 1000.0
    out: Dict[int, List[float]] = {}
    for node_id, rate, seed in zip(np.asarray(node_ids, dtype=np.int64), np.asarray(rates), seeds):
        spikes = rate_to_spike_train_safe(times_ms, np.asarray(rate, dtype=np.float64), int(seed))
        if spikes:
            out[int(node_id)] = sorted(set(float(v) for v in spikes))
    return out


def generate_bkg_spikes(path: Path, duration_ms: float, seed: int, rate_hz: float = 1000.0, force: bool = False) -> Dict[str, Any]:
    if path.exists() and not force:
        with h5py.File(path, "r") as h5:
            grp = h5["spikes/bkg"] if "spikes/bkg" in h5 else h5["spikes/lgn"]
            n = int(grp["timestamps"].shape[0])
            tmax = float(grp["timestamps"][-1]) if n else None
            attrs = dict(grp.attrs)
        return {
            "spikes_h5": str(path),
            "population": "bkg",
            "spike_count": n,
            "timestamp_max_ms": tmax,
            "rate_hz": float(attrs.get("rate_hz", rate_hz)),
            "reused": True,
        }
    rng = np.random.default_rng(int(seed))
    times = []
    t = 0.0
    while True:
        t += float(rng.exponential(1000.0 / float(rate_hz)))
        if t >= float(duration_ms):
            break
        times.append(t)
    summary = write_spike_h5(path, "bkg", {0: times})
    with h5py.File(path, "a") as h5:
        grp = h5["spikes/bkg"]
        grp.attrs["rate_hz"] = float(rate_hz)
        grp.attrs["algorithm"] = "homogeneous Poisson background spike train"
    summary.update({"rate_hz": float(rate_hz)})
    return summary


def lgn_node_indices_from_virtual_ids(bundle: Any, lgn_nodes_h5: Path) -> Tuple[np.ndarray, np.ndarray]:
    needed_node_ids = np.asarray(sorted({-int(vid) - 1 for vid in bundle.sparse_virtual_ids}), dtype=np.int64)
    with h5py.File(lgn_nodes_h5, "r") as h5:
        all_ids = np.asarray(h5["nodes/lgn/node_id"][:], dtype=np.int64)
    pos = {int(node_id): i for i, node_id in enumerate(all_ids)}
    missing = [int(v) for v in needed_node_ids if int(v) not in pos]
    if missing:
        raise KeyError(f"Missing LGN node ids in nodes file: {missing[:10]}")
    indices = np.asarray([pos[int(v)] for v in needed_node_ids], dtype=np.int64)
    return needed_node_ids, indices


def run_lgn(args: argparse.Namespace, modules: Dict[str, Any], wrapper_path: Path, bundle: Any, run_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    out_h5 = run_dir / "spikes_lgn_drifting_gratings.h5"
    summary_path = run_dir / "lgn_drifting_gratings_summary.json"
    if out_h5.exists() and summary_path.exists() and not args.force:
        return out_h5, json.loads(summary_path.read_text(encoding="utf-8"))

    run_LGN = modules["run_LGN"]
    lgn_nodes_h5 = ALLEN_ROOT / "network" / "lgn_nodes.h5"
    if bool(args.full_lgn):
        with h5py.File(lgn_nodes_h5, "r") as h5:
            all_lgn_ids = np.asarray(h5["nodes/lgn/node_id"][:], dtype=np.int64)
        needed_lgn_ids = all_lgn_ids
        node_indices = np.arange(int(all_lgn_ids.size), dtype=np.int64)
    else:
        needed_lgn_ids, node_indices = lgn_node_indices_from_virtual_ids(bundle, lgn_nodes_h5)
    t0 = time.perf_counter()
    movie, unit_specs, cell_specs, meta = run_LGN._load_lgn_specs(
        wrapper_path,
        node_indices=node_indices.tolist(),
        use_cache=True,
        rebuild_cache=False,
        cache_dir=run_dir / "cache_lgn_specs",
    )
    from .lgn import evaluate_frame_rates
    node_ids, rates, rate_meta = evaluate_frame_rates(
        unit_specs,
        cell_specs,
        movie,
        batch_size=int(args.lgn_batch_size),
    )
    spike_t0 = time.perf_counter()
    spike_data = rates_to_spikes_safe(movie.t_range, rates, node_ids, int(args.random_seed))
    spike_sec = time.perf_counter() - spike_t0
    h5_summary = write_spike_h5(out_h5, "lgn", spike_data)
    summary = {
        "stage": "lgn",
        "engine": "ENACTOME JAX separable LGN",
        "config": str(wrapper_path),
        "lgn_nodes_requested": int(needed_lgn_ids.size),
        "lgn_nodes_returned": int(len(node_ids)),
        "n_units": int(len(unit_specs)),
        "movie_shape_fhw": [int(v) for v in movie.data.shape],
        "frame_rate_hz": float(movie.frame_rate),
        "duration_s": float(movie.data.shape[0] / float(movie.frame_rate)),
        "rate_eval_sec": float(rate_meta["rate_eval_sec"]),
        "spike_gen_sec": float(spike_sec),
        "total_sec": float(time.perf_counter() - t0),
        "spikes": h5_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_h5, summary


def write_v1_config(args: argparse.Namespace, run_dir: Path, lgn_h5: Path, bkg_h5: Path, duration_ms: float) -> Path:
    base_cfg = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    allen_dir = ALLEN_ROOT
    base_cfg["manifest"] = {
        "$BASE_DIR": str(allen_dir),
        "$NETWORK_DIR": str(allen_dir / "network"),
        "$COMPONENTS_DIR": str(allen_dir / "components"),
        "$OUTPUT_DIR": str(run_dir),
    }
    base_cfg["components"] = {
        "filter_models_dir": str(allen_dir / "components" / "filter_models"),
        "point_neuron_models_dir": str(allen_dir / "components" / "cell_models" / "nest_models"),
        "synaptic_models_dir": str(allen_dir / "components" / "synaptic_models"),
    }
    base_cfg["run"] = {
        "tstart": 0.0,
        "tstop": float(duration_ms),
        "duration": float(duration_ms),
        "dt": float(args.v1_dt_ms),
    }
    base_cfg["inputs"] = {
        "lgn_spikes": {
            "input_type": "spikes",
            "module": "h5",
            "input_file": str(lgn_h5),
            "node_set": "lgn",
        },
        "BKG_spikes": {
            "input_type": "spikes",
            "module": "h5",
            "input_file": str(bkg_h5),
            "node_set": "bkg",
        },
    }
    base_cfg["output"] = {
        "log_file": str(run_dir / "log_v1_drifting_gratings.txt"),
        "output_dir": str(run_dir),
        "spikes_file": str(run_dir / "spikes_v1_drifting_gratings.h5"),
        "quiet_simulator": True,
    }
    out = run_dir / "config_v1_drifting_gratings_enactome.json"
    out.write_text(json.dumps(relative_config_paths(base_cfg, run_dir), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def build_simulation_spec(modules: Dict[str, Any], bundle: Any, sample_indices: np.ndarray, args: argparse.Namespace, total_steps: int, event_capacity: int):
    glif3 = modules["glif3"]
    jnp = modules["jnp"]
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
    csr = glif3.merge_csr_specs(recurrent, virtual)
    frame_step_index = np.arange(int(total_steps), dtype=np.int32)
    frame_counts = np.ones((int(total_steps),), dtype=np.float32)
    spec = glif3.SimulationSpec(
        csr_shape=csr.shape,
        csr_indptr=csr.indptr,
        csr_cols=csr.cols,
        num_virtual_sources=len(processed.connectivity.virtual_id_list),
        sample_neuron_indices=jnp.asarray(sample_indices, dtype=jnp.int32),
        frame_step_index=jnp.asarray(frame_step_index, dtype=jnp.int32),
        frame_counts=jnp.asarray(frame_counts, dtype=jnp.float32),
        total_steps=int(total_steps),
        warmup_steps=0,
        frames_per_window=int(total_steps),
        temporal_context_bins=1,
        rate_filter_alpha=0.0,
        dt_sec=float(args.v1_dt_ms) / 1000.0,
        rate_scale=100.0,
        max_events=int(event_capacity),
        edge_block_size=int(args.edge_block_size),
    )
    return spec, csr


def select_sample_indices(bundle: Any, max_sampled_neurons: int) -> np.ndarray:
    labels = np.char.lower(np.asarray(bundle.layer_labels).astype(str))
    is_l23 = (np.char.find(labels, "l23") >= 0) | (np.char.find(labels, "l2/3") >= 0)
    sample = np.flatnonzero(np.asarray(bundle.is_excitatory, dtype=bool) & is_l23).astype(np.int32)
    if sample.size == 0:
        sample = np.asarray(bundle.excitatory_indices, dtype=np.int32)
    if int(max_sampled_neurons) > 0 and sample.size > int(max_sampled_neurons):
        sample = sample[: int(max_sampled_neurons)]
    return sample.astype(np.int32, copy=False)


def run_v1(args: argparse.Namespace, modules: Dict[str, Any], config_path: Path, bundle: Any, duration_ms: float, run_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    out_h5 = run_dir / "spikes_v1_drifting_gratings.h5"
    summary_path = run_dir / "v1_drifting_gratings_summary.json"
    simulated_ids_path = run_dir / "simulated_v1_node_ids.npy"
    sampled_ids_path = run_dir / "sampled_v1_node_ids.npy"
    if out_h5.exists() and summary_path.exists() and not args.force:
        return out_h5, json.loads(summary_path.read_text(encoding="utf-8"))

    jax = modules["jax"]
    jnp = modules["jnp"]
    glif3 = modules["glif3"]
    build_spike_cache = modules["build_spike_cache"]
    build_window_batch = modules["build_window_batch"]
    resolve_spike_inputs = modules["resolve_spike_inputs"]
    resolve_virtual_maps = modules["resolve_virtual_maps"]
    build_step_events = modules["build_step_events"]
    apply_event_updates = modules["apply_event_updates"]
    glif_step = modules["glif_step"]
    initial_state = modules["initial_state"]

    total_steps = int(math.ceil(float(duration_ms) / float(args.v1_dt_ms)))
    sample_indices = select_sample_indices(bundle, int(args.max_sampled_neurons))
    np.save(simulated_ids_path, np.asarray(bundle.selected_node_ids, dtype=np.int64))
    np.save(sampled_ids_path, np.asarray(bundle.selected_node_ids, dtype=np.int64)[sample_indices])

    spec, csr = build_simulation_spec(
        modules,
        bundle,
        sample_indices,
        args,
        total_steps=total_steps,
        event_capacity=int(args.v1_event_capacity),
    )
    constants = glif3.compute_glif_constants(bundle.processed_data, dt_ms=float(args.v1_dt_ms))
    params = glif3.SynapseParams(weights=csr.data)

    spike_files = resolve_spike_inputs(config_path)
    virtual_maps = resolve_virtual_maps(config_path)
    lgn_cache = build_spike_cache(
        spike_files["lgn"],
        bundle.sparse_virtual_ids,
        population="lgn",
        virtual_id_to_node_id=virtual_maps.get("lgn", {}),
        index_cache_dir=run_dir / "cache_spike_index",
    )
    bkg_cache = None
    if "bkg" in spike_files and bundle.background_virtual_ids:
        bkg_cache = build_spike_cache(
            spike_files["bkg"],
            bundle.background_virtual_ids,
            population="bkg",
            virtual_id_to_node_id=virtual_maps.get("bkg", {}),
            index_cache_dir=run_dir / "cache_spike_index",
        )

    step = glif3.ScheduleStep(tag="drifting_gratings_rf_full", start_sec=0.0, duration_sec=float(duration_ms) / 1000.0)
    rows, indices, weights, actual_count = glif3.build_window_events(
        lgn_cache,
        bundle.sparse_virtual_ids,
        bundle.all_virtual_id_to_col,
        step,
        total_steps=int(total_steps),
        dt_ms=float(args.v1_dt_ms),
        background_spike_cache=bkg_cache,
        background_virtual_ids=bundle.background_virtual_ids,
    )
    max_input_events = int(np.bincount(rows, minlength=total_steps + 1).max()) if rows.size else 1
    aligned_input_events = int(math.ceil(max(1, max_input_events) / 64.0) * 64)
    input_capacity = max(int(args.v1_input_capacity), aligned_input_events)
    batch, counts, input_stats = build_window_batch(
        [(rows, indices, weights, int(actual_count))],
        total_steps=int(total_steps),
        max_events_per_step=int(input_capacity),
    )
    if int(input_stats["sparse_input_row_overflow_count"]) != 0:
        raise RuntimeError(f"Input event table overflow: {input_stats}")

    @jax.jit
    def run_one(window_batch):
        state = initial_state(constants, 1, event_capacity=int(spec.max_events))
        event_sum0 = jnp.asarray(0.0, dtype=jnp.float32)
        event_max0 = jnp.asarray(0.0, dtype=jnp.float32)
        event_overflow0 = jnp.asarray(0.0, dtype=jnp.float32)
        network_spike_sum0 = jnp.asarray(0.0, dtype=jnp.float32)
        sampled_spike_sum0 = jnp.asarray(0.0, dtype=jnp.float32)

        def scan_step(carry, step_idx):
            state, event_sum, event_max, event_overflow, network_spike_sum, sampled_spike_sum = carry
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
                (1, int(spec.csr_shape[1])),
            )
            syn_updates = updates.reshape((1, constants.num_receptors, constants.num_neurons))
            state, spikes = glif_step(constants, state, syn_updates)
            write_slot = state["buffer_step"]
            state = dict(state)
            spike_batch, spike_row, spike_value, spike_count = glif3.build_events(
                jax.lax.stop_gradient(spikes),
                max_events=int(spec.max_events),
            )
            state["event_batch_ring"] = state["event_batch_ring"].at[write_slot].set(spike_batch)
            state["event_row_ring"] = state["event_row_ring"].at[write_slot].set(spike_row)
            state["event_value_ring"] = state["event_value_ring"].at[write_slot].set(spike_value)
            state["event_count_ring"] = state["event_count_ring"].at[write_slot].set(spike_count)
            state["buffer_step"] = (state["buffer_step"] + 1) % (constants.recurrent_max_delay + 1)
            sampled = spikes[0, spec.sample_neuron_indices] > 0.0
            event_sum = event_sum + event_count_f
            event_max = jnp.maximum(event_max, event_count_f)
            event_overflow = event_overflow + (event_count_f > float(spec.max_events)).astype(jnp.float32)
            network_spike_sum = network_spike_sum + jnp.sum(spikes)
            sampled_spike_sum = sampled_spike_sum + jnp.sum(sampled.astype(jnp.float32))
            return (
                state,
                event_sum,
                event_max,
                event_overflow,
                network_spike_sum,
                sampled_spike_sum,
            ), sampled

        final, sampled_spikes = jax.lax.scan(
            scan_step,
            (state, event_sum0, event_max0, event_overflow0, network_spike_sum0, sampled_spike_sum0),
            jnp.arange(int(spec.total_steps), dtype=jnp.int32),
        )
        _, event_sum, event_max, event_overflow, network_spike_sum, sampled_spike_sum = final
        return sampled_spikes, event_sum, event_max, event_overflow, network_spike_sum, sampled_spike_sum

    t0 = time.perf_counter()
    sampled_spikes, event_sum, event_max, event_overflow, network_spike_sum, sampled_spike_sum = jax.device_get(run_one(batch))
    sim_sec = time.perf_counter() - t0
    sampled_spikes = np.asarray(sampled_spikes, dtype=bool)
    sampled_node_ids = np.asarray(bundle.selected_node_ids, dtype=np.int64)[sample_indices]
    spike_data: Dict[int, List[float]] = {}
    dt = float(args.v1_dt_ms)
    for col, node_id in enumerate(sampled_node_ids.tolist()):
        spike_steps = np.flatnonzero(sampled_spikes[:, col])
        if spike_steps.size:
            spike_data[int(node_id)] = (spike_steps.astype(np.float64) * dt).tolist()
    h5_summary = write_spike_h5(out_h5, "v1", spike_data)
    duration_s = float(duration_ms) / 1000.0
    summary = {
        "stage": "v1",
        "engine": "ENACTOME GLIF3 JAX/Pallas",
        "config": str(config_path),
        "processed_cache": str(args.processed_cache),
        "num_network_neurons": int(bundle.processed_data.population.num_neurons),
        "num_sampled_neurons": int(sampled_node_ids.size),
        "sampled_v1_node_ids_npy": str(sampled_ids_path),
        "simulated_v1_node_ids_npy": str(simulated_ids_path),
        "duration_ms": float(duration_ms),
        "dt_ms": float(args.v1_dt_ms),
        "total_steps": int(total_steps),
        "input_capacity_per_step": int(input_capacity),
        "event_capacity": int(args.v1_event_capacity),
        "input_stats": input_stats,
        "input_actual_events": int(actual_count),
        "event_sum": float(event_sum),
        "event_max": float(event_max),
        "event_overflow_steps": float(event_overflow),
        "network_spike_sum": float(network_spike_sum),
        "sampled_spike_sum": float(sampled_spike_sum),
        "network_mean_rate_hz": float(network_spike_sum) / (float(bundle.processed_data.population.num_neurons) * duration_s),
        "sampled_mean_rate_hz": float(sampled_spike_sum) / (float(sampled_node_ids.size) * duration_s),
        "runtime_sec": float(sim_sec),
        "spikes": h5_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_h5, summary


def sync_for_notebook(run_dir: Path, out_root: Path) -> None:
    for name in [
        "spikes_v1_drifting_gratings.h5",
        "trials_drifting_gratings.csv",
        "sampled_v1_node_ids.npy",
        "simulated_v1_node_ids.npy",
    ]:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, out_root / name)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.out_root) / "functional_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    modules = import_core_modules(str(args.gpu))
    print("JAX devices:", modules["jax"].devices(), flush=True)

    movie_path, trials_path, stim_summary = generate_drifting_gratings_movie(args, run_dir)
    wrapper_path = write_wrapper_lgn_config(args, run_dir, movie_path, stim_summary)

    build_bundle = modules["build_bundle"]
    bundle = build_bundle(Path(args.processed_cache), Path(args.model_config))
    print(
        f"Loaded processed cache: neurons={bundle.processed_data.population.num_neurons}, "
        f"virtual={len(bundle.all_virtual_ids)}, lgn_virtual={len(bundle.sparse_virtual_ids)}, "
        f"bkg_virtual={len(bundle.background_virtual_ids)}",
        flush=True,
    )

    lgn_h5, lgn_summary = run_lgn(args, modules, wrapper_path, bundle, run_dir)
    print("LGN summary:", json.dumps(lgn_summary, indent=2, ensure_ascii=False), flush=True)

    bkg_h5 = run_dir / "spikes_bkg_drifting_gratings.h5"
    bkg_summary = generate_bkg_spikes(
        bkg_h5,
        duration_ms=float(stim_summary["duration_s"]) * 1000.0,
        seed=int(args.random_seed) + 13,
        rate_hz=float(args.bkg_rate_hz),
        force=bool(args.force),
    )
    print("BKG summary:", json.dumps(bkg_summary, indent=2, ensure_ascii=False), flush=True)

    v1_config = write_v1_config(
        args,
        run_dir,
        lgn_h5,
        bkg_h5,
        duration_ms=float(stim_summary["duration_s"]) * 1000.0,
    )
    v1_h5, v1_summary = run_v1(
        args,
        modules,
        v1_config,
        bundle,
        duration_ms=float(stim_summary["duration_s"]) * 1000.0,
        run_dir=run_dir,
    )
    print("V1 summary:", json.dumps(v1_summary, indent=2, ensure_ascii=False), flush=True)

    sync_for_notebook(run_dir, Path(args.out_root))
    final_summary = {
        "stimulus": stim_summary,
        "lgn": lgn_summary,
        "bkg": bkg_summary,
        "v1": v1_summary,
        "notebook_inputs": {
            "dg_spikes_h5": str(Path(args.out_root) / "spikes_v1_drifting_gratings.h5"),
            "dg_trials_csv": str(Path(args.out_root) / "trials_drifting_gratings.csv"),
            "simulated_v1_node_ids_npy": str(Path(args.out_root) / "simulated_v1_node_ids.npy"),
            "sampled_v1_node_ids_npy": str(Path(args.out_root) / "sampled_v1_node_ids.npy"),
        },
    }
    (run_dir / "orientation_pipeline_summary.json").write_text(
        json.dumps(final_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Done:", run_dir, flush=True)


if __name__ == "__main__":
    main()
