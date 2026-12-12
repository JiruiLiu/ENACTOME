#!/usr/bin/env python3
"""Compare complete V1 responses across input regimes with NEST."""

from __future__ import annotations

from . import protocol as _protocol
_protocol.configure("float32")
from enactome.precision import DTYPE_NAME

from enactome.precision import FLOAT_DTYPE

import argparse
import copy
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome_mplconfig")


from enactome.paths import PACKAGE_ROOT as ROOT, OUTPUTS, ALLEN_ROOT, resource_manifest, relative_config_paths

PACKAGE = OUTPUTS / "audits"
SOURCE = PACKAGE / "source_data"
FIGURES = PACKAGE / "figures"
TMP_ROOT = PACKAGE / "network_fidelity"
BASE_CONFIG = ROOT / "configs/allen.json"
BASE_LGN = ALLEN_ROOT / "inputs/spikes.trial_0.h5"
BASE_BKG = ALLEN_ROOT / "inputs/spikes.bkg.h5"
DEFAULT_CACHE = OUTPUTS / "model_cache/fidelity_v1.pkl"

REGIMES = {
    "sparse_lgn_only": {"lgn_start_ms": 0.0, "use_bkg": False},
    "sparse_lgn_bkg": {"lgn_start_ms": 0.0, "use_bkg": True},
    "elevated_lgn_bkg": {"lgn_start_ms": 600.0, "use_bkg": True},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_segment(source: Path, population: str, output: Path, start_ms: float, duration_ms: float) -> dict:
    import h5py
    import numpy as np

    with h5py.File(source, "r") as handle:
        node_ids = np.asarray(handle[f"spikes/{population}/node_ids"], dtype=np.int64)
        timestamps = np.asarray(handle[f"spikes/{population}/timestamps"], dtype=np.float64)
    keep = (timestamps >= float(start_ms)) & (timestamps < float(start_ms + duration_ms))
    node_ids = node_ids[keep]
    timestamps = timestamps[keep] - float(start_ms)
    order = np.lexsort((timestamps, node_ids))
    node_ids = node_ids[order]
    timestamps = timestamps[order]
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as handle:
        group = handle.create_group(f"spikes/{population}")
        group.create_dataset("node_ids", data=node_ids, compression="gzip", compression_opts=1)
        group.create_dataset("timestamps", data=timestamps, compression="gzip", compression_opts=1)
        group.attrs["sorting"] = "by_id"
    return {
        "path": str(output),
        "population": population,
        "source": str(source),
        "start_ms": float(start_ms),
        "duration_ms": float(duration_ms),
        "n_events": int(timestamps.size),
        "n_active_nodes": int(np.unique(node_ids).size),
        "sha256": sha256(output),
    }


def prepare_inputs(duration_ms: float) -> dict:
    manifest = {"duration_ms": float(duration_ms), "regimes": {}}
    for name, config in REGIMES.items():
        regime_dir = TMP_ROOT / "inputs" / name
        lgn_meta = write_segment(
            BASE_LGN,
            "lgn",
            regime_dir / "lgn.h5",
            float(config["lgn_start_ms"]),
            float(duration_ms),
        )
        bkg_meta = None
        if bool(config["use_bkg"]):
            bkg_meta = write_segment(
                BASE_BKG,
                "bkg",
                regime_dir / "bkg.h5",
                0.0,
                float(duration_ms),
            )
        manifest["regimes"][name] = {
            "definition": config,
            "lgn": lgn_meta,
            "bkg": bkg_meta,
        }
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    path = TMP_ROOT / "input_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return manifest


def stratified_sample(bundle, sample_size: int, seed: int):
    import numpy as np

    layers = np.asarray(bundle.layer_labels, dtype=str)
    excitatory = np.asarray(bundle.is_excitatory, dtype=bool)
    labels = np.asarray(
        [f"{layer}_{'E' if exc else 'I'}" for layer, exc in zip(layers, excitatory)],
        dtype=str,
    )
    rng = np.random.default_rng(int(seed))
    selected = []
    groups = sorted(np.unique(labels))
    allocations = {}
    remaining = int(sample_size)
    remaining_population = int(labels.size)
    for index, group in enumerate(groups):
        candidates = np.flatnonzero(labels == group)
        if index == len(groups) - 1:
            take = min(candidates.size, remaining)
        else:
            take = min(
                candidates.size,
                max(1, int(round(sample_size * candidates.size / labels.size))),
            )
            take = min(take, remaining - max(0, len(groups) - index - 1))
        selected.append(rng.choice(candidates, size=take, replace=False))
        allocations[group] = int(take)
        remaining -= int(take)
        remaining_population -= int(candidates.size)
    values = np.sort(np.concatenate(selected).astype(np.int32))
    if values.size < int(sample_size):
        pool = np.setdiff1d(np.arange(labels.size, dtype=np.int32), values)
        extra = rng.choice(pool, size=int(sample_size) - values.size, replace=False)
        values = np.sort(np.concatenate((values, extra)).astype(np.int32))
    elif values.size > int(sample_size):
        values = np.sort(rng.choice(values, size=int(sample_size), replace=False)).astype(np.int32)
    return values, labels, allocations


def build_runtime_config(regime: str, duration_ms: float, dt_ms: float, output_dir: Path) -> Path:
    raw = json.loads(BASE_CONFIG.read_text())
    runtime = copy.deepcopy(raw)
    runtime["manifest"].update(resource_manifest())
    base_dir = BASE_CONFIG.parent.resolve()
    runtime["manifest"]["$BASE_DIR"] = str(base_dir)
    runtime["manifest"]["$OUTPUT_DIR"] = str(output_dir)
    runtime["run"] = {
        **runtime.get("run", {}),
        "tstart": 0.0,
        "tstop": float(duration_ms),
        "dt": float(dt_ms),
        "n_thread": 1,
        "overwrite_output_dir": True,
        "print_time": False,
    }
    regime_dir = TMP_ROOT / "inputs" / regime
    runtime["inputs"] = {
        "lgn_spikes": {
            "input_type": "spikes",
            "module": "h5",
            "input_file": str(regime_dir / "lgn.h5"),
            "node_set": "lgn",
        }
    }
    if bool(REGIMES[regime]["use_bkg"]):
        runtime["inputs"]["bkg_spikes"] = {
            "input_type": "spikes",
            "module": "h5",
            "input_file": str(regime_dir / "bkg.h5"),
            "node_set": "bkg",
        }
    runtime["reports"] = {}
    runtime["output"] = {
        "output_dir": str(output_dir),
        "log_file": str(output_dir / "bmtk.log"),
        "quiet_simulator": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "config.fidelity.json"
    path.write_text(json.dumps(relative_config_paths(runtime, path.parent), indent=2) + "\n")
    return path


def run_nest(regime: str, duration_ms: float, dt_ms: float) -> None:
    import nest
    import numpy as np
    from bmtk.simulator import pointnet

    output_dir = TMP_ROOT / "runs" / regime / "nest"
    config_path = build_runtime_config(regime, duration_ms, dt_ms, output_dir)
    nest.set_verbosity("M_ERROR")
    started = time.perf_counter()
    configure = pointnet.Config.from_json(str(config_path))
    configure.build_env()
    graph = pointnet.PointNetwork.from_config(configure)
    simulator = pointnet.PointSimulator.from_config(configure, graph, n_thread=1)
    build_sec = time.perf_counter() - started
    input_started = time.perf_counter()
    for module in simulator._mods:
        if module.__class__.__name__ == "SpikesInputsMod":
            module.initialize(simulator)
    input_sec = time.perf_counter() - input_started
    node_ids = np.arange(230924, dtype=np.int64)
    nest_ids = np.asarray(graph.gid_map.get_nestids("v1", node_ids), dtype=np.int64)
    nest_order = np.argsort(nest_ids)
    sorted_nest_ids = nest_ids[nest_order]
    sorted_node_ids = node_ids[nest_order]
    recorder = nest.Create("spike_recorder", params={"record_to": "memory"})
    # Sort NEST node IDs and retain their corresponding SONATA IDs for recorder lookup.
    nest.Connect(sorted_nest_ids, recorder)
    simulation_started = time.perf_counter()
    nest.Simulate(float(duration_ms))
    simulation_sec = time.perf_counter() - simulation_started
    events = nest.GetStatus(recorder)[0]["events"]
    senders = np.asarray(events["senders"], dtype=np.int64)
    times = np.asarray(events["times"], dtype=np.float64)
    sender_position = np.searchsorted(sorted_nest_ids, senders)
    valid = sender_position < sorted_nest_ids.size
    valid_positions = sender_position[valid]
    valid[valid] &= sorted_nest_ids[valid_positions] == senders[valid]
    mapped = sorted_node_ids[sender_position[valid]]
    times = times[valid]
    np.savez_compressed(
        output_dir / "spikes.npz",
        node_ids=mapped.astype(np.int32),
        timestamps_ms=times,
    )
    payload = {
        "framework": "bmtk_nest",
        "regime": regime,
        "duration_ms": float(duration_ms),
        "dt_ms": float(dt_ms),
        "network_neurons": int(node_ids.size),
        "network_spikes": int(times.size),
        "build_sec": float(build_sec),
        "input_sec": float(input_sec),
        "simulation_sec": float(simulation_sec),
        "config": str(config_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def run_pallas(
    regime: str,
    duration_ms: float,
    dt_ms: float,
    cache_file: Path,
    sample_size: int,
    sample_seed: int,
    max_events: int,
    input_capacity: int,
) -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from enactome.core import ScheduleStep, SimulationSpec, SynapseParams
    from enactome.dynamics import compute_glif_constants, simulate_activity_features
    from enactome.inputs import build_bundle, build_spike_cache, build_window_batch, build_window_events, resolve_virtual_maps
    from enactome.weights import build_fused_csr_spec, merge_csr_specs

    output_dir = TMP_ROOT / "runs" / regime / "pallas"
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    bundle = build_bundle(Path(cache_file), BASE_CONFIG)
    processed = bundle.processed_data
    constants = compute_glif_constants(processed, dt_ms=float(dt_ms))
    recurrent = build_fused_csr_spec(
        processed.connectivity.csr_triplets,
        {},
        prefix=("network", "recurrent_conn"),
        num_sources=processed.population.num_neurons,
        num_targets=processed.population.num_neurons,
        num_receptors=processed.connectivity.num_receptors,
        max_delay=processed.connectivity.recurrent_max_delay,
    )
    virtual = build_fused_csr_spec(
        processed.connectivity.virtual_csr_triplets,
        {},
        prefix=("network", "virtual_conn"),
        num_sources=len(processed.connectivity.virtual_id_list),
        num_targets=processed.population.num_neurons,
        num_receptors=processed.connectivity.num_receptors,
        max_delay=processed.connectivity.virtual_max_delay,
    )
    csr = merge_csr_specs(recurrent, virtual)
    sample_indices, group_labels, allocations = stratified_sample(bundle, sample_size, sample_seed)
    total_steps = int(round(float(duration_ms) / float(dt_ms)))
    spec = SimulationSpec(
        csr_shape=csr.shape,
        csr_indptr=csr.indptr,
        csr_cols=csr.cols,
        num_virtual_sources=len(processed.connectivity.virtual_id_list),
        sample_neuron_indices=jnp.asarray(sample_indices, dtype=jnp.int32),
        frame_step_index=jnp.arange(total_steps, dtype=jnp.int32),
        frame_counts=jnp.ones((total_steps,), dtype=FLOAT_DTYPE),
        total_steps=total_steps,
        warmup_steps=0,
        frames_per_window=total_steps,
        temporal_context_bins=1,
        rate_filter_alpha=float(np.exp(-float(dt_ms) / 20.0)),
        dt_sec=float(dt_ms) / 1000.0,
        rate_scale=100.0,
        max_events=int(max_events),
        edge_block_size=128,
        propagate_event_gradients=False,
        surrogate_gradient_scale=0.3,
        detach_at_warmup=False,
        bptt_truncate_steps=0,
    )

    virtual_maps = resolve_virtual_maps(BASE_CONFIG)
    caches = {}
    regime_dir = TMP_ROOT / "inputs" / regime
    for population in ("lgn", "bkg"):
        virtual_ids = [
            int(vid)
            for vid in bundle.all_virtual_ids
            if int(vid) in virtual_maps.get(population, {})
        ]
        path = regime_dir / f"{population}.h5"
        if path.exists() and virtual_ids:
            caches[population] = build_spike_cache(
                path,
                virtual_ids,
                population=population,
                virtual_id_to_node_id=virtual_maps[population],
            )
        else:
            caches[population] = {
                int(vid): np.empty((0,), dtype=np.float64) for vid in virtual_ids
            }
    step = ScheduleStep(tag=regime, start_sec=0.0, duration_sec=float(duration_ms) / 1000.0)
    chunk = build_window_events(
        caches["lgn"],
        bundle.sparse_virtual_ids,
        bundle.all_virtual_id_to_col,
        step,
        total_steps=total_steps,
        dt_ms=float(dt_ms),
        background_spike_cache=caches["bkg"],
        background_virtual_ids=bundle.background_virtual_ids,
    )
    rows, indices, event_weights, _ = chunk
    consumed = np.asarray(rows) < total_steps
    chunk = (
        np.asarray(rows)[consumed],
        np.asarray(indices)[consumed],
        np.asarray(event_weights)[consumed],
        int(np.count_nonzero(np.asarray(event_weights)[consumed] != 0.0)),
    )
    window_batch, counts, input_stats = build_window_batch(
        [chunk],
        total_steps=total_steps,
        max_events_per_step=int(input_capacity),
    )
    params = SynapseParams(weights=csr.data)
    forward = jax.jit(lambda p, batch: simulate_activity_features(p, constants, spec, batch))
    setup_sec = time.perf_counter() - started
    compile_started = time.perf_counter()
    result = forward(params, window_batch)
    jax.block_until_ready(result)
    compile_first_sec = time.perf_counter() - compile_started
    steady_started = time.perf_counter()
    result = forward(params, window_batch)
    jax.block_until_ready(result)
    steady_sec = time.perf_counter() - steady_started
    if float(result.event_overflow) or input_stats["sparse_input_row_overflow_count"]:
        raise RuntimeError(f"Event capacity exceeded: max={float(result.event_max)}, capacity={spec.max_events}, input_overflow_rows={input_stats['sparse_input_row_overflow_count']}; increase --max-events or --input-capacity and rerun")
    traces = np.asarray(jax.device_get(result.features[0]), dtype=FLOAT_DTYPE) * float(spec.rate_scale)
    previous = np.concatenate((np.zeros((1, traces.shape[1]), dtype=FLOAT_DTYPE), traces[:-1]), axis=0)
    recovered = (traces - float(spec.rate_filter_alpha) * previous) * float(spec.dt_sec) / (
        1.0 - float(spec.rate_filter_alpha)
    )
    spikes = recovered > 0.5
    spike_steps, sample_columns = np.nonzero(spikes)
    sampled_node_ids = np.asarray(bundle.selected_node_ids, dtype=np.int64)[sample_indices]
    np.savez_compressed(
        output_dir / "sample_spikes.npz",
        sampled_internal_indices=sample_indices,
        sampled_node_ids=sampled_node_ids,
        sampled_group_labels=group_labels[sample_indices],
        spike_sample_columns=sample_columns.astype(np.int32),
        spike_steps=spike_steps.astype(np.int32),
        dt_ms=np.asarray(float(dt_ms)),
    )
    payload = {
        "framework": "enactome_pallas",
        "state_dtype": DTYPE_NAME,
        "population_timecourse_scope": "prespecified 16384-neuron sample; full-network totals are separate",
        "regime": regime,
        "duration_ms": float(duration_ms),
        "dt_ms": float(dt_ms),
        "network_neurons": int(processed.population.num_neurons),
        "network_spikes": float(result.network_spike_sum),
        "sample_neurons": int(sample_indices.size),
        "sample_spikes": int(spikes.sum()),
        "sample_seed": int(sample_seed),
        "sample_allocations": allocations,
        "input_event_count": int(counts[0]),
        "input_stats": input_stats,
        "event_max": float(result.event_max),
        "event_mean": float(result.event_mean),
        "event_overflow": float(result.event_overflow),
        "event_capacity": float(result.event_capacity),
        "event_recommended": float(result.event_recommended),
        "setup_sec": float(setup_sec),
        "compile_first_sec": float(compile_first_sec),
        "steady_sec": float(steady_sec),
        "cache_file": str(cache_file),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def coincidence_counts(reference_steps, estimate_steps, tolerance_steps: int = 1):
    import numpy as np

    reference_steps = np.asarray(reference_steps, dtype=np.int64)
    estimate_steps = np.asarray(estimate_steps, dtype=np.int64)
    if reference_steps.size == 0 and estimate_steps.size == 0:
        return 0, 0, 0, 1.0
    used = np.zeros(estimate_steps.size, dtype=bool)
    matches = 0
    for value in reference_steps:
        candidates = np.where((~used) & (np.abs(estimate_steps - value) <= int(tolerance_steps)))[0]
        if candidates.size:
            best = candidates[np.argmin(np.abs(estimate_steps[candidates] - value))]
            used[best] = True
            matches += 1
    union = reference_steps.size + estimate_steps.size - matches
    return matches, int(reference_steps.size), int(estimate_steps.size), float(matches / union) if union else 1.0


def aggregate(duration_ms: float, dt_ms: float) -> None:
    import numpy as np
    from enactome.inputs import build_bundle

    SOURCE.mkdir(parents=True, exist_ok=True)
    bundle = build_bundle(DEFAULT_CACHE, BASE_CONFIG)
    all_node_ids = np.asarray(bundle.selected_node_ids, dtype=np.int64)
    node_to_internal = {int(node_id): idx for idx, node_id in enumerate(all_node_ids)}
    layers = np.asarray(bundle.layer_labels, dtype=str)
    exc = np.asarray(bundle.is_excitatory, dtype=bool)
    group_labels = np.asarray([f"{layer}_{'E' if value else 'I'}" for layer, value in zip(layers, exc)])
    condition_rows = []
    group_rows = []
    temporal_rows = []
    for regime in REGIMES:
        run_dir = TMP_ROOT / "runs" / regime
        nest_summary = json.loads((run_dir / "nest/summary.json").read_text())
        pallas_summary = json.loads((run_dir / "pallas/summary.json").read_text())
        _protocol.validate_run(pallas_summary, DTYPE_NAME)
        nest_spikes = np.load(run_dir / "nest/spikes.npz")
        sample = np.load(run_dir / "pallas/sample_spikes.npz")
        sample_node_ids = np.asarray(sample["sampled_node_ids"], dtype=np.int64)
        sample_internal = np.asarray([node_to_internal[int(value)] for value in sample_node_ids], dtype=np.int32)
        sample_lookup = {int(value): idx for idx, value in enumerate(sample_node_ids)}
        nest_node = np.asarray(nest_spikes["node_ids"], dtype=np.int64)
        nest_time = np.asarray(nest_spikes["timestamps_ms"], dtype=np.float64)
        keep = np.isin(nest_node, sample_node_ids)
        nest_sample_node = nest_node[keep]
        nest_sample_step = np.rint(nest_time[keep] / float(dt_ms)).astype(np.int64) - 1
        pallas_columns = np.asarray(sample["spike_sample_columns"], dtype=np.int32)
        pallas_step = np.asarray(sample["spike_steps"], dtype=np.int64)
        nest_counts = np.zeros(sample_node_ids.size, dtype=np.int32)
        pallas_counts = np.bincount(pallas_columns, minlength=sample_node_ids.size).astype(np.int32)
        for node_id in nest_sample_node:
            nest_counts[sample_lookup[int(node_id)]] += 1
        count_corr = (
            float(np.corrcoef(nest_counts, pallas_counts)[0, 1])
            if np.std(nest_counts) > 0 and np.std(pallas_counts) > 0
            else float(np.array_equal(nest_counts, pallas_counts))
        )
        bin_width_ms = 10.0
        bins = np.arange(0.0, float(duration_ms) + bin_width_ms, bin_width_ms)
        nest_hist = np.histogram((nest_sample_step + 1) * float(dt_ms), bins=bins)[0]
        pallas_hist = np.histogram((pallas_step + 1) * float(dt_ms), bins=bins)[0]
        hist_corr = (
            float(np.corrcoef(nest_hist, pallas_hist)[0, 1])
            if np.std(nest_hist) > 0 and np.std(pallas_hist) > 0
            else float(np.array_equal(nest_hist, pallas_hist))
        )
        early_metrics = {}
        for window_ms in (20.0, 50.0, float(duration_ms)):
            total_match = total_ref = total_est = 0
            for column, node_id in enumerate(sample_node_ids):
                ref = nest_sample_step[
                    (nest_sample_node == node_id)
                    & (((nest_sample_step + 1) * float(dt_ms)) <= window_ms)
                ]
                est = pallas_step[
                    (pallas_columns == column)
                    & (((pallas_step + 1) * float(dt_ms)) <= window_ms)
                ]
                match, n_ref, n_est, _ = coincidence_counts(ref, est, tolerance_steps=1)
                total_match += match
                total_ref += n_ref
                total_est += n_est
            union = total_ref + total_est - total_match
            early_metrics[f"jaccard_{int(window_ms)}ms"] = float(total_match / union) if union else 1.0
            early_metrics[f"matched_spikes_{int(window_ms)}ms"] = int(total_match)
        nest_total = int(nest_summary["network_spikes"])
        pallas_total = int(round(float(pallas_summary["network_spikes"])))
        condition_rows.append(
            {
                "regime": regime,
                "nest_network_spikes": nest_total,
                "enactome_network_spikes": pallas_total,
                "network_spike_count_relative_error": float(
                    abs(pallas_total - nest_total) / max(nest_total, 1)
                ),
                "nest_mean_rate_hz": float(nest_total / (all_node_ids.size * duration_ms / 1000.0)),
                "enactome_mean_rate_hz": float(pallas_total / (all_node_ids.size * duration_ms / 1000.0)),
                "sample_neuron_count_correlation": count_corr,
                "population_10ms_histogram_correlation": hist_corr,
                "event_overflow": int(round(float(pallas_summary["event_overflow"]))),
                "event_max": float(pallas_summary["event_max"]),
                "event_capacity": float(pallas_summary["event_capacity"]),
                **early_metrics,
            }
        )
        for group in sorted(np.unique(group_labels)):
            internal = np.flatnonzero(group_labels == group)
            node_ids_group = all_node_ids[internal]
            n_neurons = int(internal.size)
            nest_group = int(np.count_nonzero(np.isin(nest_node, node_ids_group)))
            sample_group_columns = np.flatnonzero(group_labels[sample_internal] == group)
            # Compare group rates over the same sampled neurons in both simulators.
            nest_sample_group = int(
                np.count_nonzero(np.isin(nest_sample_node, sample_node_ids[sample_group_columns]))
            )
            pallas_sample_group = int(np.count_nonzero(np.isin(pallas_columns, sample_group_columns)))
            denom = max(1, sample_group_columns.size) * duration_ms / 1000.0
            group_rows.append(
                {
                    "regime": regime,
                    "group": group,
                    "network_neurons": n_neurons,
                    "sample_neurons": int(sample_group_columns.size),
                    "nest_full_spikes": nest_group,
                    "nest_sample_rate_hz": float(nest_sample_group / denom),
                    "enactome_sample_rate_hz": float(pallas_sample_group / denom),
                }
            )
        for index, (left, right) in enumerate(zip(bins[:-1], bins[1:])):
            temporal_rows.append(
                {
                    "regime": regime,
                    "bin_start_ms": float(left),
                    "bin_end_ms": float(right),
                    "nest_spikes": int(nest_hist[index]),
                    "enactome_sample_spikes": int(pallas_hist[index]),
                }
            )

    def write_csv(path: Path, rows: list[dict]):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(SOURCE / "complete_v1_multistate_fidelity_summary.csv", condition_rows)
    write_csv(SOURCE / "complete_v1_multistate_group_rates.csv", group_rows)
    write_csv(SOURCE / "complete_v1_multistate_temporal_counts.csv", temporal_rows)
    input_manifest = json.loads((TMP_ROOT / "input_manifest.json").read_text())
    (SOURCE / "complete_v1_multistate_fidelity.json").write_text(
        json.dumps(
            {
                "schema": "complete_v1_multistate_fidelity_v1",
                "duration_ms": float(duration_ms),
                "dt_ms": float(dt_ms),
                "numeric_protocol": {
                    "enactome_state_dtype": DTYPE_NAME,
                    "nest_state_dtype": "native double precision",
                    "interpretation": (
                        f"ENACTOME uses the shared {DTYPE_NAME} GLIF3 "
                        "runtime against NEST at its native double precision."
                    ),
                },
                "network_neurons": int(all_node_ids.size),
                "input_manifest": input_manifest,
                "conditions": condition_rows,
                "evidentiary_boundary": (
                    "Long recurrent trajectories are evaluated with population and sampled-neuron "
                    "invariants in addition to early event identity; exact late spike identity is not "
                    "treated as the sole fidelity criterion for a thresholded recurrent network."
                ),
            },
            indent=2,
        )
        + "\n"
    )

    print(json.dumps({"conditions": condition_rows}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "nest", "pallas", "aggregate"))
    parser.add_argument("--regime", choices=tuple(REGIMES), default="sparse_lgn_only")
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--duration-ms", type=float, default=200.0)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--sample-size", type=int, default=16384)
    parser.add_argument("--sample-seed", type=int, default=20260802)
    parser.add_argument("--max-events", type=int, default=None, help="Paper capacity: 4096 for elevated input, 2048 otherwise")
    parser.add_argument("--input-capacity", type=int, default=64)
    args = parser.parse_args()
    del args.gpu
    if args.command == "prepare":
        prepare_inputs(args.duration_ms)
    elif args.command == "nest":
        run_nest(args.regime, args.duration_ms, args.dt_ms)
    elif args.command == "pallas":
        run_pallas(
            args.regime,
            args.duration_ms,
            args.dt_ms,
            args.cache_file,
            args.sample_size,
            args.sample_seed,
            args.max_events if args.max_events is not None else (4096 if args.regime == "elevated_lgn_bkg" else 2048),
            args.input_capacity,
        )
    else:
        aggregate(args.duration_ms, args.dt_ms)


if __name__ == "__main__":
    main()
