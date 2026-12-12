#!/usr/bin/env python3
"""Benchmark the pure JAX/Pallas Allen V1 path with a shared SONATA spike input."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict


from .benchmark_resources import distribution, file_identity, measure_stage, package_versions, system_metadata, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="V1 SONATA config using the shared LGN HDF5.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--duration-ms", type=float, default=200.0)
    parser.add_argument("--start-ms", type=float, default=0.0)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--network-sample-size", type=int, default=0, help="0 means the complete Allen V1 network.")
    parser.add_argument("--network-sample-seed", type=int, default=42)
    parser.add_argument("--selection-strategy", choices=["random"], default="random")
    parser.add_argument("--cache-file", type=Path, default=None, help="Reuse an already built processed cache.")
    parser.add_argument("--rebuild-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sample-neurons", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--input-events-per-step", type=int, default=8192)
    parser.add_argument("--active-events", type=int, default=0, help="0 selects a size-aware padded capacity.")
    parser.add_argument("--edge-block-size", type=int, default=128)
    parser.add_argument("--warmup-repeats", type=int, default=2)
    parser.add_argument("--profile-repeats", type=int, default=7)
    parser.add_argument("--mode", choices=["forward", "backward", "both"], default="both")
    parser.add_argument("--surrogate-gradient-scale", type=float, default=0.3)
    parser.add_argument("--event-gradient-scale", type=float, default=1.0)
    parser.add_argument("--result-json", type=Path, default=None)
    return parser.parse_args()


def _block_ready(jax: Any, value: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf,
        value,
    )


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

    import jax
    import jax.numpy as jnp
    import numpy as np

    from enactome.core import ScheduleStep, SimulationSpec, SynapseParams
    from enactome.dynamics import compute_glif_constants, simulate_activity_features
    from enactome.inputs import (
        build_bundle,
        build_spike_cache,
        build_window_batch,
        build_window_events,
        resolve_spike_inputs,
        resolve_virtual_maps,
    )
    from enactome.sonata import build_processed_cache
    from enactome.weights import build_fused_csr_spec, merge_csr_specs

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.config.expanduser().resolve()
    cache_dir = output_dir / "processed_cache"
    if bool(args.rebuild_cache) and cache_dir.exists():
        shutil.rmtree(cache_dir)

    stages = []
    sample_size = None if int(args.network_sample_size) <= 0 else int(args.network_sample_size)

    def build_host_cache() -> Path:
        if args.cache_file is not None:
            return args.cache_file.expanduser().resolve()
        return build_processed_cache(
            model_config_path=config_path,
            cache_dir=cache_dir,
            network_sample_size=sample_size,
            network_sample_seed=int(args.network_sample_seed),
            dt_ms=float(args.dt_ms),
            rebuild=bool(args.rebuild_cache),
        )

    cache_stage_name = "network_host_cache_reused" if args.cache_file is not None else "network_build_host_sonata_to_csr"
    cache_file, stage = measure_stage(cache_stage_name, build_host_cache, interval_sec=0.1)
    stages.append(stage)

    holder: Dict[str, Any] = {}

    def load_processed_bundle() -> None:
        holder["bundle"] = build_bundle(cache_file, config_path)

    _, stage = measure_stage("network_load_processed_cache_to_host", load_processed_bundle, interval_sec=0.05)
    stages.append(stage)

    def build_device_model() -> None:
        bundle = holder["bundle"]
        processed = bundle.processed_data
        constants = compute_glif_constants(processed, dt_ms=float(args.dt_ms))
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
        n_neurons = int(processed.population.num_neurons)
        active_capacity = int(args.active_events)
        if active_capacity <= 0:
            # Use the batch-1 event capacity and validate overflow and required capacity.
            active_capacity = max(576, int(np.ceil((384.0 * int(args.batch_size)) / 64.0) * 64))
        n_sample = min(int(args.sample_neurons), n_neurons)
        sample_indices = np.linspace(0, n_neurons - 1, n_sample, dtype=np.int32)
        total_steps = int(round(float(args.duration_ms) / float(args.dt_ms)))
        frame_step_index = jnp.zeros((total_steps,), dtype=jnp.int32)
        spec = SimulationSpec(
            csr_shape=csr.shape,
            csr_indptr=csr.indptr,
            csr_cols=csr.cols,
            num_virtual_sources=len(processed.connectivity.virtual_id_list),
            sample_neuron_indices=jnp.asarray(sample_indices, dtype=jnp.int32),
            frame_step_index=frame_step_index,
            frame_counts=jnp.asarray([float(total_steps)], dtype=jnp.float32),
            total_steps=total_steps,
            warmup_steps=0,
            frames_per_window=1,
            temporal_context_bins=1,
            rate_filter_alpha=float(np.exp(-float(args.dt_ms) / 100.0)),
            dt_sec=float(args.dt_ms) / 1000.0,
            rate_scale=100.0,
            max_events=active_capacity,
            edge_block_size=int(args.edge_block_size),
            propagate_event_gradients=True,
            event_gradient_scale=float(args.event_gradient_scale),
            event_gradient_clip=0.0,
            surrogate_gradient_scale=float(args.surrogate_gradient_scale),
            detach_at_warmup=False,
            bptt_truncate_steps=0,
            feature_source="rate",
        )
        _block_ready(jax, (constants, csr.indptr, csr.cols, csr.data, spec.sample_neuron_indices))
        holder.update(
            bundle=bundle,
            processed=processed,
            constants=constants,
            csr=csr,
            spec=spec,
            active_capacity=active_capacity,
        )

    _, stage = measure_stage("network_build_device_constants_and_fused_csr", build_device_model, interval_sec=0.05)
    stages.append(stage)

    def build_shared_input() -> None:
        bundle = holder["bundle"]
        spike_inputs = resolve_spike_inputs(config_path)
        virtual_maps = resolve_virtual_maps(config_path)
        caches: Dict[str, Dict[int, np.ndarray]] = {}
        for population in ("lgn", "bkg"):
            virtual_ids = [
                int(vid)
                for vid in bundle.all_virtual_ids
                if int(vid) in virtual_maps.get(population, {})
            ]
            if population in spike_inputs and virtual_ids:
                caches[population] = build_spike_cache(
                    spike_inputs[population],
                    virtual_ids,
                    population=population,
                    virtual_id_to_node_id=virtual_maps[population],
                )
            else:
                caches[population] = {
                    int(vid): np.empty((0,), dtype=np.float64) for vid in virtual_ids
                }
        step = ScheduleStep(
            tag="shared_trial",
            start_sec=float(args.start_ms) / 1000.0,
            duration_sec=float(args.duration_ms) / 1000.0,
        )
        chunk = build_window_events(
            caches["lgn"],
            bundle.sparse_virtual_ids,
            bundle.all_virtual_id_to_col,
            step,
            total_steps=holder["spec"].total_steps,
            dt_ms=float(args.dt_ms),
            background_spike_cache=caches["bkg"],
            background_virtual_ids=bundle.background_virtual_ids,
        )
        # Drop the padding row to match the half-open [start, end) simulation interval.
        chunk_rows, chunk_indices, chunk_weights, _ = chunk
        consumed = np.asarray(chunk_rows) < int(holder["spec"].total_steps)
        chunk = (
            np.asarray(chunk_rows)[consumed],
            np.asarray(chunk_indices)[consumed],
            np.asarray(chunk_weights)[consumed],
            int(np.count_nonzero(np.asarray(chunk_weights)[consumed] != 0.0)),
        )
        window_batch, event_counts, input_stats = build_window_batch(
            [chunk for _ in range(int(args.batch_size))],
            total_steps=holder["spec"].total_steps,
            max_events_per_step=int(args.input_events_per_step),
        )
        _block_ready(jax, window_batch)
        holder.update(
            spike_inputs=spike_inputs,
            window_batch=window_batch,
            input_stats=input_stats,
            input_event_count_per_trial=int(event_counts[0]),
            input_event_count_total=int(sum(event_counts)),
        )

    _, stage = measure_stage("lgn_hdf5_to_sparse_event_table", build_shared_input, interval_sec=0.05)
    stages.append(stage)

    params = SynapseParams(weights=holder["csr"].data)
    constants = holder["constants"]
    spec = holder["spec"]
    window_batch = holder["window_batch"]

    def forward_body(current_params: Any) -> Any:
        return simulate_activity_features(current_params, constants, spec, window_batch)

    forward_fn = jax.jit(forward_body)
    forward_timings = []
    backward_timings = []
    diagnostics: Dict[str, Any] = {}

    if args.mode in {"forward", "both"}:
        first_result, stage = measure_stage(
            "simulation_forward_compile_and_first",
            lambda: _block_ready(jax, forward_fn(params)),
            interval_sec=0.02,
        )
        stages.append(stage)
        diagnostics.update(
            network_spike_sum=float(first_result.network_spike_sum),
            sampled_spike_sum=float(first_result.sampled_spike_sum),
            active_event_max=float(first_result.event_max),
            active_event_mean=float(first_result.event_mean),
            active_event_overflow_count=float(first_result.event_overflow),
            active_event_recommended_capacity=float(first_result.event_recommended),
        )
        for _ in range(int(args.warmup_repeats)):
            _block_ready(jax, forward_fn(params))

        def repeated_forward() -> None:
            for _ in range(int(args.profile_repeats)):
                started = time.perf_counter()
                _block_ready(jax, forward_fn(params))
                forward_timings.append(time.perf_counter() - started)

        _, stage = measure_stage("simulation_forward_steady_repeats", repeated_forward, interval_sec=0.02)
        stages.append(stage)

    if args.mode in {"backward", "both"}:
        def loss_fn(current_params: Any) -> Any:
            result = simulate_activity_features(current_params, constants, spec, window_batch)
            counts = result.sampled_spike_bin_counts
            loss = jnp.mean(jnp.square(counts))
            aux = (
                result.event_overflow,
                result.event_max,
                result.event_recommended,
                result.network_spike_sum,
            )
            return loss, aux

        grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
        first_grad, stage = measure_stage(
            "backward_compile_and_first",
            lambda: _block_ready(jax, grad_fn(params)),
            interval_sec=0.02,
        )
        stages.append(stage)
        (first_loss, backward_aux), first_grads = first_grad
        event_overflow, event_max, event_recommended, network_spike_sum = backward_aux
        finite_count = jnp.sum(jnp.isfinite(first_grads.weights))
        diagnostics.update(
            backward_loss=float(first_loss),
            gradient_l2=float(jnp.linalg.norm(first_grads.weights)),
            gradient_finite_fraction=float(finite_count / first_grads.weights.size),
            active_event_overflow_count=float(event_overflow),
            active_event_max=float(event_max),
            active_event_recommended_capacity=float(event_recommended),
            network_spike_sum=float(network_spike_sum),
        )
        for _ in range(int(args.warmup_repeats)):
            _block_ready(jax, grad_fn(params))

        def repeated_backward() -> None:
            for _ in range(int(args.profile_repeats)):
                started = time.perf_counter()
                _block_ready(jax, grad_fn(params))
                backward_timings.append(time.perf_counter() - started)

        _, stage = measure_stage("backward_steady_repeats", repeated_backward, interval_sec=0.02)
        stages.append(stage)

    spike_inputs_identity = {
        population: file_identity(path) for population, path in holder["spike_inputs"].items()
    }
    payload = {
        "schema": "allenv1_fair_benchmark_v1",
        "framework": "enactome_pure_jax_pallas",
        "system": system_metadata(),
        "versions": package_versions(["jax", "jaxlib", "numpy", "h5py"]),
        "jax_devices": [str(device) for device in jax.devices()],
        "config": str(config_path),
        "shared_spike_inputs": spike_inputs_identity,
        "cache_file": str(cache_file),
        "mode": args.mode,
        "duration_ms": float(args.duration_ms),
        "dt_ms": float(args.dt_ms),
        "network_sample_size_requested": sample_size,
        "network_neurons": int(holder["processed"].population.num_neurons),
        "trainable_synapse_values": int(holder["csr"].data.size),
        "sample_neurons": int(spec.sample_neuron_indices.size),
        "batch_size": int(args.batch_size),
        "execution_strategy": "true_jax_batch",
        "input_event_count": int(holder["input_event_count_total"]),
        "input_event_count_per_trial": int(holder["input_event_count_per_trial"]),
        "input_stats": holder["input_stats"],
        "active_event_capacity": int(holder["active_capacity"]),
        "surrogate": {
            "name": "enactome_gaussian_custom_jvp",
            "surrogate_gradient_scale": float(args.surrogate_gradient_scale),
            "event_gradient_scale": float(args.event_gradient_scale),
        },
        "stages": stages,
        "forward_steady": distribution(forward_timings),
        "backward_steady": distribution(backward_timings),
        "diagnostics": diagnostics,
    }
    result_json = args.result_json or (output_dir / "pallas_result.json")
    write_json(result_json, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
