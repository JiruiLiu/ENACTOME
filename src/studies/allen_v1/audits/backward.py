#!/usr/bin/env python3
"""Benchmark an ENACTOME complete-V1 50-ms forward/backward/SGD step."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


from enactome.paths import PACKAGE_ROOT as ROOT, OUTPUTS, EXPERIMENT_DATA

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "--gpu" in sys.argv:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", sys.argv[sys.argv.index("--gpu") + 1])

import jax
import jax.numpy as jnp

from enactome.core import ScheduleStep, SimulationSpec, SynapseParams
from enactome.dynamics import compute_glif_constants, simulate_activity_features
from enactome.inputs import (
    build_bundle,
    build_spike_cache,
    build_window_batch,
    build_window_events,
    resolve_virtual_maps,
)
from enactome.weights import build_fused_csr_spec, merge_csr_specs


CONFIG = ROOT / "configs/allen.json"
CACHE = OUTPUTS / "model_cache/full_v1.pkl"


def distribution(values: list[float]) -> dict[str, float | list[float]]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "values_sec": array.tolist(),
        "mean_sec": float(np.mean(array)),
        "std_sec": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "median_sec": float(np.median(array)),
        "min_sec": float(np.min(array)),
        "max_sec": float(np.max(array)),
    }


def block(value):
    return jax.tree_util.tree_map(
        lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf,
        value,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--duration-ms", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--max-events", type=int, default=2048)
    parser.add_argument("--input-capacity", type=int, default=128)
    args = parser.parse_args()

    setup_started = time.perf_counter()
    bundle = build_bundle(CACHE, CONFIG)
    processed = bundle.processed_data
    constants = compute_glif_constants(processed, dt_ms=1.0)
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
    total_steps = int(args.duration_ms)
    sample_indices = jnp.arange(processed.population.num_neurons, dtype=jnp.int32)
    spec = SimulationSpec(
        csr_shape=csr.shape,
        csr_indptr=csr.indptr,
        csr_cols=csr.cols,
        num_virtual_sources=len(processed.connectivity.virtual_id_list),
        sample_neuron_indices=sample_indices,
        frame_step_index=jnp.zeros((total_steps,), dtype=jnp.int32),
        frame_counts=jnp.asarray([float(total_steps)], dtype=jnp.float32),
        total_steps=total_steps,
        warmup_steps=0,
        frames_per_window=1,
        temporal_context_bins=1,
        rate_filter_alpha=float(np.exp(-1.0 / 50.0)),
        dt_sec=0.001,
        rate_scale=100.0,
        max_events=int(args.max_events),
        edge_block_size=128,
        propagate_event_gradients=True,
        event_gradient_scale=1.0,
        event_gradient_clip=0.0,
        surrogate_gradient_scale=0.3,
        detach_at_warmup=False,
        bptt_truncate_steps=0,
        numerical_quantum=0.0,
    )
    # Use the Allen trial and background spike inputs for the benchmark.
    spike_inputs = {
        "lgn": EXPERIMENT_DATA / "audits/lgn_spikes.h5",
        "bkg": EXPERIMENT_DATA / "tracking/background_spikes.h5",
    }
    virtual_maps = resolve_virtual_maps(CONFIG)
    caches = {}
    for population in ("lgn", "bkg"):
        virtual_ids = [
            int(value)
            for value in bundle.all_virtual_ids
            if int(value) in virtual_maps.get(population, {})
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
                int(value): np.empty((0,), dtype=np.float64) for value in virtual_ids
            }
    schedule = ScheduleStep(
        tag="chen_matched_50ms",
        start_sec=0.0,
        duration_sec=float(args.duration_ms) / 1000.0,
    )
    chunk = build_window_events(
        caches["lgn"],
        bundle.sparse_virtual_ids,
        bundle.all_virtual_id_to_col,
        schedule,
        total_steps=total_steps,
        dt_ms=1.0,
        background_spike_cache=caches["bkg"],
        background_virtual_ids=bundle.background_virtual_ids,
    )
    rows, indices, values, _ = chunk
    keep = np.asarray(rows) < total_steps
    chunk = (
        np.asarray(rows)[keep],
        np.asarray(indices)[keep],
        np.asarray(values)[keep],
        int(np.count_nonzero(np.asarray(values)[keep] != 0.0)),
    )
    window_batch, counts, input_stats = build_window_batch(
        [chunk],
        total_steps=total_steps,
        max_events_per_step=int(args.input_capacity),
    )
    params = SynapseParams(weights=csr.data)
    reference_signs = jnp.sign(params.weights)
    block((params, window_batch, constants.v_m, sample_indices))
    setup_sec = time.perf_counter() - setup_started

    def loss_fn(current_params):
        result = simulate_activity_features(
            current_params,
            constants,
            spec,
            window_batch,
        )
        loss = (
            jnp.mean(jnp.square(result.features))
            + jnp.asarray(1.0e-6, dtype=jnp.float32)
            * jnp.mean(jnp.square(result.membrane_features))
        )
        return loss, result

    def train_step(current_params):
        (loss, result), gradients = jax.value_and_grad(loss_fn, has_aux=True)(
            current_params
        )
        proposed = current_params.weights - jnp.asarray(
            float(args.learning_rate), dtype=jnp.float32
        ) * gradients.weights
        updated = jnp.where(
            reference_signs > 0.0,
            jnp.maximum(proposed, 0.0),
            jnp.where(reference_signs < 0.0, jnp.minimum(proposed, 0.0), proposed),
        )
        metrics = (
            loss,
            jnp.linalg.norm(gradients.weights),
            jnp.all(jnp.isfinite(gradients.weights)),
            result.network_spike_sum,
            result.event_overflow,
            result.event_max,
        )
        return SynapseParams(weights=updated), metrics

    compiled = jax.jit(train_step)
    compile_started = time.perf_counter()
    params, first = compiled(params)
    block((params, first))
    compile_first_sec = time.perf_counter() - compile_started
    first_values = [np.asarray(value).item() for value in jax.device_get(first)]
    for _ in range(int(args.warmup)):
        params, metrics = compiled(params)
        block((params, metrics))

    timings = []
    last_values = first_values
    for _ in range(int(args.repeat)):
        started = time.perf_counter()
        params, metrics = compiled(params)
        block((params, metrics))
        timings.append(time.perf_counter() - started)
        last_values = [np.asarray(value).item() for value in jax.device_get(metrics)]

    try:
        device_memory = {
            str(key): int(value)
            for key, value in (jax.devices()[0].memory_stats() or {}).items()
            if isinstance(value, (int, np.integer))
        }
    except Exception:
        device_memory = {}

    payload = {
        "schema": "enactome_complete_v1_backward_reproduction_v1",
        "framework": "enactome_jax_pallas",
        "jax_version": jax.__version__,
        "jax_devices": [str(device) for device in jax.devices()],
        "network_neurons": int(processed.population.num_neurons),
        "recurrent_synapses": int(recurrent.data.size),
        "virtual_synapses": int(virtual.data.size),
        "trainable_values": int(csr.data.size),
        "duration_ms": int(args.duration_ms),
        "dt_ms": 1.0,
        "batch_size": 1,
        "operation": "forward + backward + sign-constrained SGD update",
        "loss": "mean(filtered_rate^2) + 1e-6 * mean(normalized_membrane^2)",
        "surrogate": {
            "name": "ENACTOME declared surrogate",
            "surrogate_gradient_scale": 0.3,
            "event_gradient_scale": 1.0,
        },
        "setup_sec": float(setup_sec),
        "compile_first_sec": float(compile_first_sec),
        "steady": distribution(timings),
        "input_event_count": int(counts[0]),
        "input_stats": input_stats,
        "event_capacity": int(args.max_events),
        "first_loss": float(first_values[0]),
        "last_loss": float(last_values[0]),
        "last_gradient_l2": float(last_values[1]),
        "finite_gradients": bool(last_values[2]),
        "last_network_spikes": float(last_values[3]),
        "event_overflow": float(last_values[4]),
        "event_max": float(last_values[5]),
        "gpu_memory": device_memory,
        "cache_file": str(CACHE),
        "evidentiary_boundary": (
            "This is an implementation-level matched-size training-step comparison. "
            "Chen and ENACTOME use different GLIF discretizations, sparse execution "
            "strategies, surrogate derivatives and input realizations; the audit does not "
            "treat their losses or trajectories as numerically equivalent."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
