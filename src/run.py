"""Run a compatible SONATA model in continuous windows with the shared kernel."""
import argparse
import json
import math
import os
from pathlib import Path


def build_sonata_simulation(config, cache_dir=None, *, dt_ms=1., sample_neurons=64, event_capacity=65536):
    """Assemble one SONATA model for the shared continuous simulation API."""
    import numpy as np
    import jax.numpy as jnp
    from enactome.core import SimulationSpec, SynapseParams
    from enactome.sonata import build_processed_cache
    from enactome.inputs import build_bundle
    from enactome.weights import build_fused_csr_spec, merge_csr_specs
    from enactome.dynamics import compute_glif_constants
    from enactome.paths import OUTPUTS
    if cache_dir is None:
        cache_dir = OUTPUTS / "model_cache"
    cache = build_processed_cache(model_config_path=config, cache_dir=cache_dir,
        network_sample_size=None, network_sample_seed=0, dt_ms=dt_ms, rebuild=False)
    bundle = build_bundle(cache, config)
    processed = bundle.processed_data
    connectivity = processed.connectivity
    count = int(processed.population.num_neurons)
    recurrent = build_fused_csr_spec(connectivity.csr_triplets, {}, prefix=("network", "recurrent_conn"),
        num_sources=count, num_targets=count, num_receptors=connectivity.num_receptors,
        max_delay=connectivity.recurrent_max_delay)
    virtual = build_fused_csr_spec(connectivity.virtual_csr_triplets, {}, prefix=("network", "virtual_conn"),
        num_sources=len(bundle.all_virtual_ids), num_targets=count,
        num_receptors=connectivity.num_receptors, max_delay=connectivity.virtual_max_delay)
    csr = merge_csr_specs(recurrent, virtual)
    sampled = np.arange(min(sample_neurons, count), dtype=np.int32)
    spec = SimulationSpec(csr_shape=csr.shape, csr_indptr=csr.indptr, csr_cols=csr.cols,
        num_virtual_sources=len(bundle.all_virtual_ids), sample_neuron_indices=jnp.asarray(sampled),
        frame_step_index=jnp.zeros(1, dtype=jnp.int32), frame_counts=jnp.ones(1),
        total_steps=1, warmup_steps=0, frames_per_window=1, temporal_context_bins=1,
        rate_filter_alpha=0., dt_sec=dt_ms / 1000., rate_scale=1.,
        max_events=event_capacity, edge_block_size=128, bptt_truncate_steps=0)
    constants = compute_glif_constants(processed, dt_ms=dt_ms)
    params = SynapseParams(csr.data)
    return bundle, params, constants, spec, cache


def main():
    from enactome.paths import OUTPUTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-ms", type=float, default=100.)
    parser.add_argument("--window-ms", type=float, default=10000.)
    parser.add_argument("--dt-ms", type=float, default=1.)
    parser.add_argument("--sample-neurons", type=int, default=64)
    parser.add_argument("--input-capacity", type=int, default=1024)
    parser.add_argument("--event-capacity", type=int, default=65536)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--cache-dir", type=Path, default=OUTPUTS / "model_cache",
                        help="Reusable processed-model cache (existing matching entries are used automatically)")
    parser.add_argument("--spike-cache-dir", type=Path, default=OUTPUTS / "spike_index",
                        help="Reusable input spike index and timestamp cache")
    args = parser.parse_args()
    if min(args.duration_ms, args.window_ms, args.dt_ms, args.sample_neurons,
           args.input_capacity, args.event_capacity) <= 0:
        parser.error("Durations, sampling and capacities must be positive")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import numpy as np
    from enactome.core import ScheduleStep, WindowBatch
    from enactome.inputs import (resolve_spike_inputs, resolve_virtual_maps,
                                 build_spike_cache, build_window_events, build_window_batch)
    from enactome.simulation import start_stream, simulate_window, SimulationWriter
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = args.config.expanduser().resolve()
    # Prefer an existing cache in this run's output directory.
    cache_dir = args.cache_dir
    if cache_dir == OUTPUTS / "model_cache" and (output / "cache").is_dir():
        cache_dir = output / "cache"
    bundle, params, constants, spec, cache = build_sonata_simulation(config, cache_dir,
        dt_ms=args.dt_ms, sample_neurons=args.sample_neurons, event_capacity=args.event_capacity)
    sampled = np.asarray(spec.sample_neuron_indices)
    count = bundle.processed_data.population.num_neurons
    maps = resolve_virtual_maps(config)
    sources = {}
    for population, path in resolve_spike_inputs(config).items():
        if population not in maps:
            raise ValueError(f"Spike input population is not a virtual source: {population}")
        ids = [value for value in maps[population] if value in bundle.all_virtual_id_to_col]
        sources[population] = (ids, build_spike_cache(path, ids, population=population,
            virtual_id_to_node_id=maps[population], index_cache_dir=(
                output / "spike_index" if args.spike_cache_dir == OUTPUTS / "spike_index"
                and (output / "spike_index").is_dir() else args.spike_cache_dir)))
    state = start_stream(constants, spec, input_capacity=args.input_capacity)
    total = int(math.ceil(args.duration_ms / args.dt_ms))
    window = max(1, int(round(args.window_ms / args.dt_ms)))
    with SimulationWriter(output / "simulation.h5", dt_ms=args.dt_ms,
                          node_ids=bundle.selected_node_ids[sampled]) as writer:
        for start in range(0, total, window):
            steps = min(window, total - start)
            schedule = ScheduleStep(tag=str(start), start_sec=start * args.dt_ms / 1000.,
                                    duration_sec=steps * args.dt_ms / 1000.)
            chunks = [build_window_events(source, ids, bundle.all_virtual_id_to_col, schedule,
                        total_steps=steps, dt_ms=args.dt_ms) for ids, source in sources.values()]
            rows = np.concatenate([chunk[0] for chunk in chunks]) if chunks else np.empty(0, dtype=np.int32)
            columns = np.concatenate([chunk[1] for chunk in chunks]) if chunks else np.empty(0, dtype=np.int32)
            weights = np.concatenate([chunk[2] for chunk in chunks]) if chunks else np.empty(0, dtype=np.float32)
            batch, _, stats = build_window_batch([(rows, columns, weights, sum(chunk[3] for chunk in chunks))],
                            total_steps=steps, max_events_per_step=args.input_capacity)
            if stats["sparse_input_row_overflow_count"]:
                raise RuntimeError("Input capacity exceeded; increase --input-capacity")
            # Event tables include a guard row; it is not an additional neural step.
            batch = WindowBatch(batch.event_indices[:, :steps], batch.event_weights[:, :steps],
                                batch.row_counts[:, :steps])
            result, state = simulate_window(params, constants, spec, batch, state)
            writer.append(result, start_step=start)
            del result
    (output / "run.json").write_text(json.dumps({"config": str(config), "cache": str(cache),
        "neurons": count, "steps": total, "dt_ms": args.dt_ms,
        "actual_duration_ms": total * args.dt_ms}, indent=2) + "\n")


if __name__ == "__main__":
    main()
