"""Image/video -> grayscale 120 x 240 -> stateful LGN -> continuous Allen V1."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from enactome.paths import PACKAGE_ROOT, OUTPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Image or video file")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "examples/allen_v1_media.h5")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--duration-sec", type=float, default=None, help="Image presentation (default 1 s) or video clip limit")
    parser.add_argument("--fps", type=float, default=60.)
    parser.add_argument("--source-fps", type=float, default=None)
    parser.add_argument("--baseline-ms", type=float, default=500.)
    parser.add_argument("--tail-ms", type=float, default=250.)
    parser.add_argument("--resize", choices=("fit_pad", "center_crop", "stretch"), default="fit_pad")
    parser.add_argument("--dt-ms", type=float, default=1.)
    parser.add_argument("--window-ms", type=float, default=10000.)
    parser.add_argument("--sample-neurons", type=int, default=64)
    parser.add_argument("--background-rate-hz", type=float, default=1000.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-capacity", type=int, default=1024)
    parser.add_argument("--event-capacity", type=int, default=262144)
    args = parser.parse_args()
    if min(args.dt_ms, args.fps, args.window_ms, args.sample_neurons, args.input_capacity, args.event_capacity) <= 0 or args.background_rate_hz < 0:
        parser.error("Time steps, sizes and capacities must be positive; background rate must be nonnegative")
    if args.dt_ms != 1.:
        parser.error('Streaming media uses the 1-ms LGN and V1 time grid')
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import jax.numpy as jnp
    import numpy as np
    from enactome.core import WindowBatch
    from enactome.run import build_sonata_simulation
    from enactome.inputs import resolve_virtual_maps, build_window_batch
    from enactome.simulation import start_stream, simulate_window, SimulationWriter
    from .media import open_movie
    from .lgn import build_lgn_filter_bank
    from .tracking.lgn import connected_lgn_node_indices
    from .lgn_gpu import LgnRuntime

    frames, metadata = open_movie(args.input, frame_rate=args.fps, duration_sec=args.duration_sec,
        baseline_ms=args.baseline_ms, tail_ms=args.tail_ms, resize=args.resize, source_fps=args.source_fps)
    config = PACKAGE_ROOT / "configs/allen.json"
    bundle, params, constants, spec, _ = build_sonata_simulation(config, OUTPUTS / "model_cache",
        dt_ms=args.dt_ms, sample_neurons=args.sample_neurons, event_capacity=args.event_capacity)
    bank = build_lgn_filter_bank(PACKAGE_ROOT / "configs/lgn.json", frame_shape=(120, 240),
        num_frames=metadata["frames"] + 1, frame_rate=args.fps,
        node_indices=connected_lgn_node_indices(bundle, config), cache_dir=OUTPUTS / "lgn_cache")
    bank = LgnRuntime(bank)
    maps = resolve_virtual_maps(config)
    node_to_column = {node: bundle.all_virtual_id_to_col[internal]
        for internal, node in maps["lgn"].items() if internal in bundle.all_virtual_id_to_col}
    columns = np.asarray([node_to_column[int(node)] for node in bank.node_ids], dtype=np.int32)
    bkg_columns = [bundle.all_virtual_id_to_col[internal] for internal in maps.get("bkg", {})
                   if internal in bundle.all_virtual_id_to_col]
    window_steps = max(1, round(args.window_ms / args.dt_ms))

    def input_windows(writer):
        stream = bank.stream(random_seed=args.seed,duration_ms=int(np.ceil(metadata["frames"]*1000/args.fps-1e-10)))
        background = np.random.default_rng(args.seed + 13)
        pending = []
        filled = 0
        for frame_index, frame in enumerate(frames):
            writer.append_array("stimulus/frames", frame[None])
            start_ms=stream.elapsed
            _,spike_matrix=stream.push_frames(np.asarray(frame)[None],visual_fps=args.fps)
            steps_per_frame=spike_matrix.shape[1]
            ms_rows,cells=np.nonzero(np.asarray(spike_matrix).T)
            rows=np.floor((ms_rows+.001)/args.dt_ms).astype(np.int32)
            indices, weights = columns[cells], np.ones(rows.size, dtype=np.float32)
            writer.append_array("inputs/lgn/node_ids", bank.node_ids[cells])
            writer.append_array("inputs/lgn/timestamps", start_ms + ms_rows + 1.)
            for column in bkg_columns:
                counts = background.poisson(args.background_rate_hz * args.dt_ms / 1000., steps_per_frame)
                active = np.flatnonzero(counts)
                rows = np.concatenate((rows, active))
                indices = np.concatenate((indices, np.full(active.size, column, dtype=np.int32)))
                weights = np.concatenate((weights, counts[active].astype(np.float32)))
            table, _, stats = build_window_batch([(rows, indices, weights, int(weights.sum()))],
                total_steps=steps_per_frame - 1, max_events_per_step=args.input_capacity)
            if stats["sparse_input_row_overflow_count"]:
                raise RuntimeError("Input capacity exceeded; increase --input-capacity")
            cursor = 0
            while cursor < steps_per_frame:
                take = min(window_steps - filled, steps_per_frame - cursor)
                pending.append(WindowBatch(table.event_indices[:, cursor:cursor + take],
                    table.event_weights[:, cursor:cursor + take], table.row_counts[:, cursor:cursor + take]))
                cursor += take
                filled += take
                if filled == window_steps:
                    yield join(pending)
                    pending, filled = [], 0
        if pending:
            yield join(pending)

    def join(parts):
        return WindowBatch(*(jnp.concatenate([getattr(part, field) for part in parts], axis=1)
            for field in ("event_indices", "event_weights", "row_counts")))

    recording = args.output.expanduser().resolve()
    state = start_stream(constants, spec, input_capacity=args.input_capacity)
    with SimulationWriter(recording, dt_ms=args.dt_ms,
                          node_ids=bundle.selected_node_ids[np.asarray(spec.sample_neuron_indices)]) as writer:
        writer.file.attrs["stimulus_json"] = json.dumps(metadata)
        writer.file.attrs["seed"] = args.seed
        writer.file.attrs["background_rate_hz"] = args.background_rate_hz
        for inputs in input_windows(writer):
            start = writer.steps
            result, state = simulate_window(params, constants, spec, inputs, state)
            writer.append(result, start_step=start)
            del result
        if writer.steps != int(np.ceil(metadata["frames"] * 1000. / args.fps - 1e-10)):
            raise RuntimeError("The recording does not cover the complete stimulus")
    print(f"Complete Allen V1 recording: {recording}")


if __name__ == "__main__":
    main()
