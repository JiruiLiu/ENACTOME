#!/usr/bin/env python3
"""Compare complete V1 responses to tracking-derived LGN and background events.

ENACTOME and NEST receive identical HDF5 inputs."""

from __future__ import annotations

from . import protocol as _protocol
_protocol.configure("float32")
from enactome.precision import DTYPE_NAME

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np


os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome_mplconfig")

from enactome.paths import OUTPUTS
CODE_DIR = Path(__file__).resolve().parent

# Device selection must be applied before the first indirect JAX import.
if "--gpu" in sys.argv:
    _gpu_index = sys.argv[sys.argv.index("--gpu") + 1]
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(_gpu_index))

import enactome.studies.allen_v1.audits.network_fidelity as base

from enactome.studies.allen_v1.tracking.dataset import load_trajectory_record


PACKAGE = OUTPUTS / "audits"
SOURCE = PACKAGE / "source_data"
FIGURES = PACKAGE / "figures"
TMP_ROOT = PACKAGE / "visual_fidelity"
DATASET = OUTPUTS / "tracking/dataset"
TRACKING_SEEDS = (32720, 32721, 32722)
REGIMES = {f"tracking_seed{seed}": {"use_bkg": False, "seed": seed} for seed in TRACKING_SEEDS}


base.TMP_ROOT = TMP_ROOT
base.REGIMES = REGIMES


def write_tracking_h5(seed: int, duration_ms: float, output: Path) -> dict:
    import h5py

    record_path = DATASET / f"trajectory_seed{int(seed):06d}.npz"
    record = load_trajectory_record(record_path, include_lgn=True)
    node_parts = []
    time_parts = []
    for node_id, timestamps in record.lgn_spike_data.items():
        values = np.asarray(timestamps, dtype=np.float64)
        keep = (values >= 0.0) & (values < float(duration_ms))
        if np.any(keep):
            node_parts.append(np.full(int(np.count_nonzero(keep)), int(node_id), dtype=np.int64))
            time_parts.append(values[keep])
    node_ids = np.concatenate(node_parts) if node_parts else np.empty((0,), dtype=np.int64)
    timestamps = np.concatenate(time_parts) if time_parts else np.empty((0,), dtype=np.float64)
    order = np.lexsort((timestamps, node_ids))
    node_ids = node_ids[order]
    timestamps = timestamps[order]
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as handle:
        group = handle.create_group("spikes/lgn")
        group.create_dataset("node_ids", data=node_ids, compression="gzip", compression_opts=1)
        group.create_dataset("timestamps", data=timestamps, compression="gzip", compression_opts=1)
        group.attrs["sorting"] = "by_id"
    return {
        "seed": int(seed),
        "record": str(record_path),
        "duration_ms": float(duration_ms),
        "events": int(timestamps.size),
        "active_lgn_nodes": int(np.unique(node_ids).size),
        "h5": str(output),
        "h5_sha256": base.sha256(output),
        "source_record_sha256": base.sha256(record_path),
    }


def prepare(duration_ms: float) -> None:
    manifest = {
        "schema": "tracking_like_long_complete_v1_inputs_v1",
        "dataset": str(DATASET),
        "duration_ms": float(duration_ms),
        "segments": {},
    }
    for seed in TRACKING_SEEDS:
        regime = f"tracking_seed{seed}"
        path = TMP_ROOT / "inputs" / regime / "lgn.h5"
        meta = write_tracking_h5(seed, duration_ms, path)
        manifest["segments"][regime] = {"definition": REGIMES[regime], "lgn": meta, "bkg": None}
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    (TMP_ROOT / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(duration_ms: float, dt_ms: float) -> None:
    from enactome.inputs import build_bundle

    SOURCE.mkdir(parents=True, exist_ok=True)
    bundle = build_bundle(base.DEFAULT_CACHE, base.BASE_CONFIG)
    all_node_ids = np.asarray(bundle.selected_node_ids, dtype=np.int64)
    node_to_internal = {int(node_id): idx for idx, node_id in enumerate(all_node_ids)}
    labels = np.asarray(
        [
            f"{layer}_{'E' if exc else 'I'}"
            for layer, exc in zip(bundle.layer_labels, bundle.is_excitatory)
        ],
        dtype=str,
    )
    rows = []
    group_rows = []
    temporal_rows = []
    count_points = []
    for seed in TRACKING_SEEDS:
        regime = f"tracking_seed{seed}"
        run_dir = TMP_ROOT / "runs" / regime
        nest_summary = json.loads((run_dir / "nest/summary.json").read_text())
        alpha_summary = json.loads((run_dir / "pallas/summary.json").read_text())
        _protocol.validate_run(alpha_summary, DTYPE_NAME)
        nest = np.load(run_dir / "nest/spikes.npz")
        sample = np.load(run_dir / "pallas/sample_spikes.npz")
        sample_node_ids = np.asarray(sample["sampled_node_ids"], dtype=np.int64)
        sample_internal = np.asarray([node_to_internal[int(v)] for v in sample_node_ids], dtype=np.int32)
        lookup = {int(v): i for i, v in enumerate(sample_node_ids)}
        nest_node = np.asarray(nest["node_ids"], dtype=np.int64)
        nest_time = np.asarray(nest["timestamps_ms"], dtype=np.float64)
        keep = np.isin(nest_node, sample_node_ids)
        nest_sample_node = nest_node[keep]
        nest_sample_step = np.rint(nest_time[keep] / float(dt_ms)).astype(np.int64) - 1
        alpha_col = np.asarray(sample["spike_sample_columns"], dtype=np.int32)
        alpha_step = np.asarray(sample["spike_steps"], dtype=np.int64)
        nest_counts = np.zeros(sample_node_ids.size, dtype=np.int32)
        for node_id in nest_sample_node:
            nest_counts[lookup[int(node_id)]] += 1
        alpha_counts = np.bincount(alpha_col, minlength=sample_node_ids.size).astype(np.int32)
        count_corr = (
            float(np.corrcoef(nest_counts, alpha_counts)[0, 1])
            if np.std(nest_counts) > 0 and np.std(alpha_counts) > 0
            else float(np.array_equal(nest_counts, alpha_counts))
        )
        bins = np.arange(0.0, float(duration_ms) + 10.0, 10.0)
        # Compare temporal agreement over the same neuron sample in both simulators.
        nest_sample_time = (nest_sample_step + 1) * float(dt_ms)
        nest_hist = np.histogram(nest_sample_time, bins=bins)[0]
        alpha_hist = np.histogram((alpha_step + 1) * float(dt_ms), bins=bins)[0]
        temporal_corr = (
            float(np.corrcoef(nest_hist, alpha_hist)[0, 1])
            if np.std(nest_hist) > 0 and np.std(alpha_hist) > 0
            else float(np.array_equal(nest_hist, alpha_hist))
        )
        early = {}
        for window_ms in (20.0, 50.0, 200.0, float(duration_ms)):
            matched = reference = estimate = 0
            for column, node_id in enumerate(sample_node_ids):
                ref = nest_sample_step[
                    (nest_sample_node == node_id)
                    & (((nest_sample_step + 1) * float(dt_ms)) <= window_ms)
                ]
                est = alpha_step[
                    (alpha_col == column)
                    & (((alpha_step + 1) * float(dt_ms)) <= window_ms)
                ]
                n_match, n_ref, n_est, _ = base.coincidence_counts(ref, est, tolerance_steps=1)
                matched += n_match
                reference += n_ref
                estimate += n_est
            union = reference + estimate - matched
            early[f"event_jaccard_{int(window_ms)}ms"] = float(matched / union) if union else 1.0
        nest_total = int(nest_summary["network_spikes"])
        alpha_total = int(round(float(alpha_summary["network_spikes"])))
        row = {
            "seed": int(seed),
            "duration_ms": float(duration_ms),
            "nest_network_spikes": nest_total,
            "enactome_network_spikes": alpha_total,
            "network_spike_relative_error": float(abs(alpha_total - nest_total) / max(nest_total, 1)),
            "nest_mean_rate_hz": float(nest_total / (all_node_ids.size * duration_ms / 1000.0)),
            "enactome_mean_rate_hz": float(alpha_total / (all_node_ids.size * duration_ms / 1000.0)),
            "sample_neuron_count_correlation": count_corr,
            "population_10ms_count_correlation": temporal_corr,
            "event_overflow": int(round(float(alpha_summary["event_overflow"]))),
            **early,
        }
        rows.append(row)
        for column in range(sample_node_ids.size):
            count_points.append(
                {
                    "seed": int(seed),
                    "sample_column": int(column),
                    "nest_spikes": int(nest_counts[column]),
                    "enactome_spikes": int(alpha_counts[column]),
                }
            )
        for group in sorted(np.unique(labels)):
            cols = np.flatnonzero(labels[sample_internal] == group)
            denom = max(1, cols.size) * duration_ms / 1000.0
            nest_group = int(np.sum(nest_counts[cols]))
            alpha_group = int(np.sum(alpha_counts[cols]))
            group_rows.append(
                {
                    "seed": int(seed),
                    "group": str(group),
                    "sample_neurons": int(cols.size),
                    "nest_rate_hz": float(nest_group / denom),
                    "enactome_rate_hz": float(alpha_group / denom),
                }
            )
        for index, (left, right) in enumerate(zip(bins[:-1], bins[1:])):
            temporal_rows.append(
                {
                    "seed": int(seed),
                    "bin_start_ms": float(left),
                    "bin_end_ms": float(right),
                    "nest_spikes": int(nest_hist[index]),
                    "enactome_spikes": int(alpha_hist[index]),
                }
            )

    write_csv(SOURCE / "tracking_like_long_v1_fidelity_summary.csv", rows)
    write_csv(SOURCE / "tracking_like_long_v1_group_rates.csv", group_rows)
    write_csv(SOURCE / "tracking_like_long_v1_temporal_counts.csv", temporal_rows)
    write_csv(SOURCE / "tracking_like_long_v1_sample_neuron_counts.csv", count_points)
    manifest = json.loads((TMP_ROOT / "input_manifest.json").read_text())
    payload = {
        "schema": "tracking_like_long_complete_v1_fidelity_v1",
        "network_neurons": int(all_node_ids.size),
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
        "seeds": list(TRACKING_SEEDS),
        "input_manifest": manifest,
        "conditions": rows,
        "evidentiary_boundary": (
            "This analysis tests three 1-s virtual tracking LGN segments on the complete V1. "
            "It does not establish equivalence for arbitrary sensory statistics or require exact "
            "late spike identity in a thresholded recurrent network."
        ),
    }
    (SOURCE / "tracking_like_long_v1_fidelity.json").write_text(json.dumps(payload, indent=2) + "\n")

    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "nest", "pallas", "aggregate"))
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--seed", type=int, choices=TRACKING_SEEDS, default=TRACKING_SEEDS[0])
    parser.add_argument("--duration-ms", type=float, default=1000.0)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--sample-size", type=int, default=16384)
    parser.add_argument("--sample-seed", type=int, default=20260802)
    parser.add_argument("--max-events", type=int, default=8192)
    parser.add_argument("--input-capacity", type=int, default=128)
    args = parser.parse_args()
    regime = f"tracking_seed{args.seed}"
    if args.command == "prepare":
        prepare(args.duration_ms)
    elif args.command == "nest":
        base.run_nest(regime, args.duration_ms, args.dt_ms)
    elif args.command == "pallas":
        base.run_pallas(
            regime,
            args.duration_ms,
            args.dt_ms,
            base.DEFAULT_CACHE,
            args.sample_size,
            args.sample_seed,
            args.max_events,
            args.input_capacity,
        )
    else:
        aggregate(args.duration_ms, args.dt_ms)


if __name__ == "__main__":
    main()
