#!/usr/bin/env python3
"""Compare a seeded 1,000-neuron circuit with virtual inputs at dt=0.1 ms.

ENACTOME uses its configured precision; NEST uses double precision.
"""

from __future__ import annotations

from . import protocol as _protocol
_protocol.configure("float64")
from enactome.precision import DTYPE_NAME

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome-medium-fidelity-mpl")

import numpy as np


from enactome.paths import OUTPUTS, ALLEN_ROOT
PACKAGE = OUTPUTS / "audits"
SOURCE = PACKAGE / "source_data/circuits/network"
PARAM_DIR = ALLEN_ROOT / "components/cell_models/nest_models"


import enactome.studies.allen_v1.audits.helpers as common  # noqa: E402
from enactome.studies.allen_v1.audits.nest_reference import NESTGLIF3Network  # noqa: E402


SEED = 20260810
N_NEURONS = 1_000
N_VIRTUAL = 128
RECURRENT_OUT_DEGREE = 10
VIRTUAL_OUT_DEGREE = 12
DT_MS = 0.1
DURATION_MS = 120.0


def clean_parameter(parameter: dict) -> dict:
    return {key: value for key, value in parameter.items() if not key.startswith("__")}


def edge_dict(
    sources: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    delays: np.ndarray,
    receptors: np.ndarray,
) -> dict[str, list]:
    weights = np.asarray(weights, dtype=np.float64)
    return {
        "source_node_ids": np.asarray(sources, dtype=np.int64).tolist(),
        "target_node_ids": np.asarray(targets, dtype=np.int64).tolist(),
        "weights": weights.tolist(),
        "delays": np.asarray(delays, dtype=np.float64).tolist(),
        "nsyns": np.ones(weights.size, dtype=np.float64).tolist(),
        "syn_weights": weights.tolist(),
        "receptor_types": np.asarray(receptors, dtype=np.int64).tolist(),
    }


def make_recurrent_edges(rng: np.random.Generator) -> dict[str, list]:
    sources = np.repeat(np.arange(N_NEURONS, dtype=np.int64), RECURRENT_OUT_DEGREE)
    targets = np.empty(sources.size, dtype=np.int64)
    for source in range(N_NEURONS):
        candidates = rng.choice(N_NEURONS - 1, size=RECURRENT_OUT_DEGREE, replace=False)
        candidates = candidates + (candidates >= source)
        start = source * RECURRENT_OUT_DEGREE
        targets[start : start + RECURRENT_OUT_DEGREE] = candidates

    inhibitory_source = (sources % 5) == 0
    receptors = np.where(
        inhibitory_source,
        rng.choice(np.asarray([3, 4]), size=sources.size),
        rng.choice(np.asarray([1, 2]), size=sources.size),
    )
    magnitude = rng.uniform(0.4, 2.0, size=sources.size)
    weights = np.where(inhibitory_source, -magnitude, magnitude)
    delay_steps = rng.integers(10, 31, size=sources.size)
    return edge_dict(sources, targets, weights, delay_steps * DT_MS, receptors)


def make_virtual_input(rng: np.random.Generator) -> tuple[dict, dict[str, list]]:
    virtual_nodes: dict[int, dict] = {}
    for index in range(N_VIRTUAL):
        node_id = -(index + 1)
        phase_step = index % 20
        interval_steps = 80 + (index % 7) * 10
        first_step = 20 + phase_step
        event_steps = np.arange(first_step, int(DURATION_MS / DT_MS), interval_steps)
        virtual_nodes[node_id] = {
            "spike_times": (event_steps.astype(np.float64) * DT_MS).tolist(),
            "start_time": 0.0,
            "stop_time": DURATION_MS,
            "precise_times": True,
            "origin": 0.0,
        }

    sources = np.repeat(-np.arange(1, N_VIRTUAL + 1, dtype=np.int64), VIRTUAL_OUT_DEGREE)
    targets = np.concatenate(
        [rng.choice(N_NEURONS, size=VIRTUAL_OUT_DEGREE, replace=False) for _ in range(N_VIRTUAL)]
    )
    receptors = rng.choice(np.asarray([1, 2]), size=sources.size, p=[0.7, 0.3])
    weights = rng.uniform(8.0, 22.0, size=sources.size)
    delay_steps = rng.integers(5, 16, size=sources.size)
    return virtual_nodes, edge_dict(
        sources, targets, weights, delay_steps * DT_MS, receptors
    )


def pearson_or_none(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def binned_population(spikes: np.ndarray, bin_ms: float) -> np.ndarray:
    bin_steps = int(round(bin_ms / DT_MS))
    usable = (spikes.shape[0] // bin_steps) * bin_steps
    return spikes[:usable].reshape(-1, bin_steps, spikes.shape[1]).sum(axis=(1, 2))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    files, parameters = common.load_all_allen_params(PARAM_DIR)
    clean = [clean_parameter(parameter) for parameter in parameters]
    selected_indices = rng.integers(0, len(clean), size=N_NEURONS)
    selected = [clean[int(index)] for index in selected_indices]
    cell_ids = [files[int(index)].stem.replace("_glif_psc", "") for index in selected_indices]
    parameter_map = {cell_id: parameter for cell_id, parameter in zip(cell_ids, selected)}

    recurrent_edges = make_recurrent_edges(rng)
    virtual_nodes, virtual_edges = make_virtual_input(rng)
    steps = int(round(DURATION_MS / DT_MS))
    external = np.zeros((steps, N_NEURONS), dtype=np.float64)
    drive = rng.uniform(88.0, 132.0, size=N_NEURONS)
    external[int(round(5.0 / DT_MS)) :] = drive

    nest_result = NESTGLIF3Network(
        num_neurons=N_NEURONS,
        neuron_params=parameter_map,
        edge_data=recurrent_edges,
        neuron_types=cell_ids,
        dt=DT_MS,
        virtual_nodes=virtual_nodes,
        virtual_edge_data=virtual_edges,
    ).simulate(DURATION_MS, external)
    alpha_spikes, alpha_voltage, time_ms = common.simulate_network(
        selected,
        recurrent_edges,
        dt=DT_MS,
        duration=DURATION_MS,
        external_inputs=external,
        virtual_nodes=virtual_nodes,
        virtual_edge_data=virtual_edges,
    )

    nest_spikes = np.asarray(nest_result["spike_history"], dtype=np.uint8)
    nest_voltage = np.asarray(nest_result["voltage_history"], dtype=np.float64)
    alpha_spikes = np.asarray(alpha_spikes > 0.5, dtype=np.uint8)
    alpha_voltage = np.asarray(alpha_voltage, dtype=np.float64)
    nest_counts = nest_spikes.sum(axis=0).astype(np.int64)
    alpha_counts = alpha_spikes.sum(axis=0).astype(np.int64)
    overlap = int(np.logical_and(nest_spikes > 0, alpha_spikes > 0).sum())
    union = int(np.logical_or(nest_spikes > 0, alpha_spikes > 0).sum())

    sample_indices = np.linspace(0, N_NEURONS - 1, 64, dtype=np.int64)
    voltage_rows = []
    correlations = []
    rmses = []
    for neuron in sample_indices:
        correlation = pearson_or_none(nest_voltage[:, neuron], alpha_voltage[:, neuron])
        rmse_uv = float(
            1_000.0
            * np.sqrt(np.mean((nest_voltage[:, neuron] - alpha_voltage[:, neuron]) ** 2))
        )
        if correlation is not None:
            correlations.append(correlation)
        rmses.append(rmse_uv)
        voltage_rows.append(
            {
                "neuron_index": int(neuron),
                "cell_id": cell_ids[int(neuron)],
                "nest_spike_count": int(nest_counts[neuron]),
                "enactome_spike_count": int(alpha_counts[neuron]),
                "voltage_correlation": "" if correlation is None else correlation,
                "voltage_rmse_uV": rmse_uv,
            }
        )

    virtual_event_count = int(
        sum(len(config["spike_times"]) for config in virtual_nodes.values())
    )
    count_correlation = pearson_or_none(nest_counts, alpha_counts)
    population_1ms_correlation = pearson_or_none(
        binned_population(nest_spikes, 1.0), binned_population(alpha_spikes, 1.0)
    )
    summary = {
        "schema": "network_fidelity_v1",
        "seed": SEED,
        "neurons": N_NEURONS,
        "allen_glif3_parameterizations_available": len(clean),
        "recurrent_synapses": len(recurrent_edges["weights"]),
        "recurrent_out_degree": RECURRENT_OUT_DEGREE,
        "virtual_nodes": N_VIRTUAL,
        "virtual_synapses": len(virtual_edges["weights"]),
        "virtual_out_degree": VIRTUAL_OUT_DEGREE,
        "configured_virtual_events": virtual_event_count,
        "duration_ms": DURATION_MS,
        "dt_ms": DT_MS,
        "enactome_state_dtype": DTYPE_NAME,
        "nest_state_dtype": "native double precision",
        "nest_spikes": int(nest_spikes.sum()),
        "enactome_spikes": int(alpha_spikes.sum()),
        "absolute_spike_count_difference": int(abs(int(nest_spikes.sum()) - int(alpha_spikes.sum()))),
        "neurons_with_exact_spike_counts": int(np.count_nonzero(nest_counts == alpha_counts)),
        "per_neuron_spike_count_correlation": count_correlation,
        "population_count_correlation_1ms": population_1ms_correlation,
        "exact_event_matches": overlap,
        "event_union": union,
        "event_jaccard": float(overlap / union) if union else None,
        "voltage_sample_size": int(sample_indices.size),
        "voltage_correlations_defined": len(correlations),
        "voltage_correlation_minimum": float(np.min(correlations)) if correlations else None,
        "voltage_correlation_median": float(np.median(correlations)) if correlations else None,
        "voltage_rmse_uV_median": float(np.median(rmses)),
        "voltage_rmse_uV_maximum": float(np.max(rmses)),
    }

    write_csv(SOURCE / "per_neuron_counts.csv", [
        {
            "neuron_index": index,
            "cell_id": cell_ids[index],
            "nest_spike_count": int(nest_counts[index]),
            "enactome_spike_count": int(alpha_counts[index]),
        }
        for index in range(N_NEURONS)
    ])
    write_csv(SOURCE / "voltage_sample.csv", voltage_rows)
    np.savez_compressed(
        SOURCE / "trace.npz",
        time_ms=np.asarray(time_ms, dtype=np.float64),
        sample_indices=sample_indices,
        nest_voltage_mV=nest_voltage[:, sample_indices],
        enactome_voltage_mV=alpha_voltage[:, sample_indices],
        nest_spikes=nest_spikes,
        enactome_spikes=alpha_spikes,
        nest_population_counts_1ms=binned_population(nest_spikes, 1.0),
        enactome_population_counts_1ms=binned_population(alpha_spikes, 1.0),
    )
    (SOURCE / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
