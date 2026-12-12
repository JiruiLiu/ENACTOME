#!/usr/bin/env python3
"""Compare virtual sources, recurrent GLIF3 dynamics, LGN and fluorescence.

GLIF state comparisons use the configured ENACTOME precision, NEST native double precision
and a 0.1-ms simulation step. Results are written under the configured outputs."""

from __future__ import annotations

from . import protocol as _protocol
_protocol.configure("float64")
from enactome.precision import DTYPE_NAME

import csv
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome-circuit-fidelity-mpl")

import h5py
import numpy as np
import pandas as pd
from scipy.signal import lfilter


from enactome.paths import PACKAGE_ROOT as ROOT, OUTPUTS, ALLEN_ROOT, EXPERIMENT_DATA
PACKAGE = OUTPUTS / "audits"
SOURCE = PACKAGE / "source_data/circuits"
PARAM_DIR = ALLEN_ROOT / "components/cell_models/nest_models"
V1_TRACE = OUTPUTS / "audits/source_data/fidelity/v1_spikes.npz"


import enactome.studies.allen_v1.audits.helpers as common  # noqa: E402
from enactome.studies.allen_v1.audits.nest_reference import NESTGLIF3Network  # noqa: E402
from enactome.studies.allen_v1.lgn import (  # noqa: E402
    convert_to_raster_format,
    load_spikes_from_h5,
    run_lgn_jax_simulation,
)
from enactome.studies.allen_v1.audits.network_inputs import create_edge_data  # noqa: E402


DT_MS = 0.1


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clean_parameter(parameter: dict) -> dict:
    return {key: value for key, value in parameter.items() if not key.startswith("__")}


def virtual_source_audit() -> dict:
    configuration = {
        -1: {
            "spike_times": [10.0, 20.0, 30.0, 50.0],
            "start_time": 5.0,
            "stop_time": 80.0,
            "precise_times": True,
            "origin": 0.0,
        },
        -2: {
            "spike_times": [15.5, 25.3, 40.2, 60.8],
            "start_time": 10.0,
            "stop_time": 70.0,
            "precise_times": True,
            "origin": 0.0,
        },
        -3: {
            "spike_times": [12.35, 22.78, 35.12],
            "start_time": 0.0,
            "stop_time": 100.0,
            "precise_times": False,
            "origin": 0.0,
        },
    }
    result = common.virtual_population_from_config(
        configuration, duration_ms=100.0, dt_ms=DT_MS
    )
    rows = []
    total_expected = 0
    total_observed = 0
    exact = True
    for column, node_id in enumerate(result["id_list"]):
        observed_rows = np.flatnonzero(np.asarray(result["outputs"])[:, column] > 0.0)
        observed_delivery_ms = (observed_rows.astype(np.float64) + 1.0) * DT_MS
        config = configuration[int(node_id)]
        requested = np.asarray(config["spike_times"], dtype=np.float64)
        keep = (requested >= float(config["start_time"])) & (
            requested <= float(config["stop_time"])
        )
        requested = requested[keep]
        # The virtual-source parser assigns an event to the interval ending at
        # the requested time; delivery time is therefore row + one time step.
        expected_delivery_ms = np.ceil((requested - 1.0e-12) / DT_MS) * DT_MS
        matched = np.array_equal(
            np.rint(observed_delivery_ms / DT_MS).astype(np.int64),
            np.rint(expected_delivery_ms / DT_MS).astype(np.int64),
        )
        exact &= bool(matched)
        total_expected += int(expected_delivery_ms.size)
        total_observed += int(observed_delivery_ms.size)
        for requested_ms, expected_ms, observed_ms in zip(
            requested, expected_delivery_ms, observed_delivery_ms
        ):
            rows.append(
                {
                    "node_id": int(node_id),
                    "precise_times": bool(config["precise_times"]),
                    "requested_time_ms": float(requested_ms),
                    "expected_delivery_time_ms": float(expected_ms),
                    "observed_delivery_time_ms": float(observed_ms),
                    "absolute_error_ms": float(abs(expected_ms - observed_ms)),
                }
            )
    write_csv(SOURCE / "virtual_source_timing.csv", rows)
    return {
        "dt_ms": DT_MS,
        "nodes": int(len(configuration)),
        "expected_events": total_expected,
        "observed_events": total_observed,
        "all_delivery_steps_exact": bool(exact),
        "maximum_absolute_error_ms": float(
            max(row["absolute_error_ms"] for row in rows)
        ),
    }


def synthetic_recurrent_audit() -> dict:
    cell_ids = [
        "313861608",
        "314642645",
        "324266189",
        "341442651",
        "395830185",
        "464188580",
        "475517090",
        "479179020",
        "484659182",
        "488419491",
    ]
    files, parameters = common.load_all_allen_params(PARAM_DIR)
    lookup = {
        path.stem.replace("_glif_psc", ""): clean_parameter(parameter)
        for path, parameter in zip(files, parameters)
    }
    selected = [lookup[cell_id] for cell_id in cell_ids]
    parameter_map = {cell_id: parameter for cell_id, parameter in zip(cell_ids, selected)}
    edges = create_edge_data(
        num_neurons=len(cell_ids),
        connection_prob=0.3,
        weight_range=(-2.0, 15.0),
        delay_range=(5.0, 10.0),
        self_connections=False,
        num_receptor_types=4,
        random_seed=100,
    )
    duration_ms = 200.0
    steps = int(round(duration_ms / DT_MS))
    stimulus = np.asarray(
        [80.0, 110.0, 140.0, 100.0, 120.0, 90.0, 130.0, 105.0, 115.0, 95.0],
        dtype=np.float64,
    )
    external = np.zeros((steps, len(cell_ids)), dtype=np.float64)
    external[10:] = stimulus

    nest_result = NESTGLIF3Network(
        num_neurons=len(cell_ids),
        neuron_params=parameter_map,
        edge_data=edges,
        neuron_types=cell_ids,
        dt=DT_MS,
    ).simulate(duration_ms, external)
    alpha_spikes, alpha_voltage, time_ms = common.simulate_network(
        selected,
        edges,
        dt=DT_MS,
        duration=duration_ms,
        external_inputs=external,
    )
    nest_voltage = np.asarray(nest_result["voltage_history"], dtype=np.float64)
    nest_spikes = np.asarray(nest_result["spike_history"], dtype=np.float64)
    alpha_voltage = np.asarray(alpha_voltage, dtype=np.float64)
    alpha_spikes = np.asarray(alpha_spikes, dtype=np.float64)

    rows = []
    for column, cell_id in enumerate(cell_ids):
        correlation = float(
            np.corrcoef(nest_voltage[:, column], alpha_voltage[:, column])[0, 1]
        )
        rows.append(
            {
                "neuron_index": column,
                "cell_id": cell_id,
                "stimulus_pA": float(stimulus[column]),
                "nest_spike_count": int(nest_spikes[:, column].sum()),
                "enactome_spike_count": int(alpha_spikes[:, column].sum()),
                "exact_event_steps": bool(
                    np.array_equal(
                        nest_spikes[:, column] > 0.5,
                        alpha_spikes[:, column] > 0.5,
                    )
                ),
                "voltage_rmse_uV": float(
                    1000.0
                    * np.sqrt(
                        np.mean(
                            (nest_voltage[:, column] - alpha_voltage[:, column]) ** 2
                        )
                    )
                ),
                "voltage_correlation": correlation,
            }
        )
    write_csv(SOURCE / "synthetic_recurrent_per_neuron.csv", rows)
    np.savez_compressed(
        SOURCE / "synthetic_recurrent_trace.npz",
        time_ms=np.asarray(time_ms, dtype=np.float64),
        cell_ids=np.asarray(cell_ids),
        nest_voltage_mV=nest_voltage,
        enactome_voltage_mV=alpha_voltage,
        nest_spikes=nest_spikes.astype(np.uint8),
        enactome_spikes=alpha_spikes.astype(np.uint8),
        stimulus_pA=stimulus,
    )
    return {
        "neurons": len(cell_ids),
        "recurrent_synapses": int(len(edges["weights"])),
        "duration_ms": duration_ms,
        "dt_ms": DT_MS,
        "enactome_state_dtype": DTYPE_NAME,
        "nest_state_dtype": "native double precision",
        "nest_spikes": int(nest_spikes.sum()),
        "enactome_spikes": int(alpha_spikes.sum()),
        "neurons_with_exact_spike_counts": int(
            sum(row["nest_spike_count"] == row["enactome_spike_count"] for row in rows)
        ),
        "neurons_with_exact_event_steps": int(
            sum(bool(row["exact_event_steps"]) for row in rows)
        ),
        "voltage_correlation_minimum": float(
            min(row["voltage_correlation"] for row in rows)
        ),
        "voltage_correlation_median": float(
            np.median([row["voltage_correlation"] for row in rows])
        ),
        "voltage_rmse_uV_median": float(
            np.median([row["voltage_rmse_uV"] for row in rows])
        ),
        "voltage_rmse_uV_maximum": float(
            max(row["voltage_rmse_uV"] for row in rows)
        ),
    }


def event_counter(spikes: dict[int, list[float]], dt_ms: float) -> Counter:
    events: Counter = Counter()
    for node_id, times in spikes.items():
        steps = np.rint(np.asarray(times, dtype=np.float64) / dt_ms).astype(np.int64)
        events.update((int(node_id), int(step)) for step in steps)
    return events


def lgn_audit() -> dict:
    config_file = ROOT / "configs/lgn.json"
    reference_file = EXPERIMENT_DATA / "audits/lgn_reference.h5"
    if not config_file.exists() or not reference_file.exists():
        raise FileNotFoundError("LGN config or generated BMTK reference spike file is missing; run enactome-audits prepare")
    output = run_lgn_jax_simulation(
        config_file,
        random_seed=42,
        use_cache=True,
        rebuild_cache=False,
    )
    alpha = convert_to_raster_format(output)
    reference = load_spikes_from_h5(str(reference_file), population="lgn")
    alpha_events = event_counter(alpha, dt_ms=0.25)
    reference_events = event_counter(reference, dt_ms=0.25)
    matches = sum((alpha_events & reference_events).values())
    union = sum((alpha_events | reference_events).values())
    nodes = sorted(set(alpha) | set(reference))
    alpha_counts = np.asarray([len(alpha.get(node, [])) for node in nodes], dtype=np.float64)
    reference_counts = np.asarray(
        [len(reference.get(node, [])) for node in nodes], dtype=np.float64
    )
    rows = [
        {
            "node_id": int(node),
            "enactome_spikes": int(len(alpha.get(node, []))),
            "reference_spikes": int(len(reference.get(node, []))),
        }
        for node in nodes
    ]
    write_csv(SOURCE / "lgn_per_node_counts.csv", rows)
    return {
        "reference": "independently generated BMTK FilterNet events from the matched movie and seed",
        "random_seed": 42,
        "event_grid_ms": 0.25,
        "enactome_events": int(sum(alpha_events.values())),
        "reference_events": int(sum(reference_events.values())),
        "active_nodes_enactome": int(len(alpha)),
        "active_nodes_reference": int(len(reference)),
        "exact_event_matches": int(matches),
        "event_jaccard": float(matches / union) if union else 1.0,
        "per_node_count_correlation": float(
            np.corrcoef(alpha_counts, reference_counts)[0, 1]
        ),
        "maximum_node_count_difference": int(
            np.max(np.abs(alpha_counts - reference_counts))
        ),
        "engine": output["runtime"]["engine"],
    }


def l23_excitatory_fluorescence_audit() -> dict:
    with np.load(V1_TRACE) as payload:
        sampled_nodes = np.asarray(payload["sampled_node_ids"], dtype=np.int64)
        nest_nodes = np.asarray(payload["nest_node_ids"], dtype=np.int64)
        nest_times = np.asarray(payload["nest_timestamps_ms"], dtype=np.float64)
        alpha_nodes = np.asarray(payload["enactome_node_ids"], dtype=np.int64)
        alpha_times = np.asarray(payload["enactome_timestamps_ms"], dtype=np.float64)
        duration_ms = float(np.asarray(payload["duration_ms"]))
        source_dt_ms = float(np.asarray(payload["dt_ms"]))
        source_state_dtype = str(payload["enactome_state_dtype"].item())
    node_types = pd.read_csv(
        ALLEN_ROOT / "network/v1_node_types.csv", sep=r"\s+"
    )
    l23e_type_ids = node_types.loc[
        (node_types["layer"] == "L23") & (node_types["ei"] == "e"),
        "node_type_id",
    ].to_numpy()
    with h5py.File(ALLEN_ROOT / "network/v1_nodes.h5", "r") as handle:
        all_node_ids = np.asarray(handle["nodes/v1/node_id"], dtype=np.int64)
        all_type_ids = np.asarray(handle["nodes/v1/node_type_id"], dtype=np.int64)
    l23e_nodes = all_node_ids[np.isin(all_type_ids, l23e_type_ids)]
    selected = sampled_nodes[np.isin(sampled_nodes, l23e_nodes)]
    lookup = {int(node): index for index, node in enumerate(selected)}
    steps = int(round(duration_ms / source_dt_ms))

    def matrix(nodes: np.ndarray, times: np.ndarray) -> np.ndarray:
        out = np.zeros((len(selected), steps), dtype=np.float64)
        for node, time_ms in zip(nodes, times):
            row = lookup.get(int(node))
            if row is None:
                continue
            column = int(round(float(time_ms) / source_dt_ms)) - 1
            if 0 <= column < steps:
                out[row, column] += 1.0
        return out

    nest_spikes = matrix(nest_nodes, nest_times)
    alpha_spikes = matrix(alpha_nodes, alpha_times)
    dt_s = source_dt_ms / 1000.0
    tau_rise_s = 0.1
    tau_decay_s = 1.5
    decay = np.exp(-dt_s / tau_decay_s)
    combined = np.exp(-dt_s * (1.0 / tau_decay_s + 1.0 / tau_rise_s))

    def filter_spikes(spikes: np.ndarray) -> np.ndarray:
        slow = lfilter([1.0], [1.0, -decay], spikes, axis=1)
        fast = lfilter([1.0], [1.0, -combined], spikes, axis=1)
        return slow - fast

    nest_fluorescence = filter_spikes(nest_spikes)
    alpha_fluorescence = filter_spikes(alpha_spikes)
    variable = (np.std(nest_fluorescence, axis=1) > 1.0e-12) | (
        np.std(alpha_fluorescence, axis=1) > 1.0e-12
    )
    correlations = []
    rows = []
    for index in np.flatnonzero(variable):
        correlation = float(
            np.corrcoef(nest_fluorescence[index], alpha_fluorescence[index])[0, 1]
        )
        correlations.append(correlation)
        rows.append(
            {
                "node_id": int(selected[index]),
                "nest_spike_count": int(nest_spikes[index].sum()),
                "enactome_spike_count": int(alpha_spikes[index].sum()),
                "fluorescence_correlation": correlation,
                "fluorescence_rmse": float(
                    np.sqrt(
                        np.mean(
                            (
                                nest_fluorescence[index]
                                - alpha_fluorescence[index]
                            )
                            ** 2
                        )
                    )
                ),
            }
        )
    write_csv(SOURCE / "l23e_fluorescence_active_neurons.csv", rows)
    time_ms = (np.arange(steps, dtype=np.float64) + 1.0) * source_dt_ms
    np.savez_compressed(
        SOURCE / "l23e_population_fluorescence.npz",
        time_ms=time_ms,
        nest_population_mean=np.mean(nest_fluorescence, axis=0),
        enactome_population_mean=np.mean(alpha_fluorescence, axis=0),
        selected_l23e_nodes=selected,
        active_l23e_nodes=selected[variable],
    )
    population_correlation = float(
        np.corrcoef(
            np.mean(nest_fluorescence, axis=0),
            np.mean(alpha_fluorescence, axis=0),
        )[0, 1]
    )
    return {
        "source": "elevated-LGN-plus-background complete-V1 matched replay",
        "enactome_state_dtype": source_state_dtype,
        "nest_state_dtype": "native double precision",
        "duration_ms": duration_ms,
        "dt_ms": source_dt_ms,
        "sampled_l23e_neurons": int(len(selected)),
        "active_l23e_neurons": int(np.count_nonzero(variable)),
        "nest_l23e_events": int(nest_spikes.sum()),
        "enactome_l23e_events": int(alpha_spikes.sum()),
        "filter": {
            "form": "dual-exponential calcium-like kernel",
            "tau_rise_s": tau_rise_s,
            "tau_decay_s": tau_decay_s,
        },
        "active_neuron_correlation_minimum": float(np.min(correlations)),
        "active_neuron_correlation_median": float(np.median(correlations)),
        "population_mean_correlation": population_correlation,
        "maximum_active_neuron_rmse": float(max(row["fluorescence_rmse"] for row in rows)),
    }


def main() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "circuit_fidelity",
        "numeric_protocol": {
            "resolution_ms": DT_MS,
            "enactome_state_dtype": DTYPE_NAME,
            "nest_state_dtype": "native double precision",
            "scope": "Cellular and controlled-circuit GLIF state comparisons; fluorescence uses the float32 complete-V1 replay; LGN event generation has its own 0.25-ms event grid",
        },
        "virtual_source": virtual_source_audit(),
        "synthetic_recurrent_network": synthetic_recurrent_audit(),
        "lgn": lgn_audit(),
        "l23e_fluorescence": l23_excitatory_fluorescence_audit(),
    }
    path = SOURCE / "summary.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
