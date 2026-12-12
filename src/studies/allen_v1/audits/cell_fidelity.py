#!/usr/bin/env python3
"""Compare Allen GLIF3 cells with NEST at dt=0.1 ms.

F-I protocol: 0-1000 pA in 20-pA steps, with current from 200 to 800 ms
within a 1000-ms run. Receptor protocol: 500-ms deterministic Poisson input
with weights (700, 750, 1000, 600) pA. Each protocol batches all cells.
"""

from __future__ import annotations

from . import protocol as _protocol
_protocol.configure("float64")
from enactome.precision import DTYPE_NAME

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome_mplconfig")
if "--gpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1]

import matplotlib as mpl
import matplotlib.pyplot as plt
import nest
import numpy as np


from enactome.paths import OUTPUTS, ALLEN_ROOT
ENACTOME_DTYPE = DTYPE_NAME

import enactome.studies.allen_v1.audits.helpers as common


PACKAGE = OUTPUTS / "audits"
SOURCE = PACKAGE / "source_data"
FIGURES = PACKAGE / "figures"
PARAM_DIR = ALLEN_ROOT / "components/cell_models/nest_models"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
        }
    )


def clean_params(params: dict) -> dict:
    return {k: v for k, v in params.items() if not k.startswith("__")}


def nest_fi_population(params_list: list[dict], currents: np.ndarray) -> np.ndarray:
    dt = 0.1
    duration = 1000.0
    stim_start = 200.0
    stim_end = 800.0
    repeated = [clean_params(p) for p in params_list for _ in currents]
    current_vector = np.tile(currents, len(params_list)).astype(float)

    nest.ResetKernel()
    nest.SetKernelStatus({"resolution": dt, "print_time": False, "local_num_threads": 1})
    nest.set_verbosity("M_WARNING")
    neurons = nest.Create("glif_psc", len(repeated))
    nest.SetStatus(neurons, repeated)
    generators = nest.Create("dc_generator", len(repeated))
    nest.SetStatus(
        generators,
        [
            {"amplitude": float(current), "start": stim_start - dt, "stop": stim_end - dt}
            for current in current_vector
        ],
    )
    nest.Connect(generators, neurons, conn_spec="one_to_one", syn_spec={"delay": dt})
    recorder = nest.Create("spike_recorder", params={"record_to": "memory"})
    nest.Connect(neurons, recorder)
    nest.Simulate(duration)
    events = nest.GetStatus(recorder)[0]["events"]
    senders = np.asarray(events["senders"], dtype=np.int64)
    times = np.asarray(events["times"], dtype=float)
    node_ids = np.asarray(neurons.tolist(), dtype=np.int64)
    index = {int(node_id): idx for idx, node_id in enumerate(node_ids)}
    counts = np.zeros(len(repeated), dtype=np.int32)
    keep = (times >= stim_start) & (times < stim_end)
    for sender in senders[keep]:
        counts[index[int(sender)]] += 1
    return (counts.reshape(len(params_list), len(currents)) / 0.6).astype(np.float64)


def deterministic_receptor_events(duration_ms: float, dt_ms: float) -> tuple[list[list[float]], list[list[float]]]:
    rates = [15.0, 10.0, 20.0, 15.0]
    amplitudes = [700.0, 750.0, 1000.0, 600.0]
    all_times: list[list[float]] = []
    all_weights: list[list[float]] = []
    for receptor, (rate, amplitude) in enumerate(zip(rates, amplitudes)):
        rng = np.random.default_rng(20260801 + receptor)
        t = 0.0
        values = []
        while True:
            t += float(rng.exponential(1000.0 / rate))
            if t >= duration_ms:
                break
            rounded = round(t / dt_ms) * dt_ms
            if 0.0 < rounded < duration_ms:
                values.append(float(rounded))
        values = sorted(set(values))
        all_times.append(values)
        all_weights.append([amplitude] * len(values))
    return all_times, all_weights


def nest_synapse_population(
    params_list: list[dict],
    spike_times: list[list[float]],
    spike_weights: list[list[float]],
    *,
    duration_ms: float,
    dt_ms: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    nest.ResetKernel()
    nest.SetKernelStatus({"resolution": dt_ms, "print_time": False, "local_num_threads": 1})
    nest.set_verbosity("M_WARNING")
    neurons = nest.Create("glif_psc", len(params_list))
    nest.SetStatus(neurons, [clean_params(p) for p in params_list])
    for receptor, (times, weights) in enumerate(zip(spike_times, spike_weights), start=1):
        if not times:
            continue
        generator = nest.Create(
            "spike_generator",
            1,
            {"spike_times": times, "spike_weights": weights},
        )
        nest.Connect(generator, neurons, syn_spec={"receptor_type": receptor, "delay": dt_ms})
    multimeter = nest.Create("multimeter", 1, {"record_from": ["V_m"], "interval": dt_ms})
    recorder = nest.Create("spike_recorder", 1, {"record_to": "memory"})
    nest.Connect(multimeter, neurons)
    nest.Connect(neurons, recorder)
    nest.Simulate(duration_ms)

    node_ids = np.asarray(neurons.tolist(), dtype=np.int64)
    node_index = {int(node_id): idx for idx, node_id in enumerate(node_ids)}
    # NEST multimeters record at dt, 2dt, ..., duration-dt. ENACTOME row 0
    # is the state after the first dt update, so the first steps-1 rows align.
    steps = int(round(duration_ms / dt_ms)) - 1
    voltage = np.full((steps, len(params_list)), np.nan, dtype=np.float64)
    mm_events = nest.GetStatus(multimeter)[0]["events"]
    for sender, time_ms, value in zip(mm_events["senders"], mm_events["times"], mm_events["V_m"]):
        row = int(round(float(time_ms) / dt_ms)) - 1
        if 0 <= row < steps:
            voltage[row, node_index[int(sender)]] = float(value)
    if np.isnan(voltage).any():
        raise RuntimeError("Incomplete NEST multimeter matrix")

    output_spikes = [list() for _ in params_list]
    sp_events = nest.GetStatus(recorder)[0]["events"]
    for sender, time_ms in zip(sp_events["senders"], sp_events["times"]):
        output_spikes[node_index[int(sender)]].append(float(time_ms))
    return voltage, [np.asarray(values, dtype=float) for values in output_spikes]


def spike_times_from_binary(spikes: np.ndarray, dt_ms: float) -> list[np.ndarray]:
    return [
        (np.flatnonzero(spikes[:, i] > 0.5) + 1).astype(float) * dt_ms
        for i in range(spikes.shape[1])
    ]


def coincidence_f1(reference: np.ndarray, estimate: np.ndarray, tolerance_ms: float = 1.01) -> float:
    reference = np.asarray(reference, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    if reference.size == 0 and estimate.size == 0:
        return 1.0
    if reference.size == 0 or estimate.size == 0:
        return 0.0
    used = np.zeros(estimate.size, dtype=bool)
    matches = 0
    for value in reference:
        candidates = np.where((~used) & (np.abs(estimate - value) <= tolerance_ms))[0]
        if candidates.size:
            best = candidates[np.argmin(np.abs(estimate[candidates] - value))]
            used[best] = True
            matches += 1
    precision = matches / estimate.size
    recall = matches / reference.size
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_numeric_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in list(row.items()):
            if key == "cell_id":
                continue
            row[key] = float(value)
    return rows


def make_figure(fi_rows: list[dict], syn_rows: list[dict], nest_fi: np.ndarray, alpha_fi: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), constrained_layout=True)
    color = "#3B4CC0"
    metrics = [
        (axes[0, 0], np.array([r["fi_mae_hz"] for r in fi_rows]), "F-I MAE (Hz)"),
        (axes[1, 0], 1000.0 * np.array([r["voltage_rmse_mV"] for r in syn_rows]), "Voltage RMSE (µV)"),
    ]
    for ax, values, xlabel in metrics:
        values = values[np.isfinite(values)]
        ax.hist(values, bins=22, color=color, alpha=0.78, edgecolor="white", linewidth=0.4)
        ax.axvline(np.median(values), color="#1A1A1A", lw=1.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cell types")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ECECEC", lw=0.5)

    exact_panels = [
        (
            axes[0, 1],
            np.array([r["rheobase_difference_pA"] for r in fi_rows]),
            "Rheobase difference (pA)",
            (-20, 20),
        ),
        (
            axes[1, 2],
            np.array([r["spike_count_difference"] for r in syn_rows]),
            "Output spike-count difference",
            (-1, 1),
        ),
    ]
    for ax, values, xlabel, xlim in exact_panels:
        exact = int(np.count_nonzero(values == 0))
        ax.bar(0, exact, width=0.12 * (xlim[1] - xlim[0]), color=color, alpha=0.78)
        ax.axvline(0, color="#1A1A1A", lw=1.0)
        ax.text(
            0.5,
            0.93,
            f"{exact}/{len(values)} exact",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#1A1A1A",
            fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(0, max(len(values) * 1.14, 1))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cell types")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ECECEC", lw=0.5)

    decorrelation = np.maximum(
        1.0 - np.array([r["voltage_correlation"] for r in syn_rows], dtype=float),
        1e-14,
    )
    ax = axes[1, 1]
    bins = np.logspace(np.floor(np.log10(decorrelation.min())), np.ceil(np.log10(decorrelation.max())), 18)
    ax.hist(decorrelation, bins=bins, color=color, alpha=0.78, edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(decorrelation), color="#1A1A1A", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("1 − voltage correlation")
    ax.set_ylabel("Cell types")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ECECEC", lw=0.5)

    ax = axes[0, 2]
    ax.scatter(nest_fi.ravel(), alpha_fi.ravel(), s=4, color=color, alpha=0.26, linewidth=0)
    upper = float(max(nest_fi.max(), alpha_fi.max(), 1.0))
    ax.plot([0, upper], [0, upper], color="#1A1A1A", lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("NEST firing rate (Hz)")
    ax.set_ylabel("ENACTOME firing rate (Hz)")
    ax.set_aspect("equal", adjustable="box")
    ax.spines[["top", "right"]].set_visible(False)

    for label, ax in zip("abcdef", axes.ravel()):
        ax.text(-0.19, 1.04, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    for suffix in ("svg", "png"):
        fig.savefig(FIGURES / f"quantitative_glif3_fidelity.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-cells", type=int, default=0)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    SOURCE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    configure_style()
    if args.plot_only:
        curves = np.load(SOURCE / "glif3_fidelity_curves.npz", allow_pickle=True)
        make_figure(
            read_numeric_csv(SOURCE / "glif3_fi_all_types.csv"),
            read_numeric_csv(SOURCE / "glif3_four_receptor_all_types.csv"),
            curves["nest_firing_rate_hz"],
            curves["enactome_firing_rate_hz"],
        )
        return
    files, params_list = common.load_all_allen_params(PARAM_DIR)
    if args.max_cells > 0:
        files = files[: args.max_cells]
        params_list = params_list[: args.max_cells]
    names = [path.stem.replace("_glif_psc", "") for path in files]

    currents = np.arange(0, 1001, 20, dtype=np.float64)
    nest_fi = nest_fi_population(params_list, currents)
    alpha_result = common.run_fi_curve_population(
        params_list,
        currents,
        duration_ms=1000.0,
        stim_start_ms=200.0,
        stim_end_ms=800.0,
        dt_ms=0.1,
    )
    alpha_fi = np.asarray(alpha_result["frequencies"])
    fi_rows = []
    for i, name in enumerate(names):
        nest_curve = nest_fi[i]
        alpha_curve = alpha_fi[i]
        nest_counts = np.rint(nest_curve * 0.6).astype(int)
        alpha_counts = np.rint(alpha_curve * 0.6).astype(int)
        nest_active = np.flatnonzero(nest_curve > 0)
        alpha_active = np.flatnonzero(alpha_curve > 0)
        nest_rheo = float(currents[nest_active[0]]) if nest_active.size else float("nan")
        alpha_rheo = float(currents[alpha_active[0]]) if alpha_active.size else float("nan")
        rheo_diff = alpha_rheo - nest_rheo if np.isfinite(nest_rheo) and np.isfinite(alpha_rheo) else float("nan")
        fi_rows.append(
            {
                "cell_id": name,
                "fi_mae_hz": float(np.mean(np.abs(alpha_curve - nest_curve))),
                "fi_max_error_hz": float(np.max(np.abs(alpha_curve - nest_curve))),
                "fi_normalized_absolute_area_error": float(
                    np.sum(np.abs(alpha_curve - nest_curve)) / max(np.sum(np.abs(nest_curve)), 1e-12)
                ),
                "rheobase_nest_pA": nest_rheo,
                "rheobase_enactome_pA": alpha_rheo,
                "rheobase_difference_pA": rheo_diff,
                "frequency_within_1e_minus_4_fraction": float(np.mean(np.isclose(alpha_curve, nest_curve, atol=1e-4, rtol=0))),
                "exact_spike_count_fraction": float(np.mean(alpha_counts == nest_counts)),
                "max_spike_count_difference": int(np.max(np.abs(alpha_counts - nest_counts))),
                "total_absolute_spike_count_difference": int(np.sum(np.abs(alpha_counts - nest_counts))),
            }
        )

    duration_ms = 500.0
    dt_ms = 0.1
    spike_times, spike_weights = deterministic_receptor_events(duration_ms, dt_ms)
    nest_voltage, nest_spikes = nest_synapse_population(
        params_list,
        spike_times,
        spike_weights,
        duration_ms=duration_ms,
        dt_ms=dt_ms,
    )
    base_drive = common._spike_lists_to_drive(
        spike_times,
        spike_weights,
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        num_receptors=4,
    )
    drives = np.repeat(base_drive[:, :, None], len(params_list), axis=2)
    alpha_syn = common.run_synapse_population(
        params_list,
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        precomputed_drives=drives,
    )
    alpha_voltage = np.asarray(alpha_syn["voltage_history"][: nest_voltage.shape[0]])
    alpha_spikes = spike_times_from_binary(alpha_syn["spike_history"], dt_ms)
    syn_rows = []
    for i, name in enumerate(names):
        x = nest_voltage[:, i].astype(float)
        y = alpha_voltage[:, i].astype(float)
        corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 1.0
        syn_rows.append(
            {
                "cell_id": name,
                "voltage_rmse_mV": float(np.sqrt(np.mean((x - y) ** 2))),
                "voltage_mae_mV": float(np.mean(np.abs(x - y))),
                "voltage_correlation": corr,
                "nest_output_spike_count": int(nest_spikes[i].size),
                "enactome_output_spike_count": int(alpha_spikes[i].size),
                "spike_count_difference": int(alpha_spikes[i].size - nest_spikes[i].size),
                "spike_coincidence_f1": coincidence_f1(nest_spikes[i], alpha_spikes[i]),
            }
        )

    # Evaluate the prespecified representative and highest-count models.
    trace_dir = SOURCE / "fidelity"
    trace_dir.mkdir(parents=True, exist_ok=True)
    selections = [("receptor_trace.npz", names.index("318808427"))] if "318808427" in names else []
    selections.append(("receptor_high_count.npz", int(np.argmax([len(x) for x in nest_spikes]))))
    for filename, index in selections:
        np.savez_compressed(trace_dir / filename, cell_id=names[index],
            time_ms=(np.arange(nest_voltage.shape[0]) + 1) * dt_ms,
            nest_voltage_mV=nest_voltage[:, index], enactome_voltage_mV=alpha_voltage[:, index],
            nest_spike_times_ms=nest_spikes[index], enactome_spike_times_ms=alpha_spikes[index])

    write_csv(SOURCE / "glif3_fi_all_types.csv", fi_rows)
    write_csv(SOURCE / "glif3_four_receptor_all_types.csv", syn_rows)
    np.savez_compressed(
        SOURCE / "glif3_fidelity_curves.npz",
        cell_ids=np.asarray(names),
        currents_pA=currents,
        nest_firing_rate_hz=nest_fi,
        enactome_firing_rate_hz=alpha_fi,
        receptor_event_times=np.asarray(spike_times, dtype=object),
    )
    make_figure(fi_rows, syn_rows, nest_fi, alpha_fi)

    summary = {
        "num_cell_types": len(names),
        "numeric_protocol": {
            "resolution_ms": 0.1,
            "enactome_state_dtype": ENACTOME_DTYPE,
            "nest_state_dtype": "native double precision",
            "interpretation": (
                f"ENACTOME was evaluated in {ENACTOME_DTYPE} against NEST at its "
                "native double precision."
            ),
        },
        "fi_protocol": {"currents_pA": [0, 1000, 20], "duration_ms": 1000, "stimulus_ms": [200, 800], "dt_ms": 0.1},
        "four_receptor_protocol": {
            "duration_ms": duration_ms,
            "dt_ms": dt_ms,
            "rates_hz": [15, 10, 20, 15],
            "weights_pA": [700, 750, 1000, 600],
            "event_seed_base": 20260801,
        },
        "fi_mae_hz_median": float(np.nanmedian([r["fi_mae_hz"] for r in fi_rows])),
        "fi_mae_hz_p95": float(np.nanquantile([r["fi_mae_hz"] for r in fi_rows], 0.95)),
        "fi_mae_hz_max": float(np.nanmax([r["fi_mae_hz"] for r in fi_rows])),
        "fi_normalized_area_error_p95": float(np.nanquantile([r["fi_normalized_absolute_area_error"] for r in fi_rows], 0.95)),
        "fi_exact_spike_count_fraction_median": float(np.nanmedian([r["exact_spike_count_fraction"] for r in fi_rows])),
        "fi_exact_spike_count_fraction_all_points": float(np.mean([r["exact_spike_count_fraction"] for r in fi_rows])),
        "fi_cells_exact_at_all_currents": int(np.sum([r["total_absolute_spike_count_difference"] == 0 for r in fi_rows])),
        "fi_cells_with_any_spike_count_difference": int(np.sum([r["total_absolute_spike_count_difference"] > 0 for r in fi_rows])),
        "fi_max_spike_count_difference_at_one_current": int(np.max([r["max_spike_count_difference"] for r in fi_rows])),
        "fi_total_absolute_spike_count_difference_all_points": int(np.sum([r["total_absolute_spike_count_difference"] for r in fi_rows])),
        "rheobase_abs_difference_pA_median": float(np.nanmedian(np.abs([r["rheobase_difference_pA"] for r in fi_rows]))),
        "voltage_rmse_mV_median": float(np.nanmedian([r["voltage_rmse_mV"] for r in syn_rows])),
        "voltage_rmse_mV_max": float(np.nanmax([r["voltage_rmse_mV"] for r in syn_rows])),
        "voltage_correlation_median": float(np.nanmedian([r["voltage_correlation"] for r in syn_rows])),
        "spike_coincidence_f1_median": float(np.nanmedian([r["spike_coincidence_f1"] for r in syn_rows])),
        "spike_count_exact_fraction": float(np.mean([r["spike_count_difference"] == 0 for r in syn_rows])),
    }
    (SOURCE / "glif3_fidelity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
