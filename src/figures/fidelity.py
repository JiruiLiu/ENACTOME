"""Render the main fidelity figure and Supplementary Figs. 1-2."""

from __future__ import annotations

import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome-fidelity-mpl")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm


from . import evidence as B


CURVE_SOURCE = B.FIDELITY_DATA / "glif3_fidelity_curves.npz"
CIRCUIT_DATA = B.FIDELITY_DATA / "circuits"
NETWORK_DATA = CIRCUIT_DATA / "network"
REGIME_LABELS = ("LGN", "LGN + bg.", "Elevated + bg.")
REGIME_COLORS = (B.BLUE, B.CURSOR, B.CHEN)


def load_component_sources() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    fi = pd.read_csv(B.ANALYSIS_DATA / "glif3_fi_all_types.csv")
    receptor = pd.read_csv(B.ANALYSIS_DATA / "glif3_four_receptor_all_types.csv")
    summary = json.loads(
        (B.ANALYSIS_DATA / "glif3_fidelity_summary.json").read_text(encoding="utf-8")
    )
    with np.load(CURVE_SOURCE, allow_pickle=True) as curves:
        cell_ids = np.asarray(curves["cell_ids"]).astype(str)
        currents = np.asarray(curves["currents_pA"], dtype=float)
        nest_rates = np.asarray(curves["nest_firing_rate_hz"], dtype=float)
        alpha_rates = np.asarray(curves["enactome_firing_rate_hz"], dtype=float)
    return fi, receptor, summary, cell_ids, currents, nest_rates, alpha_rates


def selected_curve_indices(
    fi: pd.DataFrame, cell_ids: np.ndarray
) -> tuple[list[int], list[str]]:
    lookup = {str(int(row.cell_id)): row for row in fi.itertuples(index=False)}
    rheobase = np.asarray([float(lookup[value].rheobase_nest_pA) for value in cell_ids])
    error = np.asarray([float(lookup[value].fi_mae_hz) for value in cell_ids])
    order = np.argsort(rheobase, kind="stable")
    requests = [
        (int(order[0]), "lowest rheobase"),
        (int(order[len(order) // 4]), "lower quartile"),
        (int(order[len(order) // 2]), "median rheobase"),
        (int(order[(3 * len(order)) // 4]), "upper quartile"),
        (int(order[-1]), "highest rheobase"),
        (int(np.argmax(error)), "largest F–I MAE"),
    ]
    chosen: list[int] = []
    labels: list[str] = []
    for requested, label in requests:
        candidate = requested
        if candidate in chosen:
            for alternative in np.argsort(error)[::-1]:
                if int(alternative) not in chosen:
                    candidate = int(alternative)
                    break
        chosen.append(candidate)
        labels.append(label)
    return chosen, labels


def main_fidelity() -> None:
    fi, receptor, summary, cell_ids, currents, nest_rates, alpha_rates = (
        load_component_sources()
    )
    multi = pd.read_csv(B.ANALYSIS_DATA / "complete_v1_multistate_fidelity_summary.csv")
    long_summary = pd.read_csv(
        B.ANALYSIS_DATA / "tracking_like_long_v1_fidelity_summary.csv"
    )
    long_temporal = pd.read_csv(
        B.ANALYSIS_DATA / "tracking_like_long_v1_temporal_counts.csv"
    )
    notebook_summary = json.loads(
        (CIRCUIT_DATA / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    medium_summary = json.loads(
        (NETWORK_DATA / "summary.json").read_text(encoding="utf-8")
    )
    with np.load(CIRCUIT_DATA / "synthetic_recurrent_trace.npz") as trace:
        small_time = np.asarray(trace["time_ms"], dtype=np.float64)
        small_nest_spikes = np.asarray(trace["nest_spikes"], dtype=np.uint8)
        small_alpha_spikes = np.asarray(trace["enactome_spikes"], dtype=np.uint8)
    with np.load(NETWORK_DATA / "trace.npz") as trace:
        medium_population_nest = np.asarray(
            trace["nest_population_counts_1ms"], dtype=np.float64
        )
        medium_population_alpha = np.asarray(
            trace["enactome_population_counts_1ms"], dtype=np.float64
        )
    with np.load(B.FIDELITY_DATA / "v1_spikes.npz") as trace:
        alpha_ids = np.asarray(trace["enactome_node_ids"], dtype=np.int64)
        alpha_times = np.asarray(trace["enactome_timestamps_ms"], dtype=np.float64)
        nest_ids = np.asarray(trace["nest_node_ids"], dtype=np.int64)
        nest_times = np.asarray(trace["nest_timestamps_ms"], dtype=np.float64)
    with np.load(B.FIDELITY_DATA / "receptor_trace.npz") as trace:
        receptor_time = np.asarray(trace["time_ms"], dtype=np.float64)
        receptor_nest_voltage = np.asarray(trace["nest_voltage_mV"], dtype=np.float64)
        receptor_alpha_voltage = np.asarray(trace["enactome_voltage_mV"], dtype=np.float64)
        receptor_nest_spikes = np.asarray(trace["nest_spike_times_ms"], dtype=np.float64)
        receptor_alpha_spikes = np.asarray(trace["enactome_spike_times_ms"], dtype=np.float64)

    median_row = int(np.argsort(np.asarray(fi["fi_mae_hz"], dtype=float))[len(fi) // 2])
    representative_cell = str(int(fi.iloc[median_row]["cell_id"]))
    curve_index = int(np.flatnonzero(cell_ids == representative_cell)[0])

    fig = plt.figure(figsize=(7.2, 6.55))
    grid = fig.add_gridspec(
        3,
        8,
        height_ratios=(0.94, 0.92, 1.22),
        left=0.065,
        right=0.99,
        bottom=0.067,
        top=0.987,
        wspace=1.08,
        hspace=0.78,
    )

    top_grid = grid[0, :].subgridspec(1, 2, wspace=0.42)

    ax = fig.add_subplot(top_grid[0, 0])
    B.panel(ax, "a", x=-0.12, y=1.03)
    ax.plot(
        currents,
        nest_rates[curve_index],
        color=B.NEST_FIDELITY,
        marker="o",
        markerfacecolor="white",
        markeredgewidth=0.65,
        markevery=5,
        label="NEST",
    )
    ax.plot(
        currents,
        alpha_rates[curve_index],
        color=B.ENACTOME,
        marker="s",
        markersize=3.0,
        markevery=5,
        label="ENACTOME",
    )
    ax.set_xlim(0, 1000)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Injected current (pA)")
    ax.set_ylabel("Firing rate (Hz)")
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=0.8,
        handlelength=1.1,
        borderaxespad=0.0,
    )
    B.clean_axis(ax, grid=True)

    d_grid = top_grid[0, 1].subgridspec(2, 1, height_ratios=(0.62, 0.38), hspace=0.08)
    ax_v = fig.add_subplot(d_grid[0])
    B.panel(ax_v, "b", x=-0.13, y=1.05)
    display_start, display_stop = 40.0, 100.0
    display = (receptor_time >= display_start) & (receptor_time <= display_stop)
    ax_v.plot(
        receptor_time[display],
        receptor_nest_voltage[display],
        color=B.NEST_FIDELITY,
        linewidth=1.15,
        label="NEST",
    )
    ax_v.plot(
        receptor_time[display],
        receptor_alpha_voltage[display],
        color=B.ENACTOME,
        linewidth=0.9,
        linestyle=(0, (2.2, 1.4)),
        label="ENACTOME",
    )
    voltage_values = np.concatenate(
        (receptor_nest_voltage[display], receptor_alpha_voltage[display])
    )
    margin = max(0.8, 0.08 * float(np.ptp(voltage_values)))
    ax_v.set_xlim(display_start, display_stop)
    ax_v.set_ylim(float(np.min(voltage_values) - margin), float(np.max(voltage_values) + margin))
    ax_v.set_xticks((40, 60, 80, 100))
    ax_v.set_xticklabels([])
    ax_v.set_ylabel("Vₘ (mV)", labelpad=2)
    ax_v.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        handlelength=1.0,
        columnspacing=0.8,
        borderaxespad=0.0,
    )
    B.clean_axis(ax_v)
    ax_s = fig.add_subplot(d_grid[1])
    for y_value, spikes, color in (
        (0.45, receptor_nest_spikes, B.NEST_FIDELITY),
        (1.45, receptor_alpha_spikes, B.ENACTOME),
    ):
        visible = spikes[(spikes >= display_start) & (spikes <= display_stop)]
        ax_s.vlines(visible, y_value - 0.30, y_value + 0.30, color=color, linewidth=0.85)
    ax_s.set_xlim(display_start, display_stop)
    ax_s.set_ylim(-0.2, 2.2)
    ax_s.set_xticks((40, 60, 80, 100))
    ax_s.set_yticks([])
    ax_s.set_xlabel("Time (ms)")
    B.clean_axis(ax_s)

    de_grid = grid[1, :].subgridspec(
        1,
        3,
        width_ratios=(1.0, 1.0, 1.0),
        wspace=0.52,
    )

    ax = fig.add_subplot(de_grid[0, 0])
    B.panel(ax, "c", x=-0.13, y=1.03)
    for neuron in range(small_nest_spikes.shape[1]):
        nest_events = small_time[small_nest_spikes[:, neuron] > 0]
        alpha_events = small_time[small_alpha_spikes[:, neuron] > 0]
        ax.scatter(
            nest_events,
            np.full(nest_events.shape, neuron - 0.14),
            marker="|",
            s=12,
            linewidths=0.85,
            color=B.NEST_FIDELITY,
        )
        ax.scatter(
            alpha_events,
            np.full(alpha_events.shape, neuron + 0.14),
            marker="|",
            s=12,
            linewidths=0.85,
            color=B.ENACTOME,
        )
    ax.set_xlim(0, 200)
    ax.set_ylim(-0.8, small_nest_spikes.shape[1] - 0.2)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron")
    ax.scatter([], [], marker="|", s=18, linewidths=0.9, color=B.NEST_FIDELITY, label="NEST")
    ax.scatter([], [], marker="|", s=18, linewidths=0.9, color=B.ENACTOME, label="ENACTOME")
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        handlelength=0.7,
        columnspacing=0.7,
        borderaxespad=0.0,
    )
    B.clean_axis(ax)

    ax = fig.add_subplot(de_grid[0, 1])
    B.panel(ax, "d", x=-0.13, y=1.03)
    medium_time = np.arange(medium_population_nest.size, dtype=float) + 0.5
    ax.plot(
        medium_time,
        medium_population_nest,
        color=B.NEST_FIDELITY,
        linewidth=1.15,
        label="NEST",
    )
    ax.plot(
        medium_time,
        medium_population_alpha,
        color=B.ENACTOME,
        linewidth=0.9,
        linestyle=(0, (2.2, 1.4)),
        label="ENACTOME",
    )
    ax.set_xlim(0, float(medium_population_nest.size))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Spikes ms⁻¹")
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=0.7,
        fontsize=5.5,
        handlelength=1.0,
        borderaxespad=0.0,
    )
    B.clean_axis(ax, grid=True)

    ax = fig.add_subplot(de_grid[0, 2])
    # Align panel e's index with the c-e row baseline.
    B.panel(ax, "e", x=0.02, y=1.03)
    exact_fi = 100.0 * float(summary["fi_exact_spike_count_fraction_all_points"])
    exact_receptor = 100.0 * float(summary["spike_count_exact_fraction"])
    multistate_count = 100.0 * float(
        np.min(1.0 - np.asarray(multi["network_spike_count_relative_error"], dtype=float))
    )
    long_neuron = float(
        np.min(np.asarray(long_summary["sample_neuron_count_correlation"], dtype=float))
    )
    long_population = float(
        np.min(np.asarray(long_summary["population_10ms_count_correlation"], dtype=float))
    )
    small_union = int(np.logical_or(small_nest_spikes > 0, small_alpha_spikes > 0).sum())
    small_matches = int(np.logical_and(small_nest_spikes > 0, small_alpha_spikes > 0).sum())
    small_exact = 100.0 * float(small_matches / small_union)
    medium_exact = 100.0 * float(medium_summary["event_jaccard"])
    labels = (
        "F–I",
        "Synaptic",
        "n = 10",
        "n = 1,000",
        "Full V1",
    )
    displays = (
        f"{exact_fi:.3f}%",
        "100%",
        f"{small_exact:.0f}%",
        f"{medium_exact:.0f}%",
        f"≥{long_population:.5f}",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Draw panel e's index at figure level because its axes are hidden.
    for artist in tuple(ax.texts):
        if artist.get_text() == "e":
            artist.remove()
    e_cell = de_grid[0, 2].get_position(fig)
    fig.text(
        e_cell.x0 - 0.072,
        e_cell.y1 + 0.006,
        "e",
        ha="left",
        va="bottom",
        fontsize=7.1,
        fontweight="bold",
        color=B.INK,
    )
    ax.text(
        0.50,
        0.895,
        "Agreement with NEST",
        color=B.INK,
        weight="semibold",
        ha="center",
        va="bottom",
        fontsize=6.2,
        clip_on=False,
    )
    row_colors = (B.BLUE, B.BLUE, B.CURSOR, B.CURSOR, B.ENACTOME)
    for index, (label, display_value, color) in enumerate(
        zip(labels, displays, row_colors)
    ):
        y = 0.75 - 0.190 * index
        ax.plot((0.04, 0.96), (y - 0.078, y - 0.078), color=B.GRID, linewidth=0.55)
        ax.scatter([0.06], [y], s=19, color=color, edgecolor="white", linewidth=0.35)
        ax.text(0.12, y, label, ha="left", va="center", color=B.INK, fontsize=5.25)
        ax.text(
            0.97,
            y,
            display_value,
            ha="right",
            va="center",
            color=B.INK,
            fontsize=5.25,
            weight="semibold",
        )
    B.write_csv(
        B.TABLES / "fidelity_summary.csv",
        [
            {"metric": label, "display": display_value, "numeric_value": value}
            for label, display_value, value in zip(
                labels,
                displays,
                (exact_fi, exact_receptor, small_exact, medium_exact, long_population),
            )
        ],
    )

    bottom_grid = grid[2, :].subgridspec(1, 2, width_ratios=(1.72, 1.0), wspace=0.72)
    g_grid = bottom_grid[0, 0].subgridspec(3, 1, height_ratios=(0.72, 0.72, 1.0), hspace=0.02)
    selected_ids = np.union1d(np.unique(alpha_ids), np.unique(nest_ids))
    selected_ids = selected_ids[
        np.linspace(0, len(selected_ids) - 1, min(65, len(selected_ids)), dtype=np.int32)
    ]
    lookup = {int(node): rank for rank, node in enumerate(selected_ids)}
    raster_axes: list[plt.Axes] = []
    for row, (ids, times, color, label) in enumerate(
        (
            (nest_ids, nest_times, B.NEST_FIDELITY, "NEST"),
            (alpha_ids, alpha_times, B.ENACTOME, "ENACTOME"),
        )
    ):
        axis = fig.add_subplot(g_grid[row])
        raster_axes.append(axis)
        mask = np.isin(ids, selected_ids)
        y = np.asarray([lookup[int(value)] for value in ids[mask]], dtype=float)
        axis.scatter(times[mask], y, marker="|", s=5.0, linewidths=0.62, color=color, alpha=0.96)
        axis.set_xlim(0, 200)
        axis.set_ylim(-2, len(selected_ids) + 1)
        axis.set_yticks([])
        axis.set_xticks([])
        axis.text(
            -0.012,
            0.50,
            label,
            transform=axis.transAxes,
            ha="right",
            va="center",
            fontsize=6.2,
            color=color,
            weight="semibold",
            clip_on=False,
        )
        for spine in axis.spines.values():
            spine.set_visible(False)
    B.panel(raster_axes[0], "f", x=-0.12, y=1.08)
    ax_h = fig.add_subplot(g_grid[2])
    bins = np.arange(0, 201, 1.0)
    centers = bins[:-1] + 0.5
    ax_h.plot(centers, np.histogram(nest_times, bins=bins)[0], color=B.NEST_FIDELITY, label="NEST")
    ax_h.plot(centers, np.histogram(alpha_times, bins=bins)[0], color=B.ENACTOME, label="ENACTOME")
    ax_h.set_xlim(0, 200)
    ax_h.set_xlabel("Time (ms)")
    ax_h.set_ylabel("Spikes ms⁻¹")
    B.clean_axis(ax_h)

    ax = fig.add_subplot(bottom_grid[0, 1])
    B.panel(ax, "g", x=-0.04, y=1.15)
    maximum_count = float(max(long_temporal["nest_spikes"].max(), long_temporal["enactome_spikes"].max()))
    ax.plot((0, maximum_count), (0, maximum_count), "--", color=B.REFERENCE, linewidth=0.9, zorder=1)
    rows: list[dict[str, object]] = []
    for input_index, (color, (seed, group)) in enumerate(
        zip((B.ENACTOME, B.BLUE, B.CURSOR), long_temporal.groupby("seed")),
        start=1,
    ):
        ax.scatter(
            group["nest_spikes"],
            group["enactome_spikes"],
            s=10,
            color=color,
            alpha=0.55,
            edgecolor="white",
            linewidth=0.20,
            label=f"Input {input_index}",
            zorder=2,
        )
        for item in group.itertuples(index=False):
            rows.append(
                {
                    "seed": int(seed),
                    "bin_start_ms": float(item.bin_start_ms),
                    "nest_spikes": int(item.nest_spikes),
                    "enactome_spikes": int(item.enactome_spikes),
                }
            )
    ax.set_xlabel("NEST spikes per 10 ms")
    ax.set_ylabel("ENACTOME spikes / 10 ms")
    ax.set_xticks((0, 300, 600, 900))
    ax.set_yticks((0, 300, 600, 900))
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        borderaxespad=0.0,
    )
    B.clean_axis(ax, grid=True)

    B.write_csv(B.TABLES / "v1_temporal_counts.csv", rows)
    B.save_png(fig, "fidelity")


def component_fidelity() -> None:
    fi, receptor, _, cell_ids, currents, nest_rates, alpha_rates = load_component_sources()
    notebook_summary = json.loads(
        (CIRCUIT_DATA / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    lgn_counts = pd.read_csv(CIRCUIT_DATA / "lgn_per_node_counts.csv")
    fi_lookup = fi.set_index(fi["cell_id"].astype(str))
    order = np.argsort(
        np.asarray([float(fi_lookup.loc[value, "rheobase_nest_pA"]) for value in cell_ids]),
        kind="stable",
    )
    selected, selection_labels = selected_curve_indices(fi, cell_ids)

    # Reserve enough vertical space for fourteen panels and their labels.
    fig = plt.figure(figsize=(7.2, 9.20))
    outer = fig.add_gridspec(
        6,
        1,
        height_ratios=(1.03, 0.88, 0.88, 0.82, 0.82, 1.02),
        left=0.072,
        right=0.988,
        bottom=0.065,
        top=0.985,
        hspace=0.90,
    )
    heatmap_grid = outer[0, 0].subgridspec(1, 2, wspace=0.34)
    curve_grid_top = outer[1, 0].subgridspec(1, 3, wspace=0.48)
    curve_grid_bottom = outer[2, 0].subgridspec(1, 3, wspace=0.48)
    summary_grid = outer[3:5, 0].subgridspec(2, 2, wspace=0.42, hspace=1.08)
    lgn_grid = outer[5, 0].subgridspec(1, 2, wspace=0.40)

    ax = fig.add_subplot(heatmap_grid[0, 0])
    # Keep the panel label clear of the long vertical cell-type label.
    B.panel(ax, "a", x=-0.12, y=1.12)
    im = ax.imshow(
        nest_rates[order],
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=(currents[0], currents[-1], 1, len(cell_ids)),
        cmap="viridis",
    )
    ax.set_xlabel("Injected current (pA)")
    ax.set_ylabel("")
    ax.set_yticks((1, 56, 111))
    colorbar = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.055)
    colorbar.set_label("NEST rate (Hz)", fontsize=6.1)
    colorbar.ax.tick_params(labelsize=5.8)
    B.clean_axis(ax)

    ax = fig.add_subplot(heatmap_grid[0, 1])
    B.panel(ax, "b", x=-0.12, y=1.12)
    absolute_error = np.maximum(np.abs(alpha_rates - nest_rates), 1.0e-6)
    im = ax.imshow(
        absolute_error[order],
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=(currents[0], currents[-1], 1, len(cell_ids)),
        cmap="magma",
        norm=LogNorm(vmin=1.0e-6, vmax=max(1.0, float(np.max(absolute_error)))),
    )
    ax.set_xlabel("Injected current (pA)")
    ax.set_yticks((1, 56, 111))
    ax.set_yticklabels([])
    ax.set_yticks((1, 56, 111))
    colorbar = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.055)
    colorbar.set_label("|Rate error| (Hz)", fontsize=6.1)
    colorbar.ax.tick_params(labelsize=5.8)
    B.clean_axis(ax)

    curve_slots = (
        curve_grid_top[0, 0],
        curve_grid_top[0, 1],
        curve_grid_top[0, 2],
        curve_grid_bottom[0, 0],
        curve_grid_bottom[0, 1],
        curve_grid_bottom[0, 2],
    )
    source_rows: list[dict[str, object]] = []
    for panel_label, slot, curve_index, selection in zip(
        ("c", "d", "e", "f", "g", "h"),
        curve_slots,
        selected,
        selection_labels,
    ):
        ax = fig.add_subplot(slot)
        B.panel(ax, panel_label, x=-0.16, y=1.12)
        ax.plot(currents, nest_rates[curve_index], color=B.NEST_FIDELITY, marker="o", markerfacecolor="white", markeredgewidth=0.55, markevery=5, label="NEST")
        ax.plot(currents, alpha_rates[curve_index], color=B.ENACTOME, marker="s", markersize=2.8, markevery=5, label="ENACTOME")
        ax.set_xlim(0, 1000)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Injected current (pA)")
        if panel_label in {"c", "f"}:
            ax.set_ylabel("Firing rate (Hz)")
        cell_id = str(cell_ids[curve_index])
        row = fi_lookup.loc[cell_id]
        if panel_label == "c":
            ax.legend(
                frameon=False,
                loc="lower left",
                bbox_to_anchor=(0.0, 1.01),
                ncol=2,
                fontsize=5.6,
                handlelength=1.0,
                columnspacing=0.7,
                borderaxespad=0.0,
            )
        B.clean_axis(ax, grid=True)
        for current, nest_rate, alpha_rate in zip(currents, nest_rates[curve_index], alpha_rates[curve_index]):
            source_rows.append(
                {
                    "cell_id": cell_id,
                    "selection": selection,
                    "current_pA": float(current),
                    "nest_rate_hz": float(nest_rate),
                    "enactome_rate_hz": float(alpha_rate),
                }
            )

    ax = fig.add_subplot(summary_grid[0, 0])
    B.panel(ax, "i", x=-0.08, y=1.03)
    exact = 100.0 * np.asarray(fi["exact_spike_count_fraction"], dtype=float)
    ax.hist(exact, bins=np.linspace(94, 100.2, 14), color=B.ENACTOME, alpha=0.82)
    ax.set_xlabel("Exact current-step counts (%)")
    ax.set_ylabel("Cell types")
    B.clean_axis(ax, grid=True)

    ax = fig.add_subplot(lgn_grid[0, 0])
    B.panel(ax, "m", x=-0.02, y=1.03)
    lgn_limit = float(max(lgn_counts["reference_spikes"].max(), lgn_counts["enactome_spikes"].max()))
    ax.scatter(
        lgn_counts["reference_spikes"],
        lgn_counts["enactome_spikes"],
        s=7,
        color=B.CURSOR,
        alpha=0.16,
        edgecolor="white",
        linewidth=0.15,
    )
    ax.plot((0, lgn_limit), (0, lgn_limit), "--", color=B.REFERENCE, linewidth=0.9)
    ax.set_xlim(0, lgn_limit * 1.04)
    ax.set_ylim(0, lgn_limit * 1.04)
    ax.set_xlabel("NEST LGN events per cell")
    ax.set_ylabel("ENACTOME events")
    B.clean_axis(ax, grid=True)

    ax = fig.add_subplot(lgn_grid[0, 1])
    B.panel(ax, "n", x=-0.08, y=1.03)
    count_bins = np.arange(-0.5, max(5.5, lgn_limit + 1.5), 1.0)
    ax.hist(
        lgn_counts["reference_spikes"],
        bins=count_bins,
        histtype="step",
        linewidth=1.25,
        color=B.NEST_FIDELITY,
        label="NEST",
    )
    ax.hist(
        lgn_counts["enactome_spikes"],
        bins=count_bins,
        histtype="step",
        linewidth=0.95,
        linestyle=(0, (2.2, 1.4)),
        color=B.ENACTOME,
        label="ENACTOME",
    )
    ax.set_yscale("log")
    ax.set_xlabel("LGN events per active cell")
    ax.set_ylabel("Cells")
    ax.legend(frameon=False, loc="upper right", fontsize=5.5, handlelength=1.0)
    B.clean_axis(ax, grid=True)

    ax = fig.add_subplot(summary_grid[0, 1])
    B.panel(ax, "j", x=-0.08, y=1.03)
    voltage = 1000.0 * np.sort(np.asarray(receptor["voltage_rmse_mV"], dtype=float))
    ax.plot(np.arange(1, len(voltage) + 1), voltage, color=B.BLUE)
    ax.scatter(np.arange(1, len(voltage) + 1), voltage, s=7, color=B.BLUE, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xlabel("Cell type (sorted)")
    ax.set_ylabel("Vₘ RMSE (µV)")
    B.clean_axis(ax, grid=True)

    ax = fig.add_subplot(summary_grid[1, 0])
    B.panel(ax, "k", x=-0.08, y=1.03)
    limit = float(max(fi["rheobase_nest_pA"].max(), fi["rheobase_enactome_pA"].max()))
    ax.scatter(
        fi["rheobase_nest_pA"],
        fi["rheobase_enactome_pA"],
        s=11,
        color=B.BLUE,
        alpha=0.68,
        edgecolor="white",
        linewidth=0.22,
    )
    ax.plot((0, limit), (0, limit), "--", color=B.REFERENCE, linewidth=0.9)
    ax.set_xlabel("NEST rheobase (pA)")
    ax.set_ylabel("ENACTOME", labelpad=1)
    B.clean_axis(ax, grid=True)

    ax = fig.add_subplot(summary_grid[1, 1])
    B.panel(ax, "l", x=-0.08, y=1.03)
    maximum = int(max(receptor["nest_output_spike_count"].max(), receptor["enactome_output_spike_count"].max()))
    ax.scatter(receptor["nest_output_spike_count"], receptor["enactome_output_spike_count"], s=12, color=B.BLUE, alpha=0.68, edgecolor="white", linewidth=0.25)
    ax.plot((0, maximum), (0, maximum), "--", color=B.REFERENCE, linewidth=0.9)
    ax.set_xlabel("NEST output spikes")
    ax.set_ylabel("ENACTOME")
    B.clean_axis(ax, grid=True)

    B.write_csv(B.TABLES / "fi_curves.csv", source_rows)
    B.save_png(fig, "cell_fidelity")


def network_fidelity() -> None:
    multi = pd.read_csv(B.ANALYSIS_DATA / "complete_v1_multistate_fidelity_summary.csv")
    multi_groups = pd.read_csv(B.ANALYSIS_DATA / "complete_v1_multistate_group_rates.csv")
    long = pd.read_csv(B.ANALYSIS_DATA / "tracking_like_long_v1_fidelity_summary.csv")
    long_temporal = pd.read_csv(B.ANALYSIS_DATA / "tracking_like_long_v1_temporal_counts.csv")
    long_groups = pd.read_csv(B.ANALYSIS_DATA / "tracking_like_long_v1_group_rates.csv")
    x = np.arange(len(multi))
    notebook_summary = json.loads(
        (CIRCUIT_DATA / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    medium_summary = json.loads(
        (NETWORK_DATA / "summary.json").read_text(encoding="utf-8")
    )
    recurrent = pd.read_csv(CIRCUIT_DATA / "synthetic_recurrent_per_neuron.csv")
    virtual = pd.read_csv(CIRCUIT_DATA / "virtual_source_timing.csv")
    medium_counts = pd.read_csv(NETWORK_DATA / "per_neuron_counts.csv")
    medium_voltage = pd.read_csv(NETWORK_DATA / "voltage_sample.csv")
    with np.load(CIRCUIT_DATA / "synthetic_recurrent_trace.npz") as trace:
        recurrent_time = np.asarray(trace["time_ms"], dtype=np.float64)
        recurrent_nest_voltage = np.asarray(trace["nest_voltage_mV"], dtype=np.float64)
        recurrent_alpha_voltage = np.asarray(trace["enactome_voltage_mV"], dtype=np.float64)
        recurrent_nest_spikes = np.asarray(trace["nest_spikes"], dtype=np.uint8)
        recurrent_alpha_spikes = np.asarray(trace["enactome_spikes"], dtype=np.uint8)
    with np.load(NETWORK_DATA / "trace.npz") as trace:
        medium_time = np.asarray(trace["time_ms"], dtype=np.float64)
        medium_sample_indices = np.asarray(trace["sample_indices"], dtype=np.int64)
        medium_nest_voltage = np.asarray(trace["nest_voltage_mV"], dtype=np.float64)
        medium_alpha_voltage = np.asarray(trace["enactome_voltage_mV"], dtype=np.float64)
        medium_nest_spikes = np.asarray(trace["nest_spikes"], dtype=np.uint8)
        medium_alpha_spikes = np.asarray(trace["enactome_spikes"], dtype=np.uint8)
        medium_population_nest = np.asarray(trace["nest_population_counts_1ms"], dtype=float)
        medium_population_alpha = np.asarray(trace["enactome_population_counts_1ms"], dtype=float)

    # Separate sixteen panels across six rows at the displayed A4 width.
    fig = plt.figure(figsize=(7.2, 9.75), layout=None)
    outer = fig.add_gridspec(
        6,
        1,
        height_ratios=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        left=0.075,
        right=0.99,
        bottom=0.065,
        top=0.98,
        hspace=0.96,
    )
    axes: list[plt.Axes] = []
    for row in range(4):
        # Reserve space for the trace legend and logarithmic y-axis labels.
        row_grid = outer[row, 0].subgridspec(
            1, 3, wspace=0.78 if row == 0 else 0.58
        )
        axes.extend(fig.add_subplot(row_grid[0, column]) for column in range(3))
    for row in range(4, 6):
        row_grid = outer[row, 0].subgridspec(1, 2, wspace=0.40)
        axes.extend(fig.add_subplot(row_grid[0, column]) for column in range(2))

    # Small deterministic recurrent network (n=10).
    ax = axes[0]
    B.panel(ax, "a")
    active = np.flatnonzero(recurrent_nest_spikes.sum(axis=0) > 0)
    representative = int(active[np.argmax(recurrent_nest_spikes[:, active].sum(axis=0))])
    ax.plot(
        recurrent_time,
        recurrent_nest_voltage[:, representative],
        color=B.NEST_FIDELITY,
        linewidth=1.1,
        label="NEST",
    )
    ax.plot(
        recurrent_time,
        recurrent_alpha_voltage[:, representative],
        color=B.ENACTOME,
        linewidth=0.85,
        linestyle=(0, (2.2, 1.4)),
        label="ENACTOME",
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Vₘ (mV)")
    # Place the legend above the voltage peaks.
    ax.set_ylim(-86.0, -20.0)
    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=1,
        fontsize=5.5,
        handlelength=1.0,
        labelspacing=0.20,
        borderaxespad=0.25,
    )
    B.clean_axis(ax)

    ax = axes[1]
    B.panel(ax, "b")
    ordered_rmse = np.sort(np.asarray(recurrent["voltage_rmse_uV"], dtype=float))
    ax.plot(np.arange(1, len(ordered_rmse) + 1), ordered_rmse, "o-", color=B.BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("Neuron (sorted)")
    ax.set_ylabel("RMSE (µV)")
    B.clean_axis(ax, grid=True)

    ax = axes[2]
    B.panel(ax, "c")
    for neuron in range(recurrent_nest_spikes.shape[1]):
        nest_events = recurrent_time[recurrent_nest_spikes[:, neuron] > 0]
        alpha_events = recurrent_time[recurrent_alpha_spikes[:, neuron] > 0]
        ax.scatter(
            nest_events,
            np.full(nest_events.shape, neuron - 0.13),
            marker="|",
            s=11,
            linewidths=0.8,
            color=B.NEST_FIDELITY,
        )
        ax.scatter(
            alpha_events,
            np.full(alpha_events.shape, neuron + 0.13),
            marker="|",
            s=11,
            linewidths=0.8,
            color=B.ENACTOME,
        )
    ax.set_xlim(0, 200)
    ax.set_ylim(-0.7, recurrent_nest_spikes.shape[1] - 0.3)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron")
    B.clean_axis(ax)

    ax = axes[3]
    B.panel(ax, "d")
    for precise, group in virtual.groupby("precise_times", sort=False):
        ax.scatter(
            group["requested_time_ms"],
            group["observed_delivery_time_ms"],
            s=22,
            color=B.ENACTOME if bool(precise) else B.CURSOR,
            edgecolor="white",
            linewidth=0.35,
            label="on-grid" if bool(precise) else "quantized",
        )
    limit = float(max(virtual["requested_time_ms"].max(), virtual["observed_delivery_time_ms"].max()))
    ax.plot((0, limit), (0, limit), "--", color=B.REFERENCE, linewidth=0.9)
    ax.set_xlabel("Requested time (ms)")
    ax.set_ylabel("Delivered time (ms)")
    ax.legend(frameon=False, loc="upper left", fontsize=5.4, handlelength=0.8)
    B.clean_axis(ax, grid=True)

    # Medium deterministic recurrent network with configured virtual nodes (n=1,000).
    ax = axes[4]
    # Anchor panel e's index within its GridSpec cell.
    panel_position = ax.get_position()
    fig.text(
        panel_position.x0 - 0.098,
        panel_position.y1 + 0.004,
        "e",
        ha="left",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=B.INK,
    )
    medium_bin_time = np.arange(medium_population_nest.size, dtype=float) + 0.5
    ax.plot(medium_bin_time, medium_population_nest, color=B.NEST_FIDELITY, linewidth=1.05, label="NEST")
    ax.plot(medium_bin_time, medium_population_alpha, color=B.ENACTOME, linewidth=0.82, linestyle=(0, (2.2, 1.4)), label="ENACTOME")
    ax.set_xlim(0, medium_population_nest.size)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Spikes ms⁻¹")
    ax.legend(
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        fontsize=5.3,
        handlelength=0.9,
        borderaxespad=0.0,
    )
    B.clean_axis(ax, grid=True)

    ax = axes[5]
    B.panel(ax, "f")
    paired_counts = medium_counts.groupby(["nest_spike_count", "enactome_spike_count"]).size().reset_index(name="neurons")
    limit = int(max(medium_counts["nest_spike_count"].max(), medium_counts["enactome_spike_count"].max()))
    ax.plot((-0.2, limit + 0.2), (-0.2, limit + 0.2), "--", color=B.REFERENCE, linewidth=0.9, zorder=1)
    ax.scatter(
        paired_counts["nest_spike_count"],
        paired_counts["enactome_spike_count"],
        s=12 + 1.7 * np.sqrt(paired_counts["neurons"]),
        color=B.ENACTOME,
        alpha=0.75,
        edgecolor="white",
        linewidth=0.3,
        zorder=2,
    )
    ax.set_xlim(-0.2, limit + 0.2)
    ax.set_ylim(-0.2, limit + 0.2)
    ax.set_xlabel("NEST spikes per neuron")
    ax.set_ylabel("ENACTOME")
    B.clean_axis(ax, grid=True)

    ax = axes[6]
    B.panel(ax, "g")
    ordered_medium_rmse = np.sort(np.asarray(medium_voltage["voltage_rmse_uV"], dtype=float))
    ax.plot(np.arange(1, ordered_medium_rmse.size + 1), ordered_medium_rmse, color=B.BLUE, linewidth=1.0)
    ax.scatter(np.arange(1, ordered_medium_rmse.size + 1), ordered_medium_rmse, s=5, color=B.BLUE, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xlabel("Neuron (sorted)")
    ax.set_ylabel("RMSE (µV)")
    B.clean_axis(ax, grid=True)

    ax = axes[7]
    panel_position = ax.get_position()
    fig.text(
        panel_position.x0 - 0.098,
        panel_position.y1 + 0.004,
        "h",
        ha="left",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=B.INK,
    )
    active_medium = np.flatnonzero(medium_nest_spikes.sum(axis=0) > 0)
    selected_medium = active_medium[np.linspace(0, active_medium.size - 1, min(45, active_medium.size), dtype=int)]
    rank = {int(neuron): index for index, neuron in enumerate(selected_medium)}
    for neuron in selected_medium:
        nest_events = medium_time[medium_nest_spikes[:, neuron] > 0]
        alpha_events = medium_time[medium_alpha_spikes[:, neuron] > 0]
        y = rank[int(neuron)]
        ax.scatter(nest_events, np.full(nest_events.shape, y - 0.14), marker="|", s=8, linewidths=0.65, color=B.NEST_FIDELITY)
        ax.scatter(alpha_events, np.full(alpha_events.shape, y + 0.14), marker="|", s=8, linewidths=0.65, color=B.ENACTOME)
    ax.set_xlim(0, float(medium_time[-1] + 0.1))
    ax.set_ylim(-1, len(selected_medium))
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron")
    B.clean_axis(ax)

    # Complete Allen V1 (n=230,924), three 200-ms activity regimes.
    ax = axes[8]
    B.panel(ax, "i")
    difference = np.asarray(multi["enactome_network_spikes"] - multi["nest_network_spikes"], dtype=float)
    ax.bar(x, difference, color=REGIME_COLORS)
    ax.axhline(0.0, color=B.INK, linewidth=0.8)
    ax.set_xticks(x, REGIME_LABELS, rotation=22, ha="right")
    ax.set_ylabel("Δ spikes")
    ax.set_ylim(min(-1.35, float(np.min(difference) - 0.25)), max(0.35, float(np.max(difference) + 0.25)))
    B.clean_axis(ax, grid=True)

    ax = axes[9]
    B.panel(ax, "j")
    ax.plot(x, multi["sample_neuron_count_correlation"], "o-", color=B.ENACTOME, label="Neuron counts")
    ax.plot(x, multi["population_10ms_histogram_correlation"], "s-", color=B.CURSOR, label="10-ms population")
    ax.set_xticks(x, REGIME_LABELS, rotation=22, ha="right")
    ax.set_ylim(0.6, 1.01)
    ax.set_yticks((0.6, 0.8, 1.0))
    ax.set_ylabel("Correlation")
    ax.legend(frameon=False, loc="lower left", fontsize=5.3, handlelength=0.9)
    B.clean_axis(ax, grid=True)

    ax = axes[10]
    panel_position = ax.get_position()
    fig.text(
        panel_position.x0 - 0.098,
        panel_position.y1 + 0.004,
        "k",
        ha="left",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=B.INK,
    )
    windows = np.asarray((20, 50, 200), dtype=float)
    for color, (_, row), label in zip(REGIME_COLORS, multi.iterrows(), REGIME_LABELS):
        ax.plot(windows, (row["jaccard_20ms"], row["jaccard_50ms"], row["jaccard_200ms"]), "o-", color=color, label=label)
    ax.set_xscale("log")
    ax.set_xticks(windows, ("20", "50", "200"))
    ax.set_ylim(0.6, 1.01)
    ax.set_yticks((0.6, 0.8, 1.0))
    ax.set_xlabel("Coincidence window (ms)")
    ax.set_ylabel("Event Jaccard")
    ax.legend(frameon=False, loc="lower left", fontsize=5.0, handlelength=0.8)
    B.clean_axis(ax, grid=True)

    ax = axes[11]
    B.panel(ax, "l")
    limit = float(max(multi_groups["nest_sample_rate_hz"].max(), multi_groups["enactome_sample_rate_hz"].max()))
    ax.plot((0, limit), (0, limit), "--", color=B.REFERENCE, linewidth=0.9, zorder=1)
    for color, (regime, group) in zip(REGIME_COLORS, multi_groups.groupby("regime", sort=False)):
        ax.scatter(group["nest_sample_rate_hz"], group["enactome_sample_rate_hz"], s=13, color=color, alpha=0.72, edgecolor="white", linewidth=0.25, label=regime)
    ax.set_xlabel("NEST group rate (Hz)")
    ax.set_ylabel("ENACTOME rate")
    B.clean_axis(ax, grid=True)

    # Complete Allen V1, three prespecified 1-s inputs.
    input_x = np.arange(len(long))
    input_labels = tuple(f"Input {index + 1}" for index in range(len(long)))
    ax = axes[12]
    B.panel(ax, "m")
    relative_error = 100.0 * np.asarray(long["network_spike_relative_error"], dtype=float)
    ax.scatter(input_x, relative_error, s=28, color=B.ENACTOME, edgecolor="white", linewidth=0.4)
    ax.set_xticks(input_x, input_labels, rotation=18, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("Count error (%)")
    ax.set_ylim(0, max(0.07, float(np.max(relative_error) * 1.25)))
    B.clean_axis(ax, grid=True)

    ax = axes[13]
    B.panel(ax, "n")
    ax.plot(input_x, long["sample_neuron_count_correlation"], "o-", color=B.ENACTOME, label="Neuron counts")
    ax.plot(input_x, long["population_10ms_count_correlation"], "s-", color=B.CURSOR, label="10-ms population")
    ax.set_xticks(input_x, input_labels, rotation=18, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("Correlation")
    ax.set_ylim(0.6, 1.01)
    ax.set_yticks((0.6, 0.8, 1.0))
    ax.legend(frameon=False, loc="lower left", fontsize=5.3, handlelength=0.9)
    B.clean_axis(ax, grid=True)

    ax = axes[14]
    B.panel(ax, "o", x=-0.08)
    for input_index, (color, (_, group)) in enumerate(
        zip((B.ENACTOME, B.BLUE, B.CURSOR), long_temporal.groupby("seed")),
        start=1,
    ):
        residual = np.asarray(group["enactome_spikes"] - group["nest_spikes"], dtype=float)
        ax.plot(group["bin_start_ms"], residual, color=color, linewidth=0.9, label=f"Input {input_index}")
    ax.axhline(0.0, color=B.INK, linewidth=0.75)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("10-ms residual")
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        fontsize=5.2,
        handlelength=0.9,
        borderaxespad=0.0,
    )
    B.clean_axis(ax, grid=True)

    ax = axes[15]
    B.panel(ax, "p")
    limit = float(max(long_groups["nest_rate_hz"].max(), long_groups["enactome_rate_hz"].max()))
    ax.plot((0, limit), (0, limit), "--", color=B.REFERENCE, linewidth=0.9, zorder=1)
    for input_index, (color, (_, group)) in enumerate(
        zip((B.ENACTOME, B.BLUE, B.CURSOR), long_groups.groupby("seed")),
        start=1,
    ):
        ax.scatter(group["nest_rate_hz"], group["enactome_rate_hz"], s=14, color=color, alpha=0.72, edgecolor="white", linewidth=0.25, label=f"Input {input_index}")
    ax.set_xlabel("NEST group rate (Hz)")
    ax.set_ylabel("ENACTOME rate")
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        fontsize=5.2,
        handlelength=0.8,
        borderaxespad=0.0,
    )
    B.clean_axis(ax, grid=True)

    for figure_axis in fig.axes:
        for text_artist in figure_axis.texts:
            if text_artist.get_text() in tuple("abcdefghijklmnop"):
                text_artist.set_y(1.14)

    B.save_png(fig, "circuit_fidelity")


def main() -> None:
    B.set_style()
    main_fidelity()
    component_fidelity()
    network_fidelity()
