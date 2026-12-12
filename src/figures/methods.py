"""Render the execution figure and CartPole supplement from measured source tables."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome-event-sparse-figure-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from . import evidence as base


PACKAGE = base.PACKAGE
MAIN = base.FIGURES
SUPP = base.SUPPLEMENTARY_FIGURES
CARTPOLE = base.PAPER_DATA / "cartpole"


def _mechanism_heading(ax: plt.Axes, label: str) -> None:
    base.panel(ax, label, x=-0.16, y=1.06)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def _sparse_grid(
    ax: plt.Axes,
    left: float,
    bottom: float,
    width: float,
    height: float,
    points: tuple[tuple[int, int, str], ...],
    *,
    rows: int = 5,
    cols: int = 5,
) -> None:
    ax.add_patch(Rectangle((left, bottom), width, height, facecolor="white", edgecolor=base.GRID, linewidth=0.75))
    for index in range(1, cols):
        x = left + width * index / cols
        ax.plot((x, x), (bottom, bottom + height), color=base.GRID, linewidth=0.45)
    for index in range(1, rows):
        y = bottom + height * index / rows
        ax.plot((left, left + width), (y, y), color=base.GRID, linewidth=0.45)
    for row, col, color in points:
        x = left + width * (col + 0.5) / cols
        y = bottom + height * (rows - row - 0.5) / rows
        ax.add_patch(Circle((x, y), min(width / cols, height / rows) * 0.17, facecolor=color, edgecolor="none"))


def _fused_csr_panel(ax: plt.Axes) -> None:
    _mechanism_heading(ax, "a")
    # Place the first panel's index in the outer margin.
    for text_artist in ax.texts:
        if text_artist.get_text() == "a":
            text_artist.set_x(-0.18)
    colors = (base.TARGET, base.ENACTOME, base.GREEN)
    point_sets = (
        ((0, 1, colors[0]), (2, 3, colors[0]), (4, 0, colors[0])),
        ((1, 0, colors[1]), (2, 2, colors[1]), (4, 4, colors[1])),
        ((0, 3, colors[2]), (3, 1, colors[2]), (4, 3, colors[2])),
    )
    # Centre the schematic within the panel.
    for index, points in enumerate(point_sets):
        _sparse_grid(ax, 0.005 + 0.050 * index, 0.67 - 0.145 * index, 0.25, 0.19, points)
    ax.text(0.17, 0.23, "separate\nCSR planes", ha="center", va="center", color=base.MUTED, fontsize=5.5)
    ax.add_patch(FancyArrowPatch((0.36, 0.55), (0.52, 0.55), arrowstyle="-|>", mutation_scale=8, color=base.INK, linewidth=0.9))
    fused_points = (
        (0, 0, colors[0]), (0, 3, colors[2]), (1, 1, colors[1]),
        (2, 3, colors[0]), (3, 1, colors[2]), (4, 0, colors[0]),
        (4, 3, colors[2]), (4, 4, colors[1]),
    )
    _sparse_grid(ax, 0.56, 0.40, 0.36, 0.38, fused_points)
    ax.text(0.74, 0.23, "fused\nCSR", ha="center", va="center", color=base.INK, fontsize=5.5)


def _delay_ring_panel(ax: plt.Axes) -> None:
    _mechanism_heading(ax, "b")
    # Use physical coordinates to keep circles round.
    ax.set_aspect("equal", adjustable="box", anchor="C")
    center = np.asarray((0.50, 0.51))
    outer, inner = 0.34, 0.19
    ax.add_patch(Circle(center, outer, facecolor="#FAFBFB", edgecolor=base.INK, linewidth=0.9))
    ax.add_patch(Circle(center, inner, facecolor="white", edgecolor=base.INK, linewidth=0.9))
    # Centre the current slot on the 12-o'clock direction.
    angles = np.linspace(0, 2 * np.pi, 9) + np.pi / 8
    for angle in angles[:-1]:
        start = center + inner * np.asarray((np.cos(angle), np.sin(angle)))
        end = center + outer * np.asarray((np.cos(angle), np.sin(angle)))
        ax.plot((start[0], end[0]), (start[1], end[1]), color=base.GRID, linewidth=0.75)
    current_angle = np.pi / 2
    pointer = center + (outer + 0.035) * np.asarray((np.cos(current_angle), np.sin(current_angle)))
    ax.add_patch(FancyArrowPatch((pointer[0], 0.94), (pointer[0], pointer[1]), arrowstyle="-|>", mutation_scale=8, color=base.ENACTOME, linewidth=1.0))
    ax.text(0.50, 0.94, "current slot", ha="center", va="bottom", color=base.ENACTOME, fontsize=5.5)
    write_angle = -0.30
    write_point = center + 0.265 * np.asarray((np.cos(write_angle), np.sin(write_angle)))
    ax.scatter([write_point[0]], [write_point[1]], s=26, color=base.TARGET, edgecolor="white", linewidth=0.45, zorder=4)
    ax.add_patch(FancyArrowPatch((0.92, 0.24), (write_point[0] + 0.02, write_point[1]), arrowstyle="-|>", mutation_scale=8, color=base.TARGET, linewidth=0.9))
    ax.text(0.75, 0.09, "write at\nt + delay", ha="center", va="center", color=base.TARGET, fontsize=5.5)
    # Follow the counter-clockwise tangent at the arc endpoint.
    ax.add_patch(Arc(center, 0.78, 0.78, theta1=-45, theta2=45, color=base.ENACTOME, linewidth=1.0))
    ax.add_patch(FancyArrowPatch((0.805, 0.755), (0.776, 0.786), arrowstyle="-|>", mutation_scale=7, color=base.ENACTOME, linewidth=0.9))


def _active_event_panel(ax: plt.Axes) -> None:
    _mechanism_heading(ax, "c")
    spike_x = np.asarray([0.025, 0.050, 0.075, 0.100, 0.125])
    for index, x in enumerate(spike_x):
        if index in (0, 3):
            ax.vlines(x, 0.58, 0.78, color=base.ENACTOME, linewidth=1.8)
        else:
            ax.vlines(x, 0.62, 0.69, color=base.GRID, linewidth=1.0)
    ax.text(0.075, 0.48, "spikes", ha="center", color=base.MUTED, fontsize=5.3)

    compact = FancyBboxPatch(
        (0.205, 0.55),
        0.30,
        0.25,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor="#F7F5FC",
        edgecolor=base.ENACTOME,
        linewidth=0.9,
    )
    ax.add_patch(compact)
    ax.text(0.355, 0.675, "compact\nindices", ha="center", va="center", fontsize=4.9, fontweight="normal", color=base.INK, linespacing=0.95)
    ax.add_patch(FancyArrowPatch((0.135, 0.675), (0.205, 0.675), arrowstyle="-|>", mutation_scale=8, color=base.INK, linewidth=0.9))

    reached = FancyBboxPatch(
        (0.675, 0.55),
        0.30,
        0.25,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor="#F2F8F8",
        edgecolor=base.NEST_FIDELITY,
        linewidth=0.9,
    )
    ax.add_patch(reached)
    ax.text(0.825, 0.675, "active\nCSR rows", ha="center", va="center", fontsize=4.9, fontweight="normal", color=base.INK, linespacing=0.95)
    ax.add_patch(FancyArrowPatch((0.505, 0.675), (0.675, 0.675), arrowstyle="-|>", mutation_scale=8, color=base.INK, linewidth=0.9))

    ax.add_patch(FancyArrowPatch(
        (0.84, 0.54), (0.35, 0.50),
        connectionstyle="arc3,rad=-0.42",
        arrowstyle="-|>", mutation_scale=8,
        color=base.ENACTOME, linewidth=1.0,
    ))
    ax.text(
        0.59,
        0.20,
        "active-value gradients",
        ha="center",
        va="center",
        fontsize=5.8,
        color=base.ENACTOME,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
    )


def _derivative_panel(ax: plt.Axes) -> None:
    base.panel(ax, "d")
    frame = pd.read_csv(base.ANALYSIS_DATA / "active_event_sparse_gradient_contract_cases.csv")
    recurrent = frame[frame["audit"] == "recurrent_glif3"].copy()
    recurrent = recurrent.sort_values("window_steps")
    x = recurrent["window_steps"].to_numpy(dtype=float)
    y = recurrent["weight_cosine_similarity"].to_numpy(dtype=float)
    ax.plot(x, y, "o-", color=base.ENACTOME)
    ax.set_xlabel("Recurrent window (ms)")
    ax.set_ylabel("Gradient cosine similarity")
    ax.set_xticks((4, 8, 12, 16))
    # Pad the first and last measurement columns within the panel.
    ax.set_xlim(2.0, 18.0)
    ax.set_ylim(0.60, 1.01)
    ax.set_yticks((0.6, 0.8, 1.0))
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    base.clean_axis(ax, grid=True)


def _cartpole_schematic(ax: plt.Axes) -> None:
    base.panel(ax, "e")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    track_y = 0.34
    cart_left, cart_bottom, cart_width, cart_height = 0.08, 0.39, 0.25, 0.12
    pivot = (cart_left + cart_width / 2, cart_bottom + cart_height)
    pole_tip = (pivot[0] + 0.12, 0.83)
    ax.plot((0.03, 0.49), (track_y, track_y), color=base.INK, linewidth=1.1)
    ax.add_patch(Rectangle((cart_left, cart_bottom), cart_width, cart_height, facecolor=base.INK, edgecolor="#11181C", linewidth=0.7))
    for wheel_x in (cart_left + 0.06, cart_left + cart_width - 0.06):
        ax.add_patch(Circle((wheel_x, cart_bottom - 0.015), 0.033, facecolor="#BFC7CB", edgecolor=base.INK, linewidth=0.65))
    ax.plot((pivot[0], pole_tip[0]), (pivot[1], pole_tip[1]), color="#D9A66F", linewidth=5.7, solid_capstyle="round")
    ax.plot((pivot[0], pole_tip[0]), (pivot[1], pole_tip[1]), color="#8C5A2B", linewidth=0.8)
    ax.add_patch(Circle(pivot, 0.017, facecolor="white", edgecolor=base.INK, linewidth=0.7))
    ax.plot((pivot[0], pivot[0]), (pivot[1] + 0.015, 0.84), color=base.MUTED, linewidth=0.75, linestyle=(0, (2.0, 1.5)))
    ax.add_patch(Arc(pivot, 0.18, 0.21, theta1=74, theta2=90, color=base.MUTED, linewidth=0.90))
    ax.text(pivot[0] + 0.020, pivot[1] + 0.125, "θ", color=base.MUTED, fontsize=6.0, ha="center", va="bottom")
    ax.add_patch(FancyArrowPatch((0.015, 0.47), (cart_left - 0.004, 0.47), arrowstyle="-|>", mutation_scale=8, color=base.TARGET, linewidth=0.9))
    ax.text(0.050, 0.525, "pulse", color=base.TARGET, fontsize=5.0, ha="center", va="bottom")
    controller = FancyBboxPatch((0.60, 0.49), 0.36, 0.23, boxstyle="round,pad=0.012,rounding_size=0.02", facecolor="#F7F5FC", edgecolor=base.ENACTOME, linewidth=0.9)
    ax.add_patch(controller)
    ax.text(0.78, 0.605, "GLIF3\ncontroller", ha="center", va="center", fontsize=5.2, fontweight="normal", color=base.INK)
    ax.add_patch(FancyArrowPatch((0.43, 0.68), (0.60, 0.68), arrowstyle="-|>", mutation_scale=8, color=base.INK, linewidth=0.9))
    ax.text(0.52, 0.75, "state", color=base.INK, fontsize=5.2, ha="center")
    ax.add_patch(FancyArrowPatch((0.78, 0.49), (cart_left + cart_width + 0.01, 0.43), connectionstyle="arc3,rad=-0.18", arrowstyle="-|>", mutation_scale=8, color=base.CURSOR, linewidth=0.9))
    ax.text(0.57, 0.27, "force", color=base.CURSOR, fontsize=5.2, ha="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})


def _cartpole_endpoint(ax: plt.Axes) -> None:
    base.panel(ax, "f")
    nominal = pd.read_csv(CARTPOLE / "nominal_metrics_by_seed.csv")
    conditions = ("frozen", "stop_gradient", "full")
    labels = ("Untrained", "Readout only", "Recurrent")
    colors = (base.REFERENCE, base.SHUFFLE, base.ENACTOME)
    positions = np.asarray((0.16, 1.0, 1.84))
    for index, (condition, color) in enumerate(zip(conditions, colors)):
        values = nominal[nominal["condition"] == condition]["mean_task_cost"].to_numpy(dtype=float)
        position = positions[index]
        ax.scatter(position + np.linspace(-0.055, 0.055, values.size), values, s=18, color=color, edgecolor="white", linewidth=0.35, zorder=2)
        ax.plot((position - 0.16, position + 0.16), (np.median(values), np.median(values)), color=base.INK, linewidth=1.5, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(positions, labels, rotation=15, ha="right")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("")
    ax.text(0.02, 0.96, "Held-out task cost", transform=ax.transAxes, ha="left", va="top", rotation=90, color=base.INK, fontsize=6.3)
    base.clean_axis(ax, grid=True)


def _input_setup(ax: plt.Axes) -> None:
    base.panel(ax, "g")
    frame = pd.read_csv(base.TABLES / "performance_forward.csv")
    duration = frame["biological_duration_s"].to_numpy(dtype=float)
    ax.plot(duration, frame["nest_input_setup_s"], "s-", color=base.NEST_FIDELITY, label="NEST")
    ax.plot(duration, frame["enactome_input_setup_s"], "o-", color=base.ENACTOME, label="ENACTOME")
    ax.set_yscale("log")
    ax.set_xticks(duration)
    ax.set_xlim(0.82, 2.18)
    ax.set_xlabel("Biological duration (s)")
    ax.set_ylabel("Input setup (s)")
    # Keep the legend inside panel g and clear of panel h.
    ax.legend(
        frameon=False,
        loc="center left",
        ncol=1,
        handlelength=1.1,
        labelspacing=0.25,
        borderaxespad=0.35,
    )
    base.clean_axis(ax, grid=True)


def _forward(ax: plt.Axes) -> None:
    base.panel(ax, "h")
    frame = pd.read_csv(base.TABLES / "performance_forward.csv")
    duration = frame["biological_duration_s"].to_numpy(dtype=float)
    ax.plot(duration, frame["nest_steady_s"], "s-", color=base.NEST_FIDELITY, label="NEST")
    ax.plot(duration, frame["enactome_steady_s"], "o-", color=base.ENACTOME, label="ENACTOME")
    ax.set_yscale("log")
    ax.set_xticks(duration)
    ax.set_xlim(0.82, 2.18)
    ax.set_xlabel("Biological duration (s)")
    ax.set_ylabel("Wall time (s)")
    ax.legend(frameon=False, loc="center left")
    base.clean_axis(ax, grid=True)


def _backward(ax: plt.Axes) -> None:
    base.panel(ax, "i")
    frame = pd.read_csv(base.ANALYSIS_DATA / "benchmark_scaling_backward.csv")
    for system, key, color, marker in (
        ("ENACTOME", "enactome", base.ENACTOME, "o"),
        ("Chen", "chen_external", base.CHEN, "s"),
    ):
        subset = frame[frame["system_key"] == key]
        grouped = subset.groupby("duration_ms")["steady_median_sec"]
        mean = grouped.mean().sort_index()
        sd = grouped.std(ddof=1).reindex(mean.index)
        ax.errorbar(mean.index, mean.values, yerr=sd.values, marker=marker, color=color, capsize=2, label=system)
    ax.set_yscale("log")
    ax.set_xticks((25, 50, 100))
    ax.set_xlim(10, 115)
    ax.set_xlabel("Backward window (ms)")
    ax.set_ylabel("Update wall time (s)")
    ax.legend(frameon=False, loc="center left")
    base.clean_axis(ax, grid=True)


def _align_panel_indices(fig: plt.Figure, axes: tuple[plt.Axes, ...], labels: tuple[str, ...]) -> None:
    """Align panel indices to the shared subplot-envelope baseline."""
    cells = [axis.get_subplotspec().get_position(fig) for axis in axes]
    baseline = max(cell.y1 for cell in cells) + 0.006
    for axis, cell, label in zip(axes, cells, labels):
        for artist in tuple(axis.texts):
            if artist.get_text() == label:
                artist.remove()
        fig.text(
            cell.x0 - 0.020,
            baseline,
            label,
            ha="left",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=base.INK,
        )


def main_figure() -> None:
    base.set_style()
    fig = plt.figure(figsize=(7.2, 6.70), layout=None)
    grid = fig.add_gridspec(
        4,
        14,
        height_ratios=(1.05, 0.95, 0.16, 0.90),
        left=0.07,
        right=0.985,
        bottom=0.07,
        top=0.98,
        hspace=0.16,
        wspace=0.66,
    )
    top = grid[0, :].subgridspec(1, 3, width_ratios=(1.0, 1.0, 1.18), wspace=0.34)
    middle = grid[1, :].subgridspec(1, 3, wspace=0.42)
    bottom = grid[3, :].subgridspec(1, 3, wspace=0.42)
    top_axes = tuple(fig.add_subplot(top[0, index]) for index in range(3))
    _fused_csr_panel(top_axes[0])
    _delay_ring_panel(top_axes[1])
    _active_event_panel(top_axes[2])
    _derivative_panel(fig.add_subplot(middle[0, 0]))
    _cartpole_schematic(fig.add_subplot(middle[0, 1]))
    _cartpole_endpoint(fig.add_subplot(middle[0, 2]))
    bottom_axes = tuple(fig.add_subplot(bottom[0, index]) for index in range(3))
    _input_setup(bottom_axes[0])
    _forward(bottom_axes[1])
    _backward(bottom_axes[2])
    _align_panel_indices(fig, top_axes, ("a", "b", "c"))
    _align_panel_indices(fig, bottom_axes, ("g", "h", "i"))
    base.save_png(fig, "execution")


def supplementary_cartpole() -> None:
    base.set_style()
    history = pd.read_csv(CARTPOLE / "training_history_long.csv")
    impulse = pd.read_csv(CARTPOLE / "impulse_sweep_by_seed.csv")
    aligned = pd.read_csv(CARTPOLE / "aligned_response_by_seed.csv")
    # Arrange the five quantitative panels in two rows.
    fig = plt.figure(figsize=(7.2, 4.55), layout=None)
    grid = fig.add_gridspec(
        2,
        6,
        left=0.09,
        right=0.985,
        bottom=0.10,
        top=0.97,
        hspace=0.62,
        wspace=0.92,
    )
    axes = {
        "a": fig.add_subplot(grid[0, 0:2]),
        "b": fig.add_subplot(grid[0, 2:4]),
        "c": fig.add_subplot(grid[0, 4:6]),
        "d": fig.add_subplot(grid[1, 0:3]),
        "e": fig.add_subplot(grid[1, 3:6]),
    }

    ax = axes["a"]
    base.panel(ax, "a", x=-0.18, y=1.08)
    for condition, color, label in (("full", base.ENACTOME, "Recurrent"), ("stop_gradient", base.SHUFFLE, "Readout only")):
        steps, median, low, high = base.aggregate_seed_curve(history, condition, "running_best_validation_task_cost")
        ax.plot(steps, median, color=color, label=label)
        ax.fill_between(steps, low, high, color=color, alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("Optimization update")
    ax.set_ylabel("Validation cost")
    # Keep the legend inside its panel to preserve the inter-panel label margin.
    ax.legend(
        frameon=False,
        loc="center left",
        ncol=1,
        handlelength=1.1,
        labelspacing=0.25,
        borderaxespad=0.35,
    )
    base.clean_axis(ax, grid=True)

    ax = axes["b"]
    base.panel(ax, "b")
    nominal = pd.read_csv(CARTPOLE / "nominal_metrics_by_seed.csv")
    for index, (condition, color) in enumerate((("frozen", base.REFERENCE), ("stop_gradient", base.SHUFFLE), ("full", base.ENACTOME))):
        values = nominal[nominal["condition"] == condition]["mean_task_cost"].to_numpy(dtype=float)
        ax.scatter(index + np.linspace(-0.055, 0.055, values.size), values, s=18, color=color, edgecolor="white", linewidth=0.35)
        ax.plot((index - 0.16, index + 0.16), (np.median(values), np.median(values)), color=base.INK, linewidth=1.5)
    ax.set_yscale("log")
    ax.set_xticks((0, 1, 2), ("Untrained", "Readout", "Recurrent"), rotation=30, ha="right")
    ax.set_ylabel("Held-out task cost")
    base.clean_axis(ax, grid=True)

    ax = axes["c"]
    base.panel(ax, "c")
    for condition, color, label in (("full", base.ENACTOME, "Recurrent"), ("stop_gradient", base.SHUFFLE, "Readout only")):
        subset = aligned[aligned["condition"] == condition]
        times = np.asarray(sorted(subset["time_after_pulse_s"].unique()), dtype=float)
        groups = subset.groupby("time_after_pulse_s")["mean_absolute_angle_deg"]
        median = np.asarray([np.median(groups.get_group(value)) for value in times])
        low = np.asarray([np.percentile(groups.get_group(value), 25) for value in times])
        high = np.asarray([np.percentile(groups.get_group(value), 75) for value in times])
        ax.plot(times, median, color=color, label=label)
        ax.fill_between(times, low, high, color=color, alpha=0.18, linewidth=0)
    ax.axvspan(0.0, 0.08, color=base.TARGET, alpha=0.15, linewidth=0)
    ax.axhline(12.0, color=base.REFERENCE, linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Time after impulse (s)")
    ax.set_ylabel("|Pole angle| (°)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, borderaxespad=0.0)
    base.clean_axis(ax, grid=True)

    def sweep(ax: plt.Axes, metric: str, ylabel: str, label: str) -> None:
        base.panel(ax, label)
        for condition, color, name in (("full", base.ENACTOME, "Recurrent"), ("stop_gradient", base.SHUFFLE, "Readout only")):
            subset = impulse[impulse["condition"] == condition]
            x = np.asarray(sorted(subset["impulse_ns"].unique()), dtype=float)
            groups = subset.groupby("impulse_ns")[metric]
            median = np.asarray([np.median(groups.get_group(value)) for value in x]) * 100
            low = np.asarray([np.percentile(groups.get_group(value), 25) for value in x]) * 100
            high = np.asarray([np.percentile(groups.get_group(value), 75) for value in x]) * 100
            ax.plot(x, median, "o-", color=color, label=name)
            ax.fill_between(x, low, high, color=color, alpha=0.18, linewidth=0)
        ax.axvline(0.24, color=base.TARGET, linestyle="--", linewidth=0.8)
        ax.set_xlabel("Impulse (N s)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-3, 103)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100.0, decimals=0))
        base.clean_axis(ax, grid=True)

    sweep(axes["d"], "stable_fraction", "Stable", "d")
    sweep(axes["e"], "recovery_fraction", "Recovered", "e")
    base.save_png(fig, "cartpole")
