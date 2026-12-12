from __future__ import annotations
import csv
import json
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import PercentFormatter
from enactome.paths import PAPER_DATA, OUTPUTS
PACKAGE = OUTPUTS / 'figures'
FIGURES = PACKAGE / 'previews'
SUPPLEMENTARY_FIGURES = FIGURES
TABLES = PACKAGE / 'tables'
ANALYSIS_DATA = PAPER_DATA / 'analyses'
FIDELITY_DATA = PAPER_DATA / 'fidelity'
ORIENTATION_DATA = PAPER_DATA / 'orientation'
INK = '#252D33'
MUTED = '#6C7880'
GRID = '#DDE4E8'
REFERENCE = '#7B8991'
ENACTOME = '#6554A4'
CHEN = '#D18A22'
NEST_FIDELITY = '#087E8B'
SHUFFLE = '#B45155'
TARGET = '#E07A45'
CURSOR = '#168C88'
BLUE = '#367FA3'
GREEN = '#4F8F70'
WIRING_INITIAL = REFERENCE
WIRING_TRAINED = BLUE
WIRING_FINETUNED = ENACTOME
A4_TEXT_WIDTH_IN = 15.8 / 2.54
FIGURE_FONT_LEVELS_PT = (10.2, 9.2, 8.2)
FIGURE_PAD_IN = 0.03

def set_style() -> None:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.2, 'axes.labelsize': 7.3, 'axes.linewidth': 0.75, 'xtick.labelsize': 6.7, 'ytick.labelsize': 6.7, 'legend.fontsize': 6.6, 'lines.linewidth': 1.25, 'lines.markersize': 3.8, 'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'axes.facecolor': 'white'})

def save_png(fig: plt.Figure, stem: str, *, dpi: int=400) -> None:
    from .callbacks import save
    save(fig, stem)

def panel(axis: plt.Axes, label: str, *, x: float=-0.15, y: float=1.04) -> None:
    axis.text(x, y, label, transform=axis.transAxes, ha='left', va='bottom', fontsize=9.2, fontweight='bold', color=INK, clip_on=False)

def clean_axis(axis: plt.Axes, *, grid: bool=False, grid_axis: str='y') -> None:
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.spines['left'].set_color(INK)
    axis.spines['bottom'].set_color(INK)
    axis.tick_params(length=2.6, width=0.7, colors=INK, pad=2)
    if grid:
        axis.grid(axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
        axis.set_axisbelow(True)

def box(axis: plt.Axes, xy: tuple[float, float], width: float, height: float, text: str, *, edge: str, face: str='white', fontsize: float=6.7, weight: str='normal') -> None:
    patch = FancyBboxPatch(xy, width, height, boxstyle='round,pad=0.012,rounding_size=0.02', facecolor=face, edgecolor=edge, linewidth=0.9)
    axis.add_patch(patch)
    axis.text(xy[0] + width / 2, xy[1] + height / 2, text, ha='center', va='center', color=INK, fontsize=fontsize, weight=weight)

def arrow(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, color: str=INK, dashed: bool=False, connectionstyle: str='arc3') -> None:
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=7.5, linewidth=0.9, color=color, linestyle='--' if dashed else '-', connectionstyle=connectionstyle, shrinkA=2, shrinkB=2))

def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}

def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def aggregate_seed_curve(frame: pd.DataFrame, condition: str, value: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subset = frame[frame['condition'] == condition]
    grouped = subset.groupby('step')[value]
    steps = np.asarray(sorted(grouped.groups), dtype=float)
    median = np.asarray([np.nanmedian(grouped.get_group(step)) for step in steps], dtype=float)
    low = np.asarray([np.nanpercentile(grouped.get_group(step), 25) for step in steps], dtype=float)
    high = np.asarray([np.nanpercentile(grouped.get_group(step), 75) for step in steps], dtype=float)
    return (steps, median, low, high)

def orientation_figure() -> None:
    summary = pd.read_csv(ORIENTATION_DATA / 'condition_summary.csv').sort_values('order')
    pairwise_profile = pd.read_csv(ORIENTATION_DATA / 'orientation_pairwise_distance_profile.csv')
    candidate_span = pd.read_csv(ORIENTATION_DATA / 'candidate_wiring_span_profile.csv')
    candidate_span_summary = pd.read_csv(ORIENTATION_DATA / 'candidate_wiring_span_summary.csv')
    spatial_null = pd.read_csv(ORIENTATION_DATA / 'orientation_spatial_null_summary.csv')
    pinwheel_boundary = pd.read_csv(ORIENTATION_DATA / 'pinwheel_boundary_sensitivity.csv')
    fields = load_npz(ORIENTATION_DATA / 'orientation_fields.npz')
    source = json.loads((ORIENTATION_DATA / 'source_summary.json').read_text(encoding='utf-8'))
    labels = summary['label'].tolist()
    colors = (WIRING_INITIAL, WIRING_TRAINED, WIRING_FINETUNED)
    condition_keys = summary['condition'].tolist()
    hues = np.linspace(0.0, 1.0, 256, endpoint=False)
    hsv = np.column_stack((hues, np.full_like(hues, 0.72), np.full_like(hues, 0.92)))
    orientation_cmap = ListedColormap(matplotlib.colors.hsv_to_rgb(hsv), name='muted_orientation')
    orientation_cmap.set_bad('#EEF1F2')
    fig = plt.figure(figsize=(7.2, 6.55), layout=None)
    grid = fig.add_gridspec(5, 12, height_ratios=(1.18, 1.62, 0.1, 0.14, 1.0), left=0.075, right=0.985, bottom=0.1, top=0.98, hspace=0.5, wspace=0.5)
    ax = fig.add_subplot(grid[0, 0:8])
    panel(ax, 'a', x=-0.19, y=1.02)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.text(-0.18, 0.98, 'Training', color=INK, fontsize=6.4, weight='semibold', va='top')
    top_boxes = ((-0.19, 0.56, 0.255, 0.23, 'Gabor\ninput', TARGET, '#FCF5F1'), (0.09, 0.56, 0.255, 0.23, 'LGN +\nbkg.', CHEN, '#FCF8EE'), (0.37, 0.56, 0.27, 0.23, 'V1\n65,536 cells', ENACTOME, '#F7F5FC'), (0.665, 0.54, 0.325, 0.27, 'Response\nplasticity', BLUE, '#F2F7FA'))
    for left, bottom, width, height, text_value, edge, face in top_boxes:
        box(ax, (left, bottom), width, height, text_value, edge=edge, face=face, fontsize=5.7, weight='normal')
    for start, end in (((0.065, 0.67), (0.09, 0.67)), ((0.345, 0.67), (0.37, 0.67)), ((0.64, 0.67), (0.665, 0.67))):
        arrow(ax, start, end)
    arrow(ax, (0.83, 0.5), (0.52, 0.55), color=BLUE, connectionstyle='arc3,rad=-0.35')
    ax.text(-0.18, 0.45, 'Independent evaluation', color=INK, fontsize=6.4, weight='semibold', va='top')
    bottom_boxes = ((-0.19, 0.05, 0.357, 0.22, 'Held-out\ngratings', TARGET, '#FCF5F1'), (0.207, 0.05, 0.357, 0.22, 'Saved\nstates', ENACTOME, '#F7F5FC'), (0.604, 0.05, 0.386, 0.22, 'L2/3 E\nOR maps', GREEN, '#F3F8F5'))
    for left, bottom, width, height, text_value, edge, face in bottom_boxes:
        box(ax, (left, bottom), width, height, text_value, edge=edge, face=face, fontsize=5.7, weight='normal')
    arrow(ax, (0.167, 0.18), (0.207, 0.18))
    arrow(ax, (0.564, 0.18), (0.604, 0.18))
    for schematic_artist in (*ax.patches, *ax.lines, *ax.collections):
        schematic_artist.set_clip_on(False)
    ax = fig.add_subplot(grid[0, 8:12])
    panel(ax, 'b', x=-0.08, y=1.02)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    center = (0.31, 0.51)
    ax.add_patch(Circle(center, 0.26, facecolor='#FAFBFB', edgecolor=GRID, linewidth=0.65))
    ax.add_patch(Circle(center, 0.115, facecolor='#EAF2F7', edgecolor=WIRING_TRAINED, linewidth=0.9, linestyle='--'))
    ax.add_patch(Circle(center, 0.255, facecolor='none', edgecolor=SHUFFLE, linewidth=0.9, linestyle='--'))
    rng = np.random.default_rng(92)
    e_angles = np.linspace(0.15, 2.0 * np.pi - 0.2, 9)
    e_radii = rng.uniform(0.035, 0.105, e_angles.size)
    i_angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False) + 0.12
    i_radii = rng.uniform(0.15, 0.245, i_angles.size)
    for angle, radius in zip(e_angles, e_radii):
        point = (center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle))
        ax.plot((point[0], center[0]), (point[1], center[1]), color=WIRING_TRAINED, alpha=0.5, linewidth=0.65)
        ax.scatter(*point, s=11, color=WIRING_TRAINED, edgecolor='white', linewidth=0.3, zorder=3)
    for angle, radius in zip(i_angles, i_radii):
        point = (center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle))
        ax.plot((point[0], center[0]), (point[1], center[1]), color=SHUFFLE, alpha=0.38, linewidth=0.55)
        ax.scatter(*point, s=11, color=SHUFFLE, edgecolor='white', linewidth=0.3, zorder=3)
    ax.scatter(*center, s=28, color=INK, edgecolor='white', linewidth=0.45, zorder=5)
    candidate = source['candidate_wiring']['recurrent']
    e_group = candidate['groups']['excitatory']
    i_group = candidate['groups']['inhibitory']
    ax.text(0.62, 0.88, 'Extended wiring span', color=INK, fontsize=6.2, weight='semibold', ha='center')
    ax.text(0.58, 0.65, f"Local E\n18 × {e_group['mean_distance_um']:.1f} µm", color=WIRING_TRAINED, fontsize=5.3, ha='left', va='center', linespacing=1.0)
    ax.text(0.58, 0.41, f"Broad I\n18 × {i_group['mean_distance_um']:.1f} µm", color=SHUFFLE, fontsize=5.3, ha='left', va='center', linespacing=1.0)
    ax.text(0.58, 0.17, f"{100.0 * i_group['selected_annulus_fraction']:.1f}% in\n110–520 µm", color=MUTED, fontsize=5.0, ha='left', va='center', linespacing=1.0)
    middle_grid = grid[1, :].subgridspec(1, 4, wspace=0.66)
    ax = fig.add_subplot(middle_grid[0, 0])
    panel(ax, 'c', x=-0.16, y=1.04)
    span_rows = candidate_span_summary.set_index('source_class')
    local_mean = float(span_rows.loc['excitatory', 'mean_distance_um'])
    broad_mean = float(span_rows.loc['inhibitory', 'mean_distance_um'])
    for source_class, color in (('excitatory', WIRING_TRAINED), ('inhibitory', SHUFFLE)):
        subset = candidate_span[candidate_span['source_class'] == source_class].sort_values('bin_center_um')
        ax.plot(subset['bin_center_um'], subset['cumulative_edge_fraction'], color=color, label='Local E' if source_class == 'excitatory' else 'Broad I')
    ax.axvspan(110, 300, color=SHUFFLE, alpha=0.045, linewidth=0)
    ax.axvline(110, color=SHUFFLE, linewidth=0.7, linestyle='--')
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 1.02)
    ax.set_xticks((0, 100, 200, 300))
    ax.set_xlabel('Edge length (µm)')
    ax.set_ylabel('Cumulative fraction')
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, loc='lower right', handlelength=1.0, borderaxespad=0.2)
    clean_axis(ax, grid=True)
    map_axes: list[plt.Axes] = []
    image_artist = None
    for index, (condition, label, color) in enumerate(zip(condition_keys, labels, colors)):
        ax = fig.add_subplot(middle_grid[0, index + 1])
        map_axes.append(ax)
        panel(ax, chr(ord('d') + index), x=-0.12, y=1.27)
        prefix = condition.replace('_', '__')
        x_grid = fields[f'{prefix}__x_grid_um']
        z_grid = fields[f'{prefix}__z_grid_um']
        orientation = fields[f'{prefix}__orientation_deg'].copy()
        mask = fields[f'{prefix}__cortical_mask'].astype(bool)
        orientation[~mask] = np.nan
        image_artist = ax.imshow(orientation, origin='lower', extent=(float(x_grid.min()), float(x_grid.max()), float(z_grid.min()), float(z_grid.max())), cmap=orientation_cmap, vmin=0.0, vmax=180.0, interpolation='nearest', rasterized=True)
        ax.add_patch(Circle((0, 0), 448, facecolor='none', edgecolor='white', linewidth=0.5, alpha=0.8))
        ax.set_title(label, color=INK, fontsize=6.4, pad=5.0, fontweight='normal')
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks((-400, 0, 400))
        ax.set_yticks((-400, 0, 400))
        ax.set_xlabel('Cortical x (µm)' if index == 1 else '')
        if index == 0:
            ax.set_ylabel('z (µm)', labelpad=1)
        else:
            ax.set_yticklabels([])
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(0.55)
        ax.tick_params(length=2.1, width=0.55, colors=INK, pad=1.5)
    if image_artist is not None:
        colorbar_axis = fig.add_subplot(grid[2, 4:11])
        colorbar = fig.colorbar(image_artist, cax=colorbar_axis, orientation='horizontal')
        colorbar.set_ticks((0, 45, 90, 135, 180))
        colorbar.set_label('Preferred orientation (°)', labelpad=1.5)
        colorbar.outline.set_linewidth(0.55)
    x = np.arange(3)
    bottom_grid = grid[4, :].subgridspec(1, 3, wspace=0.48)
    ax = fig.add_subplot(bottom_grid[0])
    panel(ax, 'g', x=-0.18, y=1.19)
    null_rows = spatial_null.set_index('condition').loc[condition_keys]
    values = null_rows['observed_h150'].to_numpy(float)
    null_mean = null_rows['null_mean'].to_numpy(float)
    null_low = null_rows['null_q025'].to_numpy(float)
    null_high = null_rows['null_q975'].to_numpy(float)
    ax.plot(x, values, color=INK, linewidth=0.9, zorder=2, label='Observed')
    ax.errorbar(x, null_mean, yerr=np.vstack((null_mean - null_low, null_high - null_mean)), color=REFERENCE, marker='o', markerfacecolor='white', markeredgewidth=0.8, linestyle='none', capsize=2.0, zorder=2, label='Spatial-label null')
    for position, value, color in zip(x, values, colors):
        ax.scatter(position, value, s=25, color=color, edgecolor='white', linewidth=0.45, zorder=3)
        ax.text(position - (0.04 if position == 2 else 0.0), value + 0.006, f'{value:.3f}', ha='right' if position == 2 else 'center', va='bottom', color=color, fontsize=5.6)
    ax.set_xticks(x, labels, rotation=15, ha='right', rotation_mode='anchor')
    ax.set_ylim(-0.008, 0.15)
    ax.set_ylabel('Homogeneity')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=1, handlelength=1.2, columnspacing=0.8, borderaxespad=0.0, fontsize=5.5)
    clean_axis(ax, grid=True)
    ax = fig.add_subplot(bottom_grid[1])
    panel(ax, 'h', y=1.14)
    for condition, label, color, marker in zip(condition_keys, labels, colors, ('o', 's', '^')):
        subset = pairwise_profile[pairwise_profile['condition'] == condition].sort_values('distance_bin_center_um')
        ax.plot(subset['distance_bin_center_um'], subset['mean_pairwise_orientation_similarity'], color=color, marker=marker, label=label)
    ax.axhline(0.0, color=GRID, linewidth=0.7, linestyle='--')
    ax.set_xlim(0, 300)
    ax.set_xticks((0, 100, 200, 300))
    ax.set_xlabel('Cortical separation (µm)')
    ax.set_ylabel('Orientation similarity')
    ax.legend(frameon=False, loc='upper right', handlelength=1.5, fontsize=5.2)
    clean_axis(ax, grid=True)
    ax = fig.add_subplot(bottom_grid[2])
    panel(ax, 'i', y=1.14)
    for condition, label, color, marker in zip(condition_keys, labels, colors, ('o', 's', '^')):
        subset = pinwheel_boundary[(pinwheel_boundary['condition'] == condition) & (pinwheel_boundary['region'] == '50-um interior')].sort_values('smooth_sigma')
        ax.plot(subset['smooth_sigma'], subset['pinwheel_count'], color=color, marker=marker, label=label)
    ax.set_yscale('log')
    ax.set_xticks((1, 2, 3, 4, 5, 6))
    ax.set_xlabel('Smoothing σ (grid cells)')
    ax.set_ylabel('Pinwheel count')
    clean_axis(ax, grid=True)
    save_png(fig, 'orientation')

def supplementary_long_window_performance() -> None:
    data = pd.read_csv(TABLES / 'performance_forward.csv')
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw={'wspace': 0.48})
    duration = np.asarray(data['biological_duration_s'], dtype=float)
    ax = axes[0]
    panel(ax, 'a', x=-0.18, y=1.12)
    ax.plot(duration, data['nest_steady_s'], 'o-', color=NEST_FIDELITY, label='NEST (CPU)')
    ax.plot(duration, data['enactome_steady_s'], 'o-', color=ENACTOME, label='ENACTOME (A40)')
    ax.set_xlabel('Biological duration (s)')
    ax.set_ylabel('Steady wall time (s)')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=1, labelspacing=0.25, borderaxespad=0.0)
    clean_axis(ax, grid=True)
    ax = axes[1]
    panel(ax, 'b', x=-0.18, y=1.12)
    ax.bar(np.arange(3), data['steady_speedup'], color=ENACTOME)
    ax.set_xticks(np.arange(3), ('1.0', '1.5', '2.0'))
    ax.set_xlabel('Biological duration (s)')
    ax.set_ylabel('NEST / ENACTOME')
    ax.set_ylim(0, 38)
    clean_axis(ax, grid=True)
    ax = axes[2]
    panel(ax, 'c', x=-0.18, y=1.12)
    ax.plot(duration, data['nest_first_s'], 'o-', color=NEST_FIDELITY, label='NEST (CPU)')
    ax.plot(duration, data['enactome_cold_first_s'], 'o-', color=ENACTOME, label='ENACTOME (A40)')
    ax.set_xlabel('Biological duration (s)')
    ax.set_ylabel('Time to first result (s)')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=1, labelspacing=0.25, borderaxespad=0.0)
    clean_axis(ax, grid=True)
    save_png(fig, 'v1_performance')

def supplementary_benchmark_and_gradients() -> None:
    repeats = pd.read_csv(ANALYSIS_DATA / 'v1_forward_repeats.csv')
    forward = pd.read_csv(ANALYSIS_DATA / 'benchmark_scaling_forward.csv')
    backward = pd.read_csv(ANALYSIS_DATA / 'benchmark_scaling_backward.csv')
    contract = json.loads((ANALYSIS_DATA / 'active_event_sparse_gradient_contract.json').read_text(encoding='utf-8'))['regression']
    cases = pd.read_csv(ANALYSIS_DATA / 'active_event_sparse_gradient_contract_cases.csv')
    fig = plt.figure(figsize=(7.2, 5.15), layout=None)
    grid = fig.add_gridspec(3, 3, height_ratios=(1.0, 0.1, 1.0), left=0.075, right=0.99, bottom=0.1, top=0.95, wspace=0.46, hspace=0.42)
    axes = np.empty((2, 3), dtype=object)
    for column in range(3):
        axes[0, column] = fig.add_subplot(grid[0, column])
        axes[1, column] = fig.add_subplot(grid[2, column])
    ax = axes[0, 0]
    panel(ax, 'a')
    repeat_mean = float(np.mean(repeats['steady_median_sec']))
    repeat_deviation_ms = 1000.0 * (np.asarray(repeats['steady_median_sec'], dtype=float) - repeat_mean)
    ax.scatter(repeats['repeat'], repeat_deviation_ms, s=28, color=ENACTOME, edgecolor='white', linewidth=0.4)
    ax.axhline(0.0, color=INK, linewidth=1.0)
    ax.set_xticks(repeats['repeat'])
    ax.set_xlabel('Fresh process')
    ax.set_ylabel('Runtime deviation (ms)')
    clean_axis(ax, grid=True)
    ax = axes[0, 1]
    panel(ax, 'b')
    marker_map = {'sparse': 'o', 'elevated': 's', 'mixed': '^'}
    color_map = {'sparse': ENACTOME, 'elevated': CHEN, 'mixed': CURSOR}
    x_factor = {'sparse': 0.94, 'elevated': 1.06, 'mixed': 1.0}
    for (condition, activity), group in forward.groupby(['condition', 'activity']):
        duration = float(group['duration_ms'].iloc[0])
        mean = float(np.mean(group['steady_median_sec']))
        standard_deviation = float(np.std(group['steady_median_sec'], ddof=1))
        ax.errorbar(duration * x_factor[activity], mean, yerr=standard_deviation, marker=marker_map[activity], color=color_map[activity], markeredgecolor='white', markeredgewidth=0.35, markersize=4.3, elinewidth=0.75, capsize=2.0)
    for activity in ('sparse', 'elevated', 'mixed'):
        ax.scatter([], [], marker=marker_map[activity], color=color_map[activity], label=activity.capitalize())
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks((50, 100, 200, 1000), ('50', '100', '200', '1,000'))
    ax.set_xlabel('Simulated duration (ms)')
    ax.set_ylabel('Forward time (s)')
    ax.legend(frameon=False, loc='upper left', ncol=1, borderaxespad=0.25, fontsize=5.5)
    clean_axis(ax, grid=True)
    ax = axes[0, 2]
    panel(ax, 'c')
    for system, system_key, color, marker in (('ENACTOME', 'enactome', ENACTOME, 'o'), ('Chen', 'chen_external', CHEN, 's')):
        subset = backward[backward['system_key'] == system_key]
        for duration, group in subset.groupby('duration_ms'):
            ax.scatter(np.full(len(group), duration), group['steady_median_sec'], s=17, color=color, marker=marker, alpha=0.65, edgecolor='white', linewidth=0.25)
        grouped = subset.groupby('duration_ms')['steady_median_sec']
        means = grouped.mean().sort_index()
        standard_deviations = grouped.std(ddof=1).reindex(means.index)
        ax.errorbar(means.index, means.values, yerr=standard_deviations.values, color=color, marker=marker, linewidth=1.15, elinewidth=0.75, capsize=2.0, label=system)
    ax.set_yscale('log')
    ax.set_xticks((25, 50, 100))
    ax.set_xlabel('Window (ms)')
    ax.set_ylabel('Update time (s)')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, borderaxespad=0.0, fontsize=5.5)
    clean_axis(ax, grid=True)
    ax = axes[1, 0]
    panel(ax, 'd')
    compact = cases[cases['audit'] == 'event_compaction'].copy()
    compact = compact[np.isfinite(compact['active_event_relative_l2_error'])]
    repeat_x = np.arange(len(compact))
    ax.scatter(repeat_x, compact['active_event_relative_l2_error'], s=25, marker='o', color=CHEN, edgecolor='white', linewidth=0.3, label='Active values')
    ax.scatter(repeat_x, compact['weight_relative_l2_error'], s=25, marker='s', color=ENACTOME, edgecolor='white', linewidth=0.3, label='Reached weights')
    ax.set_yscale('log')
    ax.set_xticks(repeat_x, tuple((str(index + 1) for index in repeat_x)))
    ax.set_xlabel('Regression repeat')
    ax.set_ylabel('Relative L2 error')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=1, borderaxespad=0.0, fontsize=5.5)
    clean_axis(ax, grid=True)
    ax = axes[1, 1]
    panel(ax, 'e')
    recurrent = cases[np.isfinite(cases['recurrent_cosine_similarity'])].copy()
    ax.scatter(recurrent['window_steps'], recurrent['recurrent_cosine_similarity'], s=28, color=CURSOR)
    ax.set_xlabel('Window (ms)')
    ax.set_ylabel('Gradient cosine')
    ax.set_ylim(0.6, 1.01)
    ax.set_yticks((0.6, 0.8, 1.0))
    clean_axis(ax, grid=True)
    ax = axes[1, 2]
    panel(ax, 'f')
    categories = ('CSR\nweights', 'Active\nevents', 'Recurrent\nweights')
    errors = (float(contract['event_csr_weight_relative_l2_max']), float(contract['active_event_value_relative_l2_max']), float(contract['recurrent_weight_relative_l2_max']))
    category_x = np.arange(3)
    for position, value, color, marker in zip(category_x, errors, (ENACTOME, CHEN, CURSOR), ('s', 'o', '^')):
        ax.scatter([position], [value], s=38, color=color, marker=marker, edgecolor='white', linewidth=0.4, zorder=3)
    ax.set_yscale('log')
    ax.set_xticks(category_x, categories)
    ax.set_ylabel('Max. relative L2 error')
    clean_axis(ax, grid=True)
    save_png(fig, 'gradients')

def supplementary_wiring_length() -> None:
    """Training trajectory, state distributions and plasticity audit for Fig. 3."""
    summary = pd.read_csv(ORIENTATION_DATA / 'condition_summary.csv').sort_values('order')
    training = pd.read_csv(ORIENTATION_DATA / 'training_epoch_summary.csv').sort_values('global_epoch')
    neurons = load_npz(ORIENTATION_DATA / 'per_neuron_metrics.npz')
    source = json.loads((ORIENTATION_DATA / 'source_summary.json').read_text(encoding='utf-8'))
    labels = summary['label'].tolist()
    condition_keys = summary['condition'].tolist()
    colors = (WIRING_INITIAL, WIRING_TRAINED, WIRING_FINETUNED)
    fig = plt.figure(figsize=(7.2, 6.35), layout=None)
    outer = fig.add_gridspec(3, 1, height_ratios=(1.0, 1.0, 0.92), left=0.085, right=0.985, bottom=0.08, top=0.97, hspace=0.6)
    top_grid = outer[0, 0].subgridspec(1, 3, wspace=0.56)
    middle_grid = outer[1, 0].subgridspec(1, 2, wspace=0.48)
    ax = fig.add_subplot(top_grid[0, 0])
    panel(ax, 'a')
    for stage, color, marker in (('Training', WIRING_TRAINED, 'o'), ('Fine-tuning', WIRING_FINETUNED, 's')):
        subset = training[training['stage'] == stage]
        ax.plot(subset['global_epoch'], subset['median_response_rate_hz'], color=color, marker=marker, label=stage)
        ax.fill_between(subset['global_epoch'].to_numpy(float), subset['q25_response_rate_hz'].to_numpy(float), subset['q75_response_rate_hz'].to_numpy(float), color=color, alpha=0.13, linewidth=0)
    ax.axvline(12.5, color=GRID, linewidth=0.9)
    ax.set_xlim(0.5, 14.5)
    ax.set_xticks((1, 4, 8, 12, 14))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Response rate (Hz)')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.18, 1.01), ncol=1, labelspacing=0.25, borderaxespad=0.0)
    clean_axis(ax, grid=True)
    ax = fig.add_subplot(top_grid[0, 1])
    panel(ax, 'b')
    initial_cost = float(summary.iloc[0]['recurrent_wiring_cost_abs_weight_um'])
    global_epoch = np.concatenate(([0.0], training['global_epoch'].to_numpy(float)))
    normalized_cost = np.concatenate(([1.0], training['final_recurrent_wiring_cost_abs_weight_um'].to_numpy(float) / initial_cost))
    ax.plot(global_epoch[:13], normalized_cost[:13], color=WIRING_TRAINED, marker='o')
    ax.plot(global_epoch[12:], normalized_cost[12:], color=WIRING_FINETUNED, marker='s')
    ax.axvline(12.5, color=GRID, linewidth=0.9)
    ax.axhline(1.0, color=REFERENCE, linewidth=0.8, linestyle='--')
    ax.set_xlim(-0.5, 14.5)
    ax.set_xticks((0, 4, 8, 12, 14))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Normalized wiring cost')
    clean_axis(ax, grid=True)
    ax = fig.add_subplot(top_grid[0, 2])
    panel(ax, 'c')
    x = np.arange(3)
    values = 100.0 * summary['added_weight_fraction'].to_numpy(float)
    ax.plot(x, values, color=INK, linewidth=0.9, zorder=2)
    for index, (position, value, color) in enumerate(zip(x, values, colors)):
        ax.scatter(position, value, s=25, color=color, edgecolor='white', linewidth=0.45, zorder=3)
        if index == 0:
            ax.text(position + 0.22, value, f'{value:.1f}%', ha='left', va='center', color=color, fontsize=5.6)
        else:
            ax.text(position, value + 3.0, f'{value:.1f}%', ha='center', va='bottom', color=color, fontsize=5.6)
    ax.set_xticks(x, labels, rotation=23, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', labelsize=6.1)
    ax.set_ylim(0, 70)
    ax.set_ylabel('Candidate weight share (%)')
    clean_axis(ax, grid=True)

    def distribution_violin(axis: plt.Axes, values: list[np.ndarray], *, ylabel: str, transform: str='identity') -> None:
        plot_values = values
        if transform == 'log_rate':
            plot_values = [np.log10(np.asarray(value, dtype=float) + 0.01) for value in values]
        violins = axis.violinplot(plot_values, positions=(0, 1, 2), widths=0.72, showmeans=False, showmedians=False, showextrema=False, points=180)
        for body, color in zip(violins['bodies'], colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.18)
            body.set_linewidth(0.8)
        for position, sample in enumerate(plot_values):
            q25, median, q75 = np.percentile(sample, (25.0, 50.0, 75.0))
            axis.vlines(position, q25, q75, color=INK, linewidth=1.35, zorder=4)
            axis.hlines(median, position - 0.13, position + 0.13, color=INK, linewidth=1.45, zorder=5)
        axis.set_xlim(-0.55, 2.55)
        axis.set_xticks((0, 1, 2), labels, rotation=23, ha='right', rotation_mode='anchor')
        axis.tick_params(axis='x', labelsize=6.1)
        axis.set_ylabel(ylabel)
        if transform == 'log_rate':
            axis.set_ylim(-2.1, 2.2)
            axis.set_yticks((-2, -1, 0, 1, 2), ('0', '0.1', '1', '10', '100'))
        clean_axis(axis, grid=True)
    osi_values: list[np.ndarray] = []
    rate_values: list[np.ndarray] = []
    for condition in condition_keys:
        prefix = condition.replace('_', '__')
        osi_values.append(np.asarray(neurons[f'{prefix}__osi'], dtype=float))
        rate_values.append(np.asarray(neurons[f'{prefix}__mean_response_rate_hz'], dtype=float))
    ax = fig.add_subplot(middle_grid[0, 0])
    panel(ax, 'd', x=-0.07)
    distribution_violin(ax, osi_values, ylabel='OSI')
    ax.set_ylim(0, 1.0)
    ax = fig.add_subplot(middle_grid[0, 1])
    panel(ax, 'e', x=-0.07)
    distribution_violin(ax, rate_values, ylabel='Response rate (Hz)', transform='log_rate')
    ax = fig.add_subplot(outer[2, 0])
    panel(ax, 'f')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.text(0.03, 0.96, 'Response-state audit', color=INK, fontsize=6.4, weight='semibold', va='top')
    state_rows = (('Valid response', *(f'{100.0 * value:.1f}%' for value in summary['valid_fraction'].to_numpy(float))), ('Silent fraction', *(f'{100.0 * value:.1f}%' for value in summary['silent_fraction'].to_numpy(float))), ('Mean rate (Hz)', *(f'{value:.2f}' for value in summary['mean_response_rate_hz'].to_numpy(float))), ('Mean OSI', *(f'{value:.3f}' for value in summary['mean_osi'].to_numpy(float))))
    column_x = (0.62, 0.78, 0.94)
    header_labels = ('Initial', 'Trained', 'Fine-tuned')
    for x_position, header, color in zip(column_x, header_labels, colors):
        ax.text(x_position, 0.8, header, ha='center', va='center', color=color, fontsize=4.9, weight='semibold')
    ax.plot((0.7, 0.7), (0.08, 0.83), color=GRID, linewidth=0.55)
    ax.plot((0.86, 0.86), (0.08, 0.83), color=GRID, linewidth=0.55)
    for index, row in enumerate(state_rows):
        name, *values = row
        y = 0.66 - 0.16 * index
        ax.plot((0.03, 0.98), (y - 0.085, y - 0.085), color=GRID, linewidth=0.55)
        ax.text(0.03, y, name, ha='left', va='center', color=INK, fontsize=5.05)
        for x_position, value in zip(column_x, values):
            ax.text(x_position, y, value, ha='center', va='center', color=INK, fontsize=4.75, weight='semibold')
    save_png(fig, 'orientation_training')

def supplementary_orientation_robustness() -> None:
    """Spatial-null, paired-cell and boundary checks for the Fig. 3 maps."""
    profile = pd.read_csv(ORIENTATION_DATA / 'orientation_homogeneity_radius_profile.csv')
    changes = pd.read_csv(ORIENTATION_DATA / 'paired_orientation_change_summary.csv')
    change_values = load_npz(ORIENTATION_DATA / 'paired_orientation_changes.npz')
    boundaries = pd.read_csv(ORIENTATION_DATA / 'pinwheel_boundary_sensitivity.csv')
    condition_keys = ('initial', 'trained', 'finetuned')
    labels = ('Initial', 'Trained', 'Fine-tuned')
    colors = (WIRING_INITIAL, WIRING_TRAINED, WIRING_FINETUNED)
    markers = ('o', 's', '^')
    fig = plt.figure(figsize=(7.2, 4.3), layout=None)
    grid = fig.add_gridspec(2, 2, left=0.09, right=0.985, bottom=0.13, top=0.97, hspace=0.68, wspace=0.42)
    ax = fig.add_subplot(grid[0, 0])
    panel(ax, 'a')
    for condition, label, color, marker in zip(condition_keys, labels, colors, markers):
        subset = profile[(profile['condition'] == condition) & (profile['cell_set'] == 'Common valid cells')].sort_values('radius_um')
        ax.plot(subset['radius_um'], subset['excess_over_random_label_expectation'], color=color, marker=marker, label=label)
    ax.axhline(0.0, color=REFERENCE, linewidth=0.8, linestyle='--')
    ax.set_xticks((50, 100, 150, 200))
    ax.set_xlabel('Neighborhood radius (µm)')
    ax.set_ylabel('Excess local alignment')
    ax.legend(frameon=False, loc='upper right', ncol=1, handlelength=1.4)
    clean_axis(ax, grid=True)
    ax = fig.add_subplot(grid[0, 1])
    panel(ax, 'b')
    comparison_order = changes['comparison'].tolist()
    keys = [name.lower().replace(' ', '_').replace('-', '_') for name in comparison_order]
    distributions = [np.asarray(change_values[key], dtype=float) for key in keys]
    violin_colors = (WIRING_TRAINED, WIRING_FINETUNED, TARGET)
    violins = ax.violinplot(distributions, positions=(0, 1, 2), widths=0.72, showmeans=False, showmedians=False, showextrema=False, points=180)
    for body, color in zip(violins['bodies'], violin_colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.2)
        body.set_linewidth(0.8)
    for position, values in enumerate(distributions):
        q25, median, q75 = np.percentile(values, (25.0, 50.0, 75.0))
        ax.vlines(position, q25, q75, color=INK, linewidth=1.4, zorder=4)
        ax.hlines(median, position - 0.13, position + 0.13, color=INK, linewidth=1.5, zorder=5)
    ax.set_xticks((0, 1, 2), ('Initial–trained', 'Trained–fine', 'Initial–fine'), rotation=18, ha='right')
    ax.set_ylim(0, 90)
    ax.set_yticks((0, 22.5, 45, 67.5, 90))
    ax.set_ylabel('Orientation change (°)')
    clean_axis(ax, grid=True)
    for panel_index, (region, ylabel) in enumerate((('Full interpolation rectangle', 'Pinwheel count'), ('50-um interior', 'Interior pinwheel count'))):
        ax = fig.add_subplot(grid[1, panel_index])
        panel(ax, chr(ord('c') + panel_index))
        for condition, label, color, marker in zip(condition_keys, labels, colors, markers):
            subset = boundaries[(boundaries['condition'] == condition) & (boundaries['region'] == region)].sort_values('smooth_sigma')
            ax.plot(subset['smooth_sigma'], subset['pinwheel_count'], color=color, marker=marker, label=label)
        ax.set_yscale('log')
        ax.set_xticks((1, 2, 3, 4, 5, 6))
        ax.set_xlabel('Smoothing scale (grid cells)')
        ax.set_ylabel(ylabel)
        if panel_index == 0:
            ax.legend(frameon=False, loc='upper right', handlelength=1.4)
        clean_axis(ax, grid=True)
    save_png(fig, 'orientation_controls')

def supplementary_wiring_distance_decomposition() -> None:
    """Distance-resolved original-versus-candidate recurrent-weight composition."""
    histogram = pd.read_csv(ORIENTATION_DATA / 'wiring_distance_histogram.csv')
    candidate_class = pd.read_csv(ORIENTATION_DATA / 'candidate_weight_by_source_class.csv')
    condition_keys = ('initial', 'trained', 'finetuned')
    labels = ('Initial', 'Trained', 'Fine-tuned')
    candidate_colors = (TARGET, WIRING_TRAINED, WIRING_FINETUNED)
    fig = plt.figure(figsize=(7.2, 4.25), layout=None)
    grid = fig.add_gridspec(2, 2, left=0.09, right=0.985, bottom=0.13, top=0.97, hspace=0.68, wspace=0.42)
    for index, (condition, label, candidate_color) in enumerate(zip(condition_keys, labels, candidate_colors)):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        panel(ax, chr(ord('a') + index))
        subset = histogram[histogram['condition'] == condition].sort_values('bin_center_um')
        x = subset['bin_center_um'].to_numpy(float)
        original = subset['original_fraction_total_abs_weight'].to_numpy(float)
        added = subset['added_fraction_total_abs_weight'].to_numpy(float)
        total = original + added
        ax.fill_between(x, 0.0, original, color='#D9E0E4', alpha=0.95, linewidth=0)
        ax.fill_between(x, original, total, color=candidate_color, alpha=0.58, linewidth=0)
        ax.plot(x, total, color=INK, linewidth=0.65)
        ax.text(0.98, 0.93, label, transform=ax.transAxes, ha='right', va='top', color=candidate_color, fontsize=6.4, weight='semibold')
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 0.255)
        ax.set_xticks((0, 50, 100, 150, 200, 250, 300))
        ax.set_xlabel('Edge length (µm)')
        ax.set_ylabel('Weight fraction per bin')
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        if index == 0:
            ax.legend(handles=(Patch(facecolor='#D9E0E4', edgecolor='none', label='Allen edges'), Patch(facecolor=candidate_color, alpha=0.58, edgecolor='none', label='Added edges')), frameon=False, loc='upper left', ncol=1, labelspacing=0.25, handlelength=1.0, borderaxespad=0.25, fontsize=5.5)
        clean_axis(ax, grid=True)
    ax = fig.add_subplot(grid[1, 1])
    panel(ax, 'd')
    x = np.arange(3)
    local_e = []
    broad_i = []
    for condition in condition_keys:
        subset = candidate_class[candidate_class['condition'] == condition].set_index('source_class')
        local_e.append(float(subset.loc['excitatory', 'fraction_total_recurrent_abs_weight']))
        broad_i.append(float(subset.loc['inhibitory', 'fraction_total_recurrent_abs_weight']))
    local_e_array = np.asarray(local_e)
    broad_i_array = np.asarray(broad_i)
    totals = local_e_array + broad_i_array
    ax.bar(x, local_e_array, width=0.62, color=WIRING_TRAINED, label='Local E')
    ax.bar(x, broad_i_array, bottom=local_e_array, width=0.62, color=SHUFFLE, label='Broad I')
    for position, total in zip(x, totals):
        ax.text(position, total + 0.026, f'{100.0 * total:.1f}%', color=INK, ha='center', va='bottom', fontsize=5.5)
    ax.set_xticks(x, labels, rotation=18, ha='right', rotation_mode='anchor')
    ax.set_ylim(0, 0.7)
    ax.set_ylabel('Recurrent weight fraction')
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, columnspacing=0.8, handlelength=1.1, borderaxespad=0.0, fontsize=5.4)
    clean_axis(ax, grid=True)
    save_png(fig, 'wiring_distance')

def aggregate_layer_matrix(summary: dict[str, object]) -> tuple[list[str], np.ndarray]:
    source = summary['source_target_class_fraction_matrix']
    layers = ['L1', 'L23', 'L4', 'L5', 'L6']
    matrix = np.zeros((5, 5), dtype=float)
    for source_class, targets in source.items():
        source_layer = source_class.split(':')[0]
        if source_layer not in layers:
            continue
        for target_class, value in targets.items():
            target_layer = target_class.split(':')[0]
            if target_layer in layers:
                matrix[layers.index(source_layer), layers.index(target_layer)] += float(value)
    return (layers, matrix)
