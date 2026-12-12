"""Apply figure layout and styling to measured source data."""
from pathlib import Path
import os, sys, json, hashlib, math, shutil
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = '/tmp/enactome-figure-style-mpl'
from enactome.paths import PAPER_DATA, OUTPUTS
from . import evidence as B, fidelity as F, methods as E, tracking as T
from . import callbacks
O = OUTPUTS / 'figures'
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.collections import PathCollection
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Patch
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import FuncFormatter, LogFormatter, MaxNLocator, PercentFormatter, NullFormatter, FixedLocator
INK = '#27333b'
MUTED = '#677984'
PURPLE = '#6654a5'
BLUE = '#327d9d'
TEAL = '#168880'
RED = '#b55760'
ORANGE = '#cf8740'
LIGHT = '#dde4e8'
AUDIT = []
SOURCE_READS = {}
ACTIVE_FIGURE = None

def record_source_reads(event, args):
    if event != 'open' or ACTIVE_FIGURE is None:
        return
    try:
        source = Path(args[0]).resolve()
        mode = args[1]
        if isinstance(mode, str) and any((c in mode for c in 'wax+')):
            return
        if source.suffix.lower() not in ['.csv', '.json', '.npz', '.npy', '.h5', '.hdf5']:
            return
        if O in source.parents and O / 'tables' not in source.parents:
            return
        if not source.is_file():
            return
        SOURCE_READS.setdefault(ACTIVE_FIGURE, set()).add(str(source))
    except (TypeError, ValueError, OSError):
        pass
sys.addaudithook(record_source_reads)
LAYOUTS = {'figure2': (154, [(17, 15, 66, 29), (108, 15, 66, 19), (108, 35, 66, 9), (17, 65, 43, 28), (76, 65, 43, 28), (135, 65, 39, 28), (22, 112, 86, 8), (22, 121, 86, 8), (22, 131, 86, 13), (132, 112, 42, 32)]), 'figure3': (163, [(12, 12, 44, 33), (72, 12, 44, 33), (132, 12, 44, 33), (16, 67, 43, 34), (74, 67, 43, 34), (132, 67, 43, 34), (16, 122, 43, 31), (74, 122, 43, 31), (132, 122, 43, 31)]), 'figure4': (170, [(7, 12, 82, 32), (97, 12, 32, 32), (145, 12, 31, 32), (16, 59, 45, 45), (74, 59, 45, 45), (132, 59, 45, 45), (58, 114, 88, 2), (16, 136, 45, 26), (74, 136, 45, 26), (132, 136, 45, 26)]), 'figure5': (167, [(7, 12, 105, 36), (132, 19, 44, 22), (18, 67, 40, 32), (81, 67, 94, 32), (8, 121, 59, 38), (92, 125, 36, 31), (140, 125, 36, 31)]), 'supplementary_figure1': (214, [(14, 13, 63, 28), (79, 13, 2, 28), (107, 13, 63, 28), (172, 13, 2, 28), (14, 62, 43, 22), (73, 62, 43, 22), (132, 62, 43, 22), (14, 106, 43, 22), (73, 106, 43, 22), (132, 106, 43, 22), (14, 150, 29, 21), (14, 193, 66, 13), (109, 193, 66, 13), (58, 150, 29, 21), (102, 150, 29, 21), (146, 150, 29, 21)]), 'supplementary_figure2': (209, [(14 + 44 * c, 19 + 48 * r, 29, 28) for r in range(4) for c in range(4)]), 'supplementary_figure3': (120, [(16, 16, 43, 35), (16, 75, 43, 34), (74, 16, 43, 35), (74, 75, 43, 34), (132, 16, 43, 35), (132, 75, 43, 34)]), 'supplementary_figure4': (118, [(16, 16, 43, 33), (74, 16, 43, 33), (132, 16, 43, 33), (16, 79, 66, 29), (108, 79, 66, 29)]), 'supplementary_figure5': (71, [(16, 18, 43, 40), (74, 18, 43, 40), (132, 18, 43, 40)]), 'supplementary_figure6': (161, [(16, 17, 43, 30), (74, 17, 43, 30), (132, 17, 43, 30), (16, 77, 66, 34), (108, 77, 66, 34), (16, 134, 158, 22)]), 'supplementary_figure7': (115, [(16, 17, 66, 31), (108, 17, 66, 31), (16, 75, 66, 30), (108, 75, 66, 30)]), 'supplementary_figure8': (112, [(16, 16, 66, 30), (108, 16, 66, 30), (16, 72, 66, 30), (108, 72, 66, 30)]), 'supplementary_figure9': (118, [(16, 17, 66, 32), (16, 76, 66, 31), (108, 17, 66, 32), (108, 76, 66, 31)]), 'supplementary_figure10': (118, [(16, 16, 66, 32), (108, 16, 66, 32), (16, 76, 66, 31), (108, 76, 66, 31)]), 'supplementary_figure11': (211, [(16, 13, 34, 17), (57, 13, 34, 17), (98, 13, 34, 17), (139, 13, 34, 17), (16, 55, 76, 12), (16, 69, 76, 19), (121, 55, 53, 33), (16, 111, 158, 23), (16, 151, 158, 17), (16, 185, 158, 13)]), 'supplementary_figure12': (118, [(16, 17, 66, 31), (121, 17, 31, 31), (157, 17, 2.4, 31), (16, 77, 66, 30), (108, 77, 66, 30)])}
PANEL_MAP = {'figure2': {0: 'a', 1: 'b', 3: 'c', 4: 'd', 6: 'e', 9: 'f'}, 'figure3': {3: 'd', 5: 'f', 6: 'g', 7: 'h', 8: 'i'}, 'figure4': {2: 'c', 3: 'd', 4: 'e', 5: 'f', 8: 'g', 9: 'h'}, 'figure5': {1: 'b', 2: 'c', 3: 'd', 5: 'f', 6: 'g'}, 'supplementary_figure1': {0: 'a', 2: 'b', 4: 'c', 5: 'd', 6: 'e', 7: 'f', 8: 'g', 9: 'h', 10: 'i', 13: 'j', 14: 'k', 15: 'l', 11: 'm', 12: 'n'}, 'supplementary_figure2': dict(enumerate('abcdefghijklmnop')), 'supplementary_figure3': {0: 'a', 2: 'b', 4: 'c', 1: 'd', 3: 'e', 5: 'f'}, 'supplementary_figure9': {0: 'a', 2: 'b', 1: 'c', 3: 'd'}, 'supplementary_figure11': {0: 'a', 4: 'b', 6: 'c', 7: 'd', 8: 'e', 9: 'f'}, 'supplementary_figure12': {0: 'a', 1: 'b', 3: 'c', 4: 'd'}}
TRANSFORMS = {}

def text(ax, x, y, value, *, size=6.5, color=INK, ha='left', va='center', weight='normal', **kw):
    return ax.text(x, y, value, fontsize=size, color=color, ha=ha, va=va, weight=weight, linespacing=1.35, **kw)

def arrow(ax, a, b, color=MUTED, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=6, linewidth=0.7, color=color, shrinkA=1.7, shrinkB=1.7, **kw))

def box(ax, x, y, w, h, label, *, color=BLUE, face='#f6f8fa', size=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.014', facecolor=face, edgecolor=color, linewidth=0.75))
    text(ax, x + w / 2, y + h / 2, label, ha='center', size=size)

def blank(ax):
    ax.clear()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')

def legend(ax, **kw):
    oldleg = ax.get_legend()
    handles, labels = ax.get_legend_handles_labels()
    if not labels and oldleg is not None:
        handles = oldleg.legend_handles
        labels = [t.get_text() for t in oldleg.get_texts()]
    if oldleg:
        oldleg.remove()
    if labels:
        return ax.legend(handles, labels, frameon=False, fontsize=6.2, handlelength=1.35, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.15, **kw)

def small_ticks(ax, axes='xy'):
    if 'x' in axes and ax.get_xscale() == 'linear' and (not isinstance(ax.xaxis.get_major_locator(), FixedLocator)):
        ax.xaxis.set_major_locator(MaxNLocator(4))
    if 'y' in axes and ax.get_yscale() == 'linear' and (not isinstance(ax.yaxis.get_major_locator(), FixedLocator)):
        ax.yaxis.set_major_locator(MaxNLocator(4))

def ecdf(ax, values, labels, colors, xlabel, *, log_rate=False):
    ax.clear()
    counts = []
    for vals, label, col, ls in zip(values, labels, colors, ['-', '--', ':']):
        arr = np.asarray(vals)
        assert np.all(np.isfinite(arr))
        counts.append(int(arr.size))
        if log_rate:
            arr = np.log10(arr + 0.01)
        x, n = np.unique(arr, return_counts=True)
        y = np.cumsum(n) / arr.size
        ax.step(x, y, where='post', color=col, lw=1.15, label=label, ls=ls)
    ax.set(xlabel=xlabel, ylabel='Cumulative fraction', ylim=(0, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([0, 0.5, 1])
    ax.axhline(0.5, color=LIGHT, lw=0.6, ls='--', zorder=0)
    if log_rate:
        vals = np.array([0, 0.1, 1, 10, 100])
        ax.set_xticks(np.log10(vals + 0.01), ['0', '0.1', '1', '10', '100'])
        ax.set_xlim(left=-2)
    return counts

def gradient_distance(ax):
    cases = pd.read_csv(B.ANALYSIS_DATA / 'active_event_sparse_gradient_contract_cases.csv')
    d = cases[cases.audit == 'recurrent_glif3'].sort_values('window_steps')
    x = d.window_steps.to_numpy(float)
    cosine = d.weight_cosine_similarity.to_numpy(float)
    y = cosine
    assert np.all(cosine <= 1 + 1e-12)
    ax.clear()
    ax.scatter(x, y, s=19, color=PURPLE, edgecolor='white', lw=0.35, zorder=3)
    ax.set(xlabel='Recurrent window (ms)', ylabel='Cosine similarity', xticks=[4, 8, 12, 16], xlim=(2, 18), ylim=(0.6, 1.01))
    ax.set_yticks([0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.1f'))
    return {'n': len(y), 'cosine': cosine.tolist(), 'display': 'cosine similarity; original panel observations; direct scale 0.6–1.01'}

def wiring_workflow(ax):
    blank(ax)
    ax.set_xlim(-0.015, 1.01)
    text(ax, 0.01, 0.98, 'Training', weight='bold', size=6.5, va='top')
    for x, w, label, c in [(0, 0.16, 'Gabor\ninput', ORANGE), (0.215, 0.12, 'LGN', BLUE), (0.39, 0.22, 'V1 patch\n65,536 cells', PURPLE)]:
        box(ax, x, 0.54, w, 0.26, label, color=c, size=6.2)
    arrow(ax, (0.16, 0.67), (0.215, 0.67))
    arrow(ax, (0.335, 0.67), (0.39, 0.67))
    box(ax, 0.68, 0.71, 0.31, 0.19, 'STDP', color=BLUE, size=6.2)
    box(ax, 0.68, 0.41, 0.31, 0.26, 'Spatial\norganization', color=PURPLE, size=6.2)
    arrow(ax, (0.61, 0.71), (0.68, 0.79))
    arrow(ax, (0.61, 0.62), (0.68, 0.53))
    text(ax, 0.01, 0.34, 'Independent evaluation', weight='bold', size=6.5)
    for x, w, label in [(0, 0.24, 'Drifting gratings'), (0.36, 0.25, 'Three states'), (0.72, 0.27, 'L2/3 E maps')]:
        box(ax, x, 0.03, w, 0.19, label, size=6.1)
    arrow(ax, (0.24, 0.12), (0.36, 0.12))
    arrow(ax, (0.61, 0.12), (0.72, 0.12))

def wiring_candidates(ax):
    blank(ax)
    ax.set_aspect('equal')
    center = (0.32, 0.63)
    for r, col, ls in [(0.12, SIGNAL, '-'), (0.27, COMPARISON, '--')]:
        ax.add_patch(Circle(center, r, fc='none', ec=col, lw=0.7, ls=ls))
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            p = (center[0] + r * np.cos(ang), center[1] + r * np.sin(ang))
            ax.plot([center[0], p[0]], [center[1], p[1]], color=col, lw=0.4, alpha=0.45)
            ax.plot(*p, 'o', color=col, ms=2.1)
    ax.plot(*center, 'o', color=INK, ms=3)
    text(ax, 0.69, 0.75, 'Local E', color=SIGNAL, size=6.2)
    text(ax, 0.69, 0.53, 'Broad I', color=COMPARISON, size=6.2)
    text(ax, 0.01, 0.24, '18 of each class / target', size=6.1)
    text(ax, 0.01, 0.1, 'Mean length: 26.5 / 150.5 µm', size=6.0)

def homogeneity(ax):
    null = pd.read_csv(B.ORIENTATION_DATA / 'orientation_spatial_null_summary.csv').set_index('condition')
    keys = ['initial', 'trained', 'finetuned']
    r = null.loc[keys]
    ax.clear()
    yy = np.arange(3)[::-1]
    mean = r.null_mean.to_numpy()
    lo = r.null_q025.to_numpy()
    hi = r.null_q975.to_numpy()
    obs = r.observed_h150.to_numpy()
    for y, m, o in zip(yy, mean, obs):
        ax.plot([m, o], [y, y], color=LIGHT, lw=0.8)
    ax.errorbar(mean, yy, xerr=[mean - lo, hi - mean], fmt='o', mfc='white', mec=MUTED, color=MUTED, ms=3, capsize=2, lw=0.75, label='Spatial null')
    ax.scatter(obs, yy, s=22, c=[MUTED, BLUE, PURPLE], edgecolors='white', lw=0.4, zorder=3, label='Observed')
    ax.set(yticks=yy, yticklabels=['Initial', 'Trained', 'Fine-tuned'], xlabel='Homogeneity', xlim=(-0.01, 0.15), ylim=(-0.45, 2.5))
    ax.tick_params(axis='y', length=0)
    ax.set_xticks([0, 0.05, 0.1, 0.15])
    ax.spines['left'].set_visible(False)
    legend(ax, loc='lower left', bbox_to_anchor=(0, 1.05), ncol=2)

def revise_contents(fig, name):
    ax = fig.axes
    changes = []
    if name == 'figure2':
        _, _, summary, *_ = F.load_component_sources()
        with np.load(F.CIRCUIT_DATA / 'synthetic_recurrent_trace.npz') as z:
            sn = z['nest_spikes'] > 0
            se = z['enactome_spikes'] > 0
            small_exact = float(np.logical_and(sn, se).sum() / np.logical_or(sn, se).sum())
        medium = json.loads((F.NETWORK_DATA / 'summary.json').read_text())
        long_summary = pd.read_csv(B.ANALYSIS_DATA / 'tracking_like_long_v1_fidelity_summary.csv')
        rows = [('F–I counts', f"{100 * summary['fi_exact_spike_count_fraction_all_points']:.3f}%"), ('Synaptic counts', f"{100 * summary['spike_count_exact_fraction']:.0f}%"), ('10-neuron events', f'{100 * small_exact:.0f}%'), ('1,000-neuron events', f"{100 * medium['event_jaccard']:.0f}%"), ('Full V1 count r', f'≥{long_summary.population_10ms_count_correlation.min():.5f}')]
        TRANSFORMS['figure2_summary_from_data'] = dict(rows)
        blank(ax[5])
        text(ax[5], 0, 1.08, 'Agreement with NEST', weight='bold', size=6.7)
        for i, (label, value) in enumerate(rows):
            y = 0.89 - 0.21 * i
            text(ax[5], 0, y, label, size=6.0)
            text(ax[5], 1, y, value, ha='right', weight='bold', size=6.1)
            ax[5].plot([0, 1], [y - 0.095, y - 0.095], color=LIGHT, lw=0.5)
        ax[9].set(xlabel='NEST spikes / 10 ms', ylabel='ENACTOME spikes / 10 ms')
        legend(ax[9], loc='lower left', bbox_to_anchor=(-0.02, 1.01), ncol=2)
        if len(ax[8].lines) >= 2:
            ax[8].lines[1].set_linestyle((0, (3, 2)))
    if name in ('figure3', 'supplementary_figure3'):
        TRANSFORMS[name + '_gradient'] = gradient_distance(ax[3])
        if name == 'figure3':
            factual_csr_panel(ax[0])
            factual_ring_panel(ax[1])
            active_propagation_panel(ax[2])
            for label in ax[2].texts:
                if label.get_text() == 'compact\nindices':
                    label.set_text('compact\nevents')
            for t in ax[1].texts:
                if t.get_text() == 'current slot':
                    t.set_y(t.get_position()[1] + 0.04)
                if t.get_text() == 'write at\nt + delay':
                    t.set_y(t.get_position()[1] - 0.04)
            for t in ax[4].texts:
                if t.get_text() == 'θ':
                    t.set_position((t.get_position()[0] - 0.045, t.get_position()[1] + 0.012))
            costs = pd.read_csv(E.CARTPOLE / 'nominal_metrics_by_seed.csv').pivot(index='seed', columns='condition', values='mean_task_cost')[['frozen', 'stop_gradient', 'full']]
            a = ax[5]
            a.clear()
            a.set_yscale('log')
            values = costs.to_numpy()
            jitter = np.linspace(-0.045, 0.045, len(values))
            for row, offset in zip(values, jitter):
                a.plot(np.arange(3) + offset, row, color='#cdd5dd', lw=0.55, zorder=1)
            for i, col in enumerate([NEUTRAL, COMPARISON, SIGNAL]):
                v = values[:, i]
                a.scatter(i + jitter, v, s=18, color=col, edgecolor='white', lw=0.35, zorder=3)
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                a.vlines(i, q1, q3, color=INK, lw=1.1, zorder=4)
                a.hlines(med, i - 0.13, i + 0.13, color=INK, lw=1.4, zorder=4)
            a.set(xlim=(-0.4, 2.4), ylabel='Held-out task cost')
            a.set_xticks([0, 1, 2], ['Untrained', 'Readout\nonly', 'Recurrent'])
            TRANSFORMS['figure3_paired_cost'] = {'seed': costs.index.tolist(), 'columns': costs.columns.tolist(), 'values': values.tolist(), 'jitter': 'same deterministic horizontal display offset for each seed in all conditions'}
            for t in ax[5].get_xticklabels():
                t.set_rotation(0)
                t.set_ha('center')
    if name == 'figure4':
        wiring_workflow(ax[0])
        wiring_candidates(ax[1])
        homogeneity(ax[7])
        for i in [3, 4, 5]:
            im = ax[i].images[0]
            im.set_cmap(orientation_cmap())
            im.cmap.set_bad('#f5f6f7')
            ax[i].set_xticks([-400, 0, 400])
            ax[i].set_title(['Initial', 'Trained', 'Fine-tuned'][i - 3], pad=4)
        ax[6].set_xlabel('Preferred orientation (°)', labelpad=2)
        legend(ax[2], loc='lower right', ncol=1)
        ax[2].set_yticks([0, 0.5, 1])
        ax[2].set_xlabel('Length (µm)')
        ax[2].set_ylabel('Cumulative fraction', labelpad=1)
        ax[8].set_xlabel('Separation (µm)')
        ax[9].set_xlabel('Smoothing σ (grid units)')
        ax[9].set_ylabel('Pinwheel count')
        legend(ax[8], loc='upper right', ncol=1)
    if name == 'supplementary_figure1':
        im = ax[2].images[0]
        count_error = np.rint(np.asarray(im.get_array()) * 0.6)
        assert set(np.unique(count_error)) <= {0.0, 1.0}
        im.set_data(count_error)
        im.set_norm(BoundaryNorm([-0.5, 0.5, 1.5], 2))
        im.set_cmap(ListedColormap(['#ffffff', ORANGE]))
        im.colorbar.update_normal(im)
        im.colorbar.set_ticks([0, 1])
        im.colorbar.set_label('|Δ count|')
        ax[0].set_ylabel('Cell parameterization')
        ax[0].set_xlabel('Current (pA)')
        ax[2].set_xlabel('Current (pA)')
        for i in range(4, 10):
            ax[i].set_xlabel('Current (pA)')
        ax[10].set_xlabel('Exact counts (%)')
        ax[13].set_xlabel('Cell type (sorted)')
        ax[14].set_xlabel('NEST rheobase (pA)')
        ax[15].set_xlabel('NEST spikes')
        ax[11].set_xlabel('NEST events / cell')
        ax[12].set_xlabel('LGN events / active cell')
        limits = (ax[12].get_xlim(), ax[12].get_ylim())
        for patch in list(ax[12].patches):
            xy = patch.get_xy()
            ax[12].plot(xy[:, 0], np.where(xy[:, 1] > 0, xy[:, 1], np.nan), color=patch.get_edgecolor(), ls=patch.get_linestyle(), lw=patch.get_linewidth(), label=patch.get_label())
            patch.remove()
        ax[12].set_xlim(limits[0])
        ax[12].set_ylim(limits[1])
        legend(ax[12], loc='upper right')
        TRANSFORMS['S1_count_error'] = {'shape': list(count_error.shape), 'count_zero': int((count_error == 0).sum()), 'count_one': int((count_error == 1).sum()), 'conversion': 'abs firing-rate difference × 0.6 s, rounded to exact integer count difference'}
    if name == 'supplementary_figure2':
        for a in ax:
            labs = [t.get_text() for t in a.get_xticklabels()]
            if any((s in ('LGN', 'Input 1') for s in labs)):
                labs = [s.replace('LGN + bg.', 'LGN +\nbg.').replace('Elevated + bg.', 'Elevated\n+ bg.') for s in labs]
                a.set_xticks(a.get_xticks(), labs)
            for t in a.get_xticklabels():
                t.set_rotation(0)
                t.set_ha('center')
        ax[3].set(xlabel='Requested (ms)', ylabel='Delivered (ms)')
        ax[5].set_xlabel('NEST count / neuron')
        ax[10].set_xlabel('Observation (ms)')
        for i in [11, 15]:
            ax[i].set(xlabel='NEST rate (Hz)', ylabel='ENACTOME rate (Hz)')
        ax[14].set_ylabel('10-ms count residual')
        for i, label in [(10, 'Event Jaccard'), (13, 'Correlation')]:
            original = [np.asarray(line.get_ydata(), float).tolist() for line in ax[i].lines if len(line.get_ydata())]
            ax[i].set_ylabel(label)
            ax[i].set_ylim(0.6, 1.01)
            ax[i].set_yticks([0.6, 0.8, 1.0])
            ax[i].yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.1f'))
            TRANSFORMS[f'S2_{i}_agreement'] = {'original_series': original, 'display_factor': 1, 'display': 'original similarity/correlation; direct scale 0.6–1.01'}
        for i in [0, 4, 9, 10, 13, 14, 15]:
            legend(ax[i], loc='best', ncol=1)
    if name == 'supplementary_figure4':
        data = pd.read_csv(E.CARTPOLE / 'nominal_metrics_by_seed.csv')
        pivot = data.pivot(index='seed', columns='condition', values='mean_task_cost')
        for row in pivot[['frozen', 'stop_gradient', 'full']].to_numpy():
            ax[1].plot([0, 1, 2], row, color='#c7d0d7', lw=0.55, zorder=0)
        TRANSFORMS['S4_paired_cost'] = {'n': len(pivot), 'seed': pivot.index.tolist()}
        ax[1].set_xticks([0, 1, 2], ['Untrained', 'Readout', 'Recurrent'])
        for t in ax[1].get_xticklabels():
            t.set_rotation(0)
            t.set_ha('center')
    if name == 'supplementary_figure5':
        heights = [p.get_height() for p in ax[1].patches]
        xx = [p.get_x() + p.get_width() / 2 for p in ax[1].patches]
        assert len(heights) == 3
        for p in list(ax[1].patches):
            p.remove()
        ax[1].plot(xx, heights, 'o-', color=PURPLE, lw=1.1, ms=4)
        ax[1].set_ylim(0, 40)
        for a in [ax[0], ax[2]]:
            a.set_yscale('log')
        ax[1].set_ylabel('Runtime ratio (NEST / ENACTOME)')
        ax[0].set_xlabel('Simulated duration (s)')
        ax[1].set_xlabel('Simulated duration (s)')
        ax[2].set_xlabel('Simulated duration (s)')
    if name == 'supplementary_figure6':
        summary = pd.read_csv(B.ORIENTATION_DATA / 'condition_summary.csv').sort_values('order')
        z = B.load_npz(B.ORIENTATION_DATA / 'per_neuron_metrics.npz')
        keys = summary.condition.tolist()
        labs = summary.label.tolist()
        cols = [MUTED, BLUE, PURPLE]
        for i, field, label, lr in [(3, 'osi', 'OSI', False), (4, 'mean_response_rate_hz', 'Response rate (Hz)', True)]:
            vals = [z[k.replace('_', '__') + '__' + field] for k in keys]
            TRANSFORMS[f'S6_{field}'] = {'n': ecdf(ax[i], vals, labs, cols, label, log_rate=lr)}
            legend(ax[i], loc='lower right', ncol=1)
        ax[3].set_xlim(0, 1)
        for a in [ax[2]]:
            a.set_xticks([0, 1, 2], ['Initial', 'Trained', 'Fine-tuned'])
            for t in a.get_xticklabels():
                t.set_rotation(0)
                t.set_ha('center')
        ax[2].set_ylabel('Candidate weight (%)')
        for t in ax[2].texts:
            if t.get_text().endswith('%') and t.get_position()[0] > 1.8:
                t.set_x(1.85)
                t.set_ha('right')
        blank(ax[5])
        colsx = [0.59, 0.77, 0.95]
        labs = ['Initial', 'Trained', 'Fine-tuned']
        for x, label, col in zip(colsx, labs, [MUTED, BLUE, PURPLE]):
            text(ax[5], x, 1.02, label, ha='center', weight='bold', color=col, size=6.5)
        rows = [('Valid response (%)', 100 * summary.valid_fraction.to_numpy(), '.1f'), ('Silent responses (%)', 100 * summary.silent_fraction.to_numpy(), '.1f'), ('Mean rate, all cells (Hz)', summary.mean_response_rate_hz.to_numpy(), '.2f'), ('Mean OSI, valid cells', summary.mean_osi.to_numpy(), '.3f')]
        for i, (label, vals, fmt) in enumerate(rows):
            y = 0.78 - 0.23 * i
            text(ax[5], 0, y, label, size=6.5)
            for x, v in zip(colsx, vals):
                text(ax[5], x, y, format(v, fmt), ha='center', size=6.5)
            ax[5].plot([0, 1], [y - 0.1, y - 0.1], color=LIGHT, lw=0.5)
    if name == 'supplementary_figure7':
        z = B.load_npz(B.ORIENTATION_DATA / 'paired_orientation_changes.npz')
        keys = ['initial_to_trained', 'trained_to_fine_tuned', 'initial_to_fine_tuned']
        TRANSFORMS['S7_orientation_change'] = {'n': ecdf(ax[1], [z[k] for k in keys], ['Initial → trained', 'Trained → fine-tuned', 'Initial → fine-tuned'], [BLUE, PURPLE, ORANGE], 'Orientation change (°)')}
        ax[1].set_xlim(0, 90)
        ax[1].set_xticks([0, 45, 90])
        legend(ax[1], loc='lower right')
    if name == 'supplementary_figure8':
        histogram = pd.read_csv(B.ORIENTATION_DATA / 'wiring_distance_histogram.csv')
        for i, key in enumerate(['initial', 'trained', 'finetuned']):
            sub = histogram[histogram.condition == key].sort_values('bin_center_um')
            x = sub.bin_center_um.to_numpy()
            a = sub.original_fraction_total_abs_weight.to_numpy()
            b = sub.added_fraction_total_abs_weight.to_numpy()
            mask = x <= 300
            xp = np.r_[x[mask], 300.0]
            aa = np.r_[a[mask], np.interp(300, x, a)]
            bb = np.r_[b[mask], np.interp(300, x, b)]
            ax[i].clear()
            ax[i].fill_between(xp, 0, aa, color='#dce3e7', lw=0)
            ax[i].fill_between(xp, aa, aa + bb, color=BLUE, alpha=0.65, lw=0)
            ax[i].plot(xp, aa + bb, color=INK, lw=0.7)
            ax[i].set(xlim=(0, 300), ylim=(0, 0.255), xlabel='Edge length (µm)', ylabel='Weight fraction / bin', xticks=[0, 100, 200, 300], yticks=[0, 0.1, 0.2])
            ax[i].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax[i].set_title(['Initial', 'Trained', 'Fine-tuned'][i], pad=4)
        ax[0].legend([Patch(facecolor='#dce3e7'), Patch(facecolor=BLUE, alpha=0.65)], ['Allen', 'Added'], loc='upper left', frameon=False, fontsize=6.3)
        ax[3].set_xticks([0, 1, 2], ['Initial', 'Trained', 'Fine-tuned'])
        for t in ax[3].get_xticklabels():
            t.set_rotation(0)
            t.set_ha('center')
    if name == 'figure3':
        ax[3].set_ylabel('All-weight gradient cosine')
    if name == 'supplementary_figure3':
        ax[3].set_ylabel('All-weight gradient cosine')
        ax[1].set_xticks(range(6), ['A1', 'A2', 'A3', 'A4', 'A5', 'A6'])
        ax[1].set_xlabel('Compaction test')
        ax[1].tick_params(axis='x', labelsize=5.2, rotation=0)
        ax[5].set_xticks([0, 1, 2], ['CSR-op.\nweights', 'Active\nsources', 'All network\nweights'])
        ax[5].set_ylabel('Max. gradient relative L2')
        handles, labels = ax[1].get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            handle.set_label({'Active values': 'Active-source gradient', 'Reached weights': 'CSR-weight gradient'}.get(label, label))
        if ax[1].get_legend():
            for t in ax[1].get_legend().get_texts():
                t.set_text({'Active values': 'Active-source gradient', 'Reached weights': 'CSR-weight gradient'}.get(t.get_text(), t.get_text()))
    if name == 'supplementary_figure1':
        ax[10].set_ylabel('GLIF3 parameterizations')
        ax[13].set_xlabel('GLIF3 parameterization\n(sorted)')
    if name == 'supplementary_figure7':
        for a in ax[2:]:
            a.set_xlabel('Smoothing σ (grid units)')
    return changes

def final_style(fig, name):
    for t in fig.findobj(Text):
        t.set_fontfamily(['Liberation Sans', 'DejaVu Sans'])
        t.set_fontsize(7)
        t.set_linespacing(1.3)
    for ax in fig.axes:
        ax.grid(False, which='both')
        ax.tick_params(axis='both', which='both', labelsize=7, direction='out', length=2.2, width=0.6, pad=2)
        ax.xaxis.label.set_fontsize(7)
        ax.yaxis.label.set_fontsize(7)
        ax.xaxis.labelpad = 3
        ax.yaxis.labelpad = 3
        ax.title.set_fontsize(7)
        ax.title.set_fontweight('normal')
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_linewidth(0.65)
            ax.spines[side].set_color(INK)
        if not ax.axison:
            continue
        small_ticks(ax)
        for line in ax.lines:
            if line.get_linewidth() > 1.5:
                line.set_linewidth(1.3)
            if line.get_markersize() > 4.5:
                line.set_markersize(3.5)
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts():
                t.set_fontsize(6.5)
        for axis in [ax.xaxis, ax.yaxis]:
            if isinstance(axis.get_major_formatter(), LogFormatter):
                supermap = str.maketrans('0123456789-+', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺')

                def loglabel(x, pos):
                    if x <= 0:
                        return ''
                    n = np.log10(x)
                    return '10' + str(int(round(n))).translate(supermap) if abs(n - round(n)) < 1e-07 else ''
                axis.set_major_formatter(FuncFormatter(loglabel))
                axis.set_minor_formatter(NullFormatter())
    for ax in fig.axes:
        for t in ax.get_xticklabels():
            if t.get_rotation() != 0:
                t.set_rotation_mode('anchor')

def vectorize(fig, name):
    records = []
    for ax in fig.axes:
        for im in list(ax.images):
            data = np.ma.asarray(im.get_array()).copy()
            assert data.ndim == 2
            nr, nc = data.shape
            l, r, b, t = im.get_extent()
            x = np.linspace(l, r, nc + 1)
            y = np.linspace(b, t, nr + 1)
            if im.origin == 'upper':
                y = y[::-1]
            limits = (ax.get_xlim(), ax.get_ylim())
            cb = getattr(im, 'colorbar', None)
            mesh = ax.pcolormesh(x, y, data, cmap=im.cmap, norm=im.norm, shading='flat', edgecolors='face', linewidth=0.025, antialiased=False, rasterized=False, zorder=im.get_zorder())
            if cb is not None:
                cb.update_normal(mesh)
            im.remove()
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
            records.append({'shape': list(data.shape), 'source_data_sha256': hashlib.sha256(data.filled(np.nan).tobytes() if np.ma.isMaskedArray(data) else data.tobytes()).hexdigest(), 'resampled': False})
    for a in fig.findobj():
        if hasattr(a, 'set_rasterized'):
            a.set_rasterized(False)
    return records

def apply_oxford_spelling(fig):
    from .labels import oxford_text
    for artist in fig.findobj(Text):
        old = artist.get_text()
        new = oxford_text(old)
        if new != old:
            artist.set_text(new)
from matplotlib.colors import to_rgba, hsv_to_rgb
SIGNAL = '#3B6FB6'
COMPARISON = '#C98246'
NEUTRAL = '#777777'

def orientation_cmap():
    hue = np.linspace(0, 1, 257)
    rgb = hsv_to_rgb(np.column_stack([hue, np.full_like(hue, 0.88), np.full_like(hue, 0.94)]))
    rgb[-1] = rgb[0]
    cmap = ListedColormap(rgb, name='orientation_cycle')
    cmap.set_bad('#f2f2f2')
    return cmap
COLOR_MAP = {'#6554a4': SIGNAL, '#6654a5': SIGNAL, '#8065a7': SIGNAL, '#087e8b': NEUTRAL, '#168c88': SIGNAL, '#168880': SIGNAL, '#367fa3': COMPARISON, '#327d9d': COMPARISON, '#397dab': SIGNAL, '#b55760': COMPARISON, '#b84d57': COMPARISON, '#c44e52': COMPARISON, '#d18a22': COMPARISON, '#e07a45': COMPARISON, '#cf8740': COMPARISON, '#d9a66f': COMPARISON, '#8c5a2b': NEUTRAL, '#6c7880': NEUTRAL, '#677984': NEUTRAL, '#80919b': NEUTRAL, '#f7f5fc': '#f5f7fa', '#f2f8fa': '#f5f7fa', '#f1f9fa': '#f5f7fa'}
for module in [B, F.B, E.base, T.base if hasattr(T, 'base') else B]:
    for key, dest in [('ENACTOME', SIGNAL), ('NEST_FIDELITY', NEUTRAL), ('SHUFFLE', COMPARISON), ('TARGET', COMPARISON), ('CURSOR', SIGNAL), ('BLUE', COMPARISON), ('CHEN', COMPARISON), ('REFERENCE', NEUTRAL), ('MUTED', NEUTRAL), ('GREEN', NEUTRAL)]:
        value = getattr(module, key, None)
        if isinstance(value, str) and value.startswith('#'):
            COLOR_MAP[value.lower()] = dest

def recolor(value):
    try:
        rgba = to_rgba(value)
        key = mpl.colors.to_hex(rgba[:3]).lower()
        if key in COLOR_MAP:
            out = to_rgba(COLOR_MAP[key])
            return (*out[:3], rgba[3])
    except (ValueError, TypeError):
        pass
    return value

def unify_palette(fig, name):
    for obj in fig.findobj():
        if isinstance(obj, Line2D):
            for prop in ['color', 'markerfacecolor', 'markeredgecolor']:
                try:
                    getattr(obj, 'set_' + prop)(recolor(getattr(obj, 'get_' + prop)()))
                except (ValueError, TypeError):
                    pass
        elif isinstance(obj, Text):
            obj.set_color(recolor(obj.get_color()))
        elif isinstance(obj, mpl.patches.Patch):
            if obj.get_facecolor()[3] > 0:
                obj.set_facecolor(recolor(obj.get_facecolor()))
            if obj.get_edgecolor()[3] > 0:
                obj.set_edgecolor(recolor(obj.get_edgecolor()))
        elif isinstance(obj, mpl.collections.Collection) and obj.get_array() is None:
            for prop in ['facecolor', 'edgecolor']:
                colors = getattr(obj, 'get_' + prop)()
                if len(colors):
                    getattr(obj, 'set_' + prop)([recolor(c) for c in colors])
    for ax in fig.axes:
        for im in ax.images:
            if name == 'figure4':
                continue
            if name == 'supplementary_figure1' and ax is fig.axes[0]:
                im.set_cmap('Blues')
    targets = []
    if name == 'figure2':
        targets = [fig.axes[9]]
    if name == 'supplementary_figure2':
        targets = [fig.axes[i] for i in [10, 11, 14, 15]]
    for ax in targets:
        groups = [c for c in ax.collections if isinstance(c, PathCollection) and (not c.get_label().startswith('_'))]
        for c, col, marker in zip(groups, [SIGNAL, COMPARISON, NEUTRAL], ['o', 's', '^']):
            c.set_facecolor(col)
            c.set_edgecolor('white')
            ms = mpl.markers.MarkerStyle(marker)
            c.set_paths([ms.get_path().transformed(ms.get_transform())])
        lines = [l for l in ax.lines if not l.get_label().startswith('_')]
        for l, col, ls in zip(lines, [SIGNAL, COMPARISON, NEUTRAL], ['-', '--', ':']):
            l.set_color(col)
            l.set_markerfacecolor(col)
            l.set_markeredgecolor(col)
            l.set_linestyle(ls)
        if ax.get_legend():
            if name == 'figure2':
                legend(ax, loc='lower left', bbox_to_anchor=(0, 1.02), ncol=3)
            else:
                legend(ax, loc='best')
    if name == 'figure4':
        for line in fig.axes[2].lines:
            if line.get_label() == 'Local E':
                line.set_color(SIGNAL)
            elif line.get_label() == 'Broad I':
                line.set_color(COMPARISON)
                line.set_linestyle('--')
        legend(fig.axes[2], loc='lower right')
    if name == 'supplementary_figure7':
        for line in fig.axes[1].lines:
            if line.get_label() == 'Initial → fine-tuned':
                line.set_color(NEUTRAL)
        legend(fig.axes[1], loc='lower right')
    for ax in fig.axes:
        for line in ax.lines:
            if line.get_label() in ['Local E', 'Broad I']:
                line.set_color(SIGNAL if line.get_label() == 'Local E' else COMPARISON)
        for cont in ax.containers:
            if isinstance(cont, mpl.container.BarContainer) and cont.get_label() in ['Local E', 'Broad I']:
                for patch in cont.patches:
                    patch.set_facecolor(SIGNAL if cont.get_label() == 'Local E' else COMPARISON)
        leg = ax.get_legend()
        if leg:
            for t, handle in zip(leg.get_texts(), leg.legend_handles):
                if t.get_text() in ['Local E', 'Broad I']:
                    col = SIGNAL if t.get_text() == 'Local E' else COMPARISON
                    if hasattr(handle, 'set_facecolor'):
                        handle.set_facecolor(col)
                    elif hasattr(handle, 'set_color'):
                        handle.set_color(col)
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_text() in ['Preserved', 'Changed']:
                t.set_color(INK)

def expand_fidelity_examples(fig):
    ax = fig.axes
    fi, _, _, ids, currents, nest_rates, ena_rates = F.load_component_sources()
    lookup = fi.set_index(fi.cell_id.astype(str))
    rheo = np.asarray([float(fi.loc[fi.cell_id.astype(str) == cid, 'rheobase_nest_pA'].iloc[0]) for cid in ids])
    order = np.argsort(rheo, kind='stable')
    chosen = [int(order[k]) for k in [0, len(order) // 3, 2 * len(order) // 3, len(order) - 1]]
    extra = [fig.add_axes([0, 0, 0.1, 0.1]) for _ in range(3)]
    panels = [ax[0]] + extra
    for j, (a, i) in enumerate(zip(panels, chosen)):
        a.clear()
        a.plot(currents, nest_rates[i], color=NEUTRAL, marker='o', mfc='white', mew=0.5, ms=2.2, markevery=5, lw=0.8, label='NEST')
        a.plot(currents, ena_rates[i], color=SIGNAL, ls='--', marker='s', ms=1.8, markevery=5, lw=0.7, label='ENACTOME')
        a.set(xlim=(0, 1000), ylim=(0, max(nest_rates[i].max(), ena_rates[i].max()) * 1.08), xticks=[0, 500, 1000])
        a.set_title(f'Cell model {j + 1}', pad=2)
        if j >= 2:
            a.set_xlabel('Current (pA)')
        else:
            a.tick_params(labelbottom=False)
        if j % 2 == 0:
            a.set_ylabel('Rate (Hz)')
        a.set_yticks([0, round(float(nest_rates[i].max()) / 2 / 10) * 10, math.ceil(float(nest_rates[i].max()) / 10) * 10])
    fig.legend([Line2D([], [], color=NEUTRAL, marker='o', ms=2.5, lw=0.8), Line2D([], [], color=SIGNAL, ls='--', marker='o', ms=2.5, lw=0.8)], ['NEST', 'ENACTOME'], loc='upper left', bbox_to_anchor=(13 / 180, 1 - 5.5 / 151), ncol=2, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=0.8)
    traces = [np.load(B.FIDELITY_DATA / name) for name in ['receptor_trace.npz', 'receptor_high_count.npz']]
    vb2 = fig.add_axes([0, 0, 0.1, 0.1])
    sp2 = fig.add_axes([0, 0, 0.1, 0.1])
    trace_panels = [(ax[1], ax[2], 0, 500), (vb2, sp2, 0, 500)]
    for j, (v, sp, lo, hi) in enumerate(trace_panels):
        z = traces[j]
        v.clear()
        sp.clear()
        mask = (z['time_ms'] >= lo) & (z['time_ms'] <= hi)
        for k, col, ls, yy in [('nest', NEUTRAL, '-', 0.35), ('enactome', SIGNAL, '--', 1.25)]:
            v.plot(z['time_ms'][mask], z[k + '_voltage_mV'][mask], color=col, ls=ls, lw=0.85)
            times = z[k + '_spike_times_ms']
            times = times[(times >= lo) & (times <= hi)]
            sp.vlines(times, yy - 0.24, yy + 0.24, color=col, lw=0.7)
        vals = np.r_[z['nest_voltage_mV'][mask], z['enactome_voltage_mV'][mask]]
        v.set(xlim=(lo, hi), ylim=(min((float(t[k].min()) for t in traces for k in ['nest_voltage_mV', 'enactome_voltage_mV'])) - 3, -35), yticks=[-120, -40], xticks=[0, 250, 500])
        v.tick_params(labelbottom=False)
        v.set_title(f'Neuron {j + 1}', pad=2)
        sp.set(xlim=(lo, hi), ylim=(0, 1.7), yticks=[], xticks=[0, 250, 500], xlabel='Time (ms)' if j == 1 else '')
        sp.spines['left'].set_visible(False)
        v.set_ylabel('Vₘ (mV)')
        if j == 0:
            sp.tick_params(labelbottom=False)
    TRANSFORMS['cell_examples'] = {'a_cell_ids': ids[chosen].tolist(), 'a_rheobase_pA': rheo[chosen].tolist(), 'a_selection': 'four ranks spanning sorted rheobase: 0, N/3, 2N/3, N-1; all 111 remain in S1', 'b_cell_ids': [str(z['cell_id']) for z in traces], 'b_windows_ms': [[0, 500], [0, 500]], 'b_scope': 'two distinct neuron parameterisations under the same deterministic four-receptor stimulus; first retained trace and highest-count parameterisation among all 111, rerun for response contrast; both plotted over the full 0–500 ms simulation in vertically stacked panels'}
for name, (height, rects) in list(LAYOUTS.items()):
    if name.startswith('supplementary_'):
        f = 0.95
        LAYOUTS[name] = (height * f, [(x, t * f, w, h * f) for x, t, w, h in rects])
LAYOUTS['figure2'] = (164, [(15, 17, 29, 14), (113, 18, 25, 25), (113, 45, 25, 7), (17, 77, 43, 25), (76, 77, 43, 25), (135, 77, 39, 25), (22, 124, 86, 7), (22, 132, 86, 7), (22, 141, 86, 13), (132, 124, 42, 30), (61, 17, 29, 14), (15, 43, 29, 14), (61, 43, 29, 14), (153, 18, 24, 25), (153, 45, 24, 7)])
LAYOUTS['figure3'] = (149, [(x, t * 0.9, w, h * 0.9) for x, t, w, h in LAYOUTS['figure3'][1]])
LAYOUTS['figure4'] = (163, [(7, 12, 82, 28), (97, 12, 32, 28), (145, 12, 31, 28), (16, 55, 45, 45), (74, 55, 45, 45), (132, 55, 45, 45), (58, 110, 88, 2), (16, 129, 45, 25), (74, 129, 45, 25), (132, 129, 45, 25)])
LAYOUTS['figure5'] = (155, [(7, 12, 105, 32), (132, 17, 44, 22), (18, 59, 40, 29), (81, 59, 94, 29), (8, 112, 54, 35), (82, 116, 32, 29), (143, 116, 32, 29)])
LAYOUTS['figure2'] = (151, [(15, 14, 29, 13), (113, 14, 64, 10), (113, 25, 64, 3), (17, 70, 43, 24), (76, 70, 43, 24), (135, 70, 39, 24), (22, 113, 86, 7), (22, 121, 86, 7), (22, 130, 86, 13), (132, 113, 42, 30), (61, 14, 29, 13), (15, 40, 29, 13), (61, 40, 29, 13), (113, 38, 64, 10), (113, 49, 64, 3)])
LAYOUTS['figure3'] = (132, [(12, 9.5, 44, 30), (63, 9.5, 37, 30), (107, 9.5, 69, 30), (16, 53, 43, 27), (74, 53, 43, 27), (132, 53, 43, 27), (16, 99, 43, 25), (74, 99, 43, 25), (132, 99, 43, 25)])
LAYOUTS['figure4'] = (158, [(7, 10, 104, 28), (128, 10, 45, 28), (16, 54, 32, 32), (59, 54, 32, 32), (102, 54, 32, 32), (145, 54, 32, 32), (69, 101, 90, 2), (16, 125, 45, 25), (74, 125, 45, 25), (132, 125, 45, 25)])
LAYOUTS['figure5'] = (145, [(7, 10, 105, 30), (132, 15, 44, 22), (18, 54, 40, 28), (81, 54, 94, 28), (8, 103, 47, 33), (86, 107, 29, 29), (148, 107, 29, 29)])
LAYOUTS['supplementary_figure1'] = (191, [(14, 11, 63, 26), (79, 11, 2, 26), (107, 11, 63, 26), (172, 11, 2, 26), (14, 53, 43, 22), (73, 53, 43, 22), (132, 53, 43, 22), (14, 90, 43, 22), (73, 90, 43, 22), (132, 90, 43, 22), (14, 128, 29, 22), (14, 167, 66, 15), (109, 167, 66, 15), (58, 128, 29, 22), (102, 128, 29, 22), (146, 128, 29, 22)])
LAYOUTS['supplementary_figure2'] = (200, [(14 + 44 * c, 17 + 47 * r, 29, 27) for r in range(4) for c in range(4)])
LAYOUTS['supplementary_figure3'] = (105, [(16, 14, 43, 32), (16, 65, 43, 31), (74, 14, 43, 32), (74, 65, 43, 31), (132, 14, 43, 32), (132, 65, 43, 31)])
LAYOUTS['supplementary_figure4'] = (106, [(16, 14, 43, 31), (74, 14, 43, 31), (132, 14, 43, 31), (16, 70, 66, 27), (108, 70, 66, 27)])
LAYOUTS['supplementary_figure5'] = (61, [(16, 15, 43, 36), (74, 15, 43, 36), (132, 15, 43, 36)])
LAYOUTS['supplementary_figure6'] = (145, [(16, 14, 43, 28), (74, 14, 43, 28), (132, 14, 43, 28), (16, 65, 66, 34), (108, 65, 66, 34), (16, 119, 158, 20)])
LAYOUTS['supplementary_figure7'] = (102, [(16, 15, 66, 28), (108, 15, 66, 28), (16, 65, 66, 28), (108, 65, 66, 28)])
LAYOUTS['supplementary_figure8'] = (100, [(16, 14, 66, 28), (108, 14, 66, 28), (16, 62, 66, 28), (108, 62, 66, 28)])
LAYOUTS['supplementary_figure9'] = (105, [(16, 15, 66, 29), (16, 66, 66, 28), (108, 15, 66, 29), (108, 66, 66, 28)])
LAYOUTS['supplementary_figure10'] = (105, [(16, 14, 66, 29), (108, 14, 66, 29), (16, 66, 66, 28), (108, 66, 66, 28)])
LAYOUTS['supplementary_figure11'] = (190, [(16, 12, 34, 17), (57, 12, 34, 17), (98, 12, 34, 17), (139, 12, 34, 17), (16, 48, 76, 12), (16, 62, 76, 18), (121, 48, 53, 32), (16, 97, 158, 23), (16, 133, 158, 18), (16, 164, 158, 14)])
LAYOUTS['supplementary_figure12'] = (104, [(16, 15, 66, 28), (121, 15, 31, 31), (157, 15, 2.4, 31), (16, 65, 66, 28), (108, 65, 66, 28)])

def simplify_marks(fig, name):
    circle = mpl.markers.MarkerStyle('o')
    path = circle.get_path().transformed(circle.get_transform())
    if name == 'supplementary_figure2':
        for i in [10, 13]:
            fig.axes[i].yaxis.set_major_locator(MaxNLocator(3))
        a = fig.axes[3]
        for c, col in zip([c for c in a.collections if isinstance(c, PathCollection)], [COMPARISON, SIGNAL]):
            c.set_facecolor(col)
            c.set_edgecolor('white')
        legend(a, loc='upper left')
        for patch, col in zip(fig.axes[8].patches, [SIGNAL, COMPARISON, NEUTRAL]):
            patch.set_facecolor(col)
        for i in [9, 13]:
            a = fig.axes[i]
            for line, col in zip([l for l in a.lines if not l.get_label().startswith('_')], [SIGNAL, COMPARISON]):
                line.set_color(col)
                line.set_markerfacecolor(col)
                line.set_markeredgecolor(col)
            legend(a, loc='best')
    if name == 'supplementary_figure3':
        mixed_errors = [c for c in fig.axes[2].containers if isinstance(c, mpl.container.ErrorbarContainer) and np.array_equal(np.asarray(c.lines[0].get_xdata(), dtype=float), [1000.0])]
        assert len(mixed_errors) == 1, 'Expected one Mixed 1,000-ms benchmark'
        point, caps, bars = mixed_errors[0].lines
        for line in (point, *caps):
            line.set_color(NEUTRAL)
            line.set_markerfacecolor(NEUTRAL)
        for bar in bars:
            bar.set_color(NEUTRAL)
        for index in [2, 5]:
            a = fig.axes[index]
            collections = [c for c in a.collections if isinstance(c, PathCollection)]
            for c, col in zip(collections, [SIGNAL, COMPARISON, NEUTRAL]):
                c.set_facecolor(col)
                c.set_edgecolor('white')
            leg = a.get_legend()
            if leg:
                for handle, col in zip(leg.legend_handles, [SIGNAL, COMPARISON, NEUTRAL]):
                    if hasattr(handle, 'set_color'):
                        handle.set_color(col)
                    elif hasattr(handle, 'set_facecolor'):
                        handle.set_facecolor(col)
    for obj in fig.findobj():
        if isinstance(obj, Line2D):
            marker = obj.get_marker()
            if marker not in [None, 'None', 'none', '', ' ', '|', '_', 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]:
                obj.set_marker('o')
                if obj.get_markerfacecolor() not in ['none', 'None']:
                    obj.set_markerfacecolor(obj.get_color())
        elif isinstance(obj, PathCollection):
            paths = obj.get_paths()
            if paths and all((len(p.vertices) > 2 for p in paths)):
                obj.set_paths([path])
    for ax in fig.axes:
        for side in ['left', 'bottom']:
            ax.spines[side].set_linewidth(0.55)
            ax.spines[side].set_color('#63707a')
        ax.tick_params(width=0.5, length=2, pad=2)
NEST_COLOR = '#BD6B36'

def factual_csr_panel(ax):
    blank(ax)
    ax.set_aspect('auto')
    from matplotlib.patches import Rectangle
    left, bottom, w, h = (0.28, 0.2, 0.63, 0.58)
    rows, cols = (4, 4)
    for i in range(rows):
        for j in range(cols):
            ax.add_patch(Rectangle((left + j * w / cols, bottom + (rows - i - 1) * h / rows), w / cols, h / rows, fc='#f5f7fa' if i < 2 else 'white', ec='#d5dce2', lw=0.5))
    edges = [(0, 1), (0, 3), (1, 0), (2, 2), (3, 1), (3, 3)]
    for i, j in edges:
        ax.plot(left + (j + 0.5) * w / cols, bottom + (rows - i - 0.5) * h / rows, 'o', ms=3, color=SIGNAL)
    ax.plot([left, left + w], [bottom + h / 2] * 2, color=INK, lw=0.75)
    ax.plot([left + w / 2] * 2, [bottom, bottom + h], color=INK, lw=0.75)
    text(ax, left + w / 4, 0.855, 'r₁', ha='center', size=6.5)
    text(ax, left + 3 * w / 4, 0.855, 'r₂', ha='center', size=6.5)
    text(ax, left - 0.045, bottom + 3 * h / 4, 'd₁', ha='right', size=6.5)
    text(ax, left - 0.045, bottom + h / 4, 'd₂', ha='right', size=6.5)
    text(ax, 0.045, 0.5, 'Delay × source', ha='center', size=6.5, rotation=90, rotation_mode='anchor')
    text(ax, 0.595, 0.08, 'Receptor × target', ha='center', size=6.5)
    text(ax, 0.595, 0.985, 'Fused CSR', ha='center', size=7, va='top')

def factual_ring_panel(ax):
    blank(ax)
    ax.set_aspect('auto')
    from matplotlib.patches import Wedge
    from matplotlib.transforms import Affine2D
    tr = Affine2D().scale(30 / 37, 1).translate(0.5, 0.48) + ax.transAxes
    inner, outer = (0.19, 0.31)
    for i in range(8):
        theta = 90 - i * 45
        ax.add_patch(Wedge((0, 0), outer, theta - 22.5, theta + 22.5, width=outer - inner, facecolor='#e6eef8' if i == 0 else '#f7f8fa', edgecolor='#b8c3cc', lw=0.65, transform=tr))
    for i, col in [(0, SIGNAL), (2, COMPARISON), (3, COMPARISON)]:
        theta = np.deg2rad(90 - i * 45)
        rad = (inner + outer) / 2
        ax.plot(rad * np.cos(theta), rad * np.sin(theta), 'o', ms=3, color=col, transform=tr)
    text(ax, 0.5, 0.97, 'Current slot', ha='center', va='top', size=6.5, color=SIGNAL)
    arrow(ax, (0.5, 0.845), (0.5, 0.79), SIGNAL)
    text(ax, 0.5, 0.07, 'Delayed events', ha='center', size=6.5)
    from matplotlib.path import Path as MplPath
    unit_arc = MplPath.arc(105, 190)
    circle_path = MplPath(unit_arc.vertices[::-1] * 0.36, unit_arc.codes)
    ax.add_patch(FancyArrowPatch(path=circle_path, transform=tr, arrowstyle='-|>', mutation_scale=6, color=SIGNAL, lw=0.8))

def active_propagation_panel(ax):
    blank(ax)
    text(ax, 0.53, 0.985, 'Sparse propagation', ha='center', va='top', size=7)
    for i, x in enumerate([0.035, 0.055, 0.075, 0.095, 0.115]):
        ax.vlines(x, 0.49, 0.67 if i in [0, 3] else 0.56, color=SIGNAL if i in [0, 3] else LIGHT, lw=1.2 if i in [0, 3] else 0.7)
    text(ax, 0.075, 0.37, 'Spikes', ha='center', size=6.2, color=MUTED)
    box(ax, 0.2, 0.45, 0.25, 0.28, 'Compact\nevents', color=SIGNAL, size=6.5)
    box(ax, 0.68, 0.45, 0.3, 0.28, 'Active\nCSR rows', color=NEUTRAL, size=6.5)
    arrow(ax, (0.12, 0.59), (0.2, 0.59), INK)
    arrow(ax, (0.45, 0.59), (0.68, 0.59), INK)
    ax.add_patch(FancyArrowPatch((0.83, 0.44), (0.325, 0.43), connectionstyle='arc3,rad=-.35', arrowstyle='-|>', mutation_scale=6, color=SIGNAL, lw=0.9))
    text(ax, 0.56, 0.14, 'Event-value and weight gradients', ha='center', size=6.2, color=SIGNAL)

def population_count_identity(ax):
    source = B.ANALYSIS_DATA / 'tracking_like_long_v1_temporal_counts.csv'
    table = pd.read_csv(source).sort_values(['seed', 'bin_start_ms']).copy()
    assert len(table) == 300 and table.groupby('seed').size().eq(100).all()
    assert np.allclose(table.bin_end_ms - table.bin_start_ms, 10)
    assert table[['nest_spikes', 'enactome_spikes']].min().min() >= 0
    assert table[['nest_spikes', 'enactome_spikes']].max().max() <= 925
    ax.clear()
    for j, (seed, group) in enumerate(table.groupby('seed', sort=True)):
        ax.scatter(group.nest_spikes, group.enactome_spikes, s=8, color=[SIGNAL, COMPARISON, NEUTRAL][j], marker=['o', 's', '^'][j], alpha=0.78, edgecolors='white', linewidths=0.2, label=f'Input {j + 1}', zorder=3)
    ax.plot([0, 925], [0, 925], color=MUTED, ls='--', lw=0.75, zorder=1)
    ax.set(xlim=(-30, 925), ylim=(-30, 925), xticks=[0, 300, 600, 900], yticks=[0, 300, 600, 900], xlabel='NEST spikes / 10 ms', ylabel='ENACTOME spikes / 10 ms')
    table.to_csv(O / 'tables/figure2f_population_count_pairs.csv', index=False)
    TRANSFORMS['figure2f_count_identity'] = {'source': str(source), 'n': len(table), 'bin_width_ms': 10, 'x': 'nest_spikes', 'y': 'enactome_spikes', 'reference': 'y = x', 'input_seeds': sorted(table.seed.unique().tolist()), 'all_observations_retained': True}

def precision_style(fig, name):
    selected = {'figure2': [0, 1, 2, 3, 4, 6, 8, 10, 11, 12, 13, 14], 'supplementary_figure1': [4, 5, 6, 7, 8, 9, 12], 'supplementary_figure2': [0, 2, 4, 7], 'figure3': [6, 7], 'supplementary_figure5': [0, 2]}.get(name, [])
    for i in selected:
        ax = fig.axes[i]
        for obj in ax.findobj():
            if isinstance(obj, Line2D):
                for prop in ['color', 'markerfacecolor', 'markeredgecolor']:
                    value = getattr(obj, 'get_' + prop)()
                    try:
                        if mpl.colors.to_hex(to_rgba(value)).lower() == NEUTRAL.lower():
                            getattr(obj, 'set_' + prop)(NEST_COLOR)
                    except (ValueError, TypeError):
                        pass
            elif isinstance(obj, mpl.collections.Collection) and obj.get_array() is None:
                for prop in ['facecolor', 'edgecolor']:
                    vals = getattr(obj, 'get_' + prop)()
                    if len(vals):
                        getattr(obj, 'set_' + prop)([to_rgba(NEST_COLOR, c[3]) if mpl.colors.to_hex(c).lower() == NEUTRAL.lower() else c for c in vals])
            elif isinstance(obj, Text) and obj.get_text() == 'NEST':
                obj.set_color(NEST_COLOR)
    for lg in fig.legends:
        for txt, handle in zip(lg.get_texts(), lg.legend_handles):
            if txt.get_text() == 'NEST' and hasattr(handle, 'set_color'):
                handle.set_color(NEST_COLOR)
                if isinstance(handle, Line2D):
                    handle.set_markerfacecolor(NEST_COLOR)
                    handle.set_markeredgecolor(NEST_COLOR)
    if name == 'figure2':
        a = fig.axes[9]
        population_count_identity(a)
        a.tick_params(labelsize=7)
        a.xaxis.label.set_fontsize(7)
        a.yaxis.label.set_fontsize(7)
        a.legend(*a.get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(-0.02, 1.01), ncol=3, handlelength=0.5, columnspacing=0.45, handletextpad=0.2, fontsize=6.2, frameon=False, borderaxespad=0)
    if name == 'figure4':
        cdf = fig.axes[2]
        lo, hi = cdf.get_xlim()
        for ln in cdf.lines:
            x = np.asarray(ln.get_xdata(), float)
            y = np.asarray(ln.get_ydata(), float)
            if x.size > 3 and np.all(np.diff(x) > 0):
                mask = (x >= lo) & (x <= hi)
                xx = x[mask]
                yy = y[mask]
                if x.min() < lo:
                    xx = np.r_[lo, xx]
                    yy = np.r_[np.interp(lo, x, y), yy]
                if x.max() > hi:
                    xx = np.r_[xx, hi]
                    yy = np.r_[yy, np.interp(hi, x, y)]
                ln.set_data(xx, yy)
        a = fig.axes[7]
        vals = pd.read_csv(B.ORIENTATION_DATA / 'orientation_spatial_null_summary.csv').set_index('condition').loc[['initial', 'trained', 'finetuned'], 'observed_h150'].to_numpy()
        for y, value in zip([2, 1, 0], vals):
            a.annotate(f'{value:.3f}', (value, y), xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', fontsize=6.2, color=INK)
        a.set_ylim(-0.45, 2.75)
    if name == 'supplementary_figure2':
        for i in [10, 13]:
            fig.axes[i].set_yticks([0.6, 0.8, 1.0], ['0.6', '0.8', '1.0'])

def configure(output):
    global O
    O = Path(output)
    for folder in ['panels', 'tables', 'qa']:
        (O / folder).mkdir(parents=True, exist_ok=True)
    callbacks.export = None
    for module in [B, F.B]:
        module.save_png = callbacks.save
        module.TABLES = O / 'tables'
        module.FIGURES = O / 'panels'
        module.SUPPLEMENTARY_FIGURES = O / 'panels'
        module.A4_TEXT_WIDTH_IN = 180 / 25.4
        module.FIGURE_FONT_LEVELS_PT = (8, 7, 6)
        module.FIGURE_PAD_IN = 0.05
    for table in (PAPER_DATA / 'tables').glob('*.csv'):
        shutil.copy2(table, O / 'tables' / table.name)
    B.set_style()
    plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 6.5, 'axes.linewidth': 0.65, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': None})
