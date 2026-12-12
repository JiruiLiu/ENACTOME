"""Render the manuscript data panels from packaged observations."""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.collections import PathCollection,QuadMesh
from matplotlib.ticker import NullLocator,FuncFormatter,FixedLocator,FormatStrFormatter,PercentFormatter
from enactome.paths import PAPER_DATA
from .panels import export_panels
from . import style as source_style, callbacks, tracking
SRC=PAPER_DATA
SOURCE_OUTPUT=None
BLUE,ORANGE,GREY,RED,TEAL='#3B6FB6','#C98246','#777777','#B55760','#5D8E91'
INK,AXIS,GUIDE='#27333B','#63707A','#CCD3DA'
SCALE=183/180
FIGURES={}


def load(name):
    if name in FIGURES:return FIGURES.pop(name)
    if name in tracking.GENERATORS:return tracking.GENERATORS[name]()
    generator={
      'figure2':source_style.F.main_fidelity,'figure3':source_style.E.main_figure,
      'figure4':source_style.B.orientation_figure,
      'supplementary_figure1':source_style.F.component_fidelity,
      'supplementary_figure2':source_style.F.network_fidelity,
      'supplementary_figure3':source_style.B.supplementary_benchmark_and_gradients,
      'supplementary_figure4':source_style.E.supplementary_cartpole,
      'supplementary_figure5':source_style.B.supplementary_long_window_performance,
      'supplementary_figure6':source_style.B.supplementary_wiring_length,
      'supplementary_figure7':source_style.B.supplementary_orientation_robustness,
      'supplementary_figure8':source_style.B.supplementary_wiring_distance_decomposition}[name]
    def capture(fig,key):
        source_style.revise_contents(fig,key)
        if key=='figure2':source_style.expand_fidelity_examples(fig)
        for apply in [source_style.final_style,source_style.unify_palette,source_style.simplify_marks,source_style.precision_style,source_style.vectorize]:apply(fig,key)
        source_style.apply_oxford_spelling(fig)
        fig.set_layout_engine(None)
        FIGURES[key]=fig
    callbacks.export=capture
    source_style.ACTIVE_FIGURE=name
    with mpl.rc_context():
        generator()
    source_style.ACTIVE_FIGURE=None
    fig=FIGURES.pop(name)
    if name=='supplementary_figure3':
        a=fig.axes[1];collections=[c for c in a.collections if isinstance(c,PathCollection)]
        if len(collections)==2:
            values=[np.asarray(c.get_offsets())[:,1].copy() for c in collections];a.clear()
            for v,offset,color,label in zip(values,[-.15,.15],[ORANGE,BLUE],['Active-source gradient','CSR-weight gradient']):a.bar(np.arange(len(v))+offset,v,width=.22,color=color,alpha=.85,edgecolor=color,lw=.45,label=label)
            a.legend()
    return fig

def adopt(fig, ax, rect):
    """Keep the source data transform when moving an axes to the figure canvas."""
    if ax.figure is not fig:
        if hasattr(ax, '_colorbar'):
            ax._remove_method = ax.figure.delaxes
        ax.remove()
        ax._parent_figure = fig
        for artist in ax.findobj():
            artist._parent_figure = fig
        ax.bbox._transform = fig.transSubfigure
        ax.bbox.set_children(ax.bbox._bbox, fig.transSubfigure)
        ax.bbox.invalidate()
        fig.add_axes(ax)
    x, top, w, h = rect
    ax.set_axes_locator(None)
    ax._subplotspec = None
    ax.set_position([x / 193, (220 - top - h) / 220, w / 193, h / 220])
    ax._panel_rect = rect

def source_rect(rect, y_offset=13):
    x, top, w, h = rect
    return (5 + SCALE * x, y_offset + SCALE * top, SCALE * w, SCALE * h)

def legend(ax, loc='upper left', outside=True, labels=None, ncol=None):
    old = ax.get_legend()
    old_location = getattr(ax, '_source_legend_location', None)
    handles, names = ax.get_legend_handles_labels()
    if not names and old is not None:
        handles, names = (list(old.legend_handles), [t.get_text() for t in old.get_texts()])
    if old is not None:
        old.remove()
    if not names:
        return
    names = [str(n).replace('TensorFlow (Chen et al.)', 'TensorFlow').replace('Chen', 'TensorFlow').replace('NEST (CPU)', 'NEST').replace('ENACTOME (A40)', 'ENACTOME') for n in names]
    names = [{'sparse_lgn_only': 'LGN', 'sparse_lgn_bkg': 'LGN + bg.', 'elevated_lgn_bkg': 'Elevated + bg.'}.get(n, n) for n in names]
    if labels is not None:
        names = labels
    if outside:
        locations = list(dict.fromkeys(([old_location] if old_location is not None else []) + [2, 1, 4, 3]))
        renderer = ax.figure.canvas.get_renderer()
        for candidate_location in locations:
            for columns in range(min(ncol or len(names), len(names)), 0, -1):
                result = ax.legend(handles, names, loc=candidate_location, ncol=columns, fontsize=6.2, frameon=False, handlelength=1.35, handletextpad=0.4, columnspacing=0.7, borderaxespad=0.4, borderpad=0.15, labelspacing=0.25)
                box = result.get_window_extent(renderer).padded(2)
                bboxes, lines, offsets = result._auto_legend_data(renderer)
                collision = sum((box.count_contains(line.vertices) + line.intersects_bbox(box, filled=False) for line in lines)) + box.count_contains(offsets) + box.count_overlaps(bboxes)
                if ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1) and (not collision):
                    ax._legend_decision = ('retained' if old_location is not None else 'moved') + ' inside, clear of data and annotations'
                    return result
                result.remove()
    ax._legend_decision = 'outside or explicitly positioned to avoid overlap'
    for columns in range(ncol or len(names), 0, -1):
        kw = dict(loc='lower left', bbox_to_anchor=(0, 1.045)) if outside else dict(loc=loc)
        result = ax.legend(handles, names, ncol=columns, fontsize=6.2, frameon=False, handlelength=1.35, handletextpad=0.4, columnspacing=0.7, borderaxespad=0, borderpad=0.15, labelspacing=0.25, **kw)
        ax.figure.canvas.draw()
        if result.get_window_extent().width <= ax.bbox.width + 0.2:
            break
        result.remove()
    return result

def log_label(value, position):
    if value <= 0:
        return ''
    exponent = np.log10(value)
    if abs(exponent - round(exponent)) > 1e-07:
        return ''
    e = int(round(exponent))
    if -1 <= e <= 3:
        return f'{value:g}'
    return '10' + str(e).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))

def style(ax):
    for side in ['left', 'bottom']:
        ax.spines[side].set_linewidth(0.55)
        ax.spines[side].set_color(AXIS)
    ax.tick_params(which='major', width=0.5, length=2, pad=2, labelsize=6.5)
    ax.tick_params(which='minor', length=0)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    for axis in [ax.xaxis, ax.yaxis]:
        axis.label.set_fontsize(6.5)
        axis.label.set_color(INK)
        axis.offsetText.set_fontsize(6.5)
    if ax.get_yscale() == 'log':
        ax.yaxis.set_major_formatter(FuncFormatter(log_label))
    if ax.get_xscale() == 'log':
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}') if isinstance(ax.xaxis.get_major_locator(), FixedLocator) else FuncFormatter(log_label))
    ax.grid(False)
    for text in ax.findobj(Text):
        text.set_fontfamily(['Liberation Sans', 'DejaVu Sans'])
        if text.get_text().strip():
            text.set_fontsize(6.5)
            s = text.get_text().replace('$^{-1}$', '⁻¹').replace('$^{−1}$', '⁻¹')
            s = s.replace('$V_m$', r'$V_{\mathrm{m}}$').replace('Vₘ', r'$V_{\mathrm{m}}$')
            s = s.replace('Relative L2', 'Relative L₂').replace('relative L2', 'relative L₂')
            text.set_text(s)
    if ax.get_title():
        ax.title.set_fontsize(7)
        ax.title.set_color(INK)
    for line in ax.lines:
        if line.get_linewidth() > 0:
            line.set_linewidth(0.95 if len(line.get_xdata()) > 3 else min(line.get_linewidth(), 0.85))
        if line.get_marker() not in ['', 'None', 'none', None, '|', '_']:
            line.set_markersize(3.2) if line.get_marker() == 'o' else None
        label = line.get_label()
        if label.startswith('_') and len(line.get_xdata()) in [2, 3]:
            colour = mpl.colors.to_rgba(line.get_color())
            if max(colour[:3]) - min(colour[:3]) < 0.12 and max(colour[:3]) > 0.65:
                line.set_color('#BCC7D1' if line.get_linestyle() == '-' else GUIDE)
                line.set_alpha(0.85)
                line.set_linewidth(0.6 if line.get_linestyle() == '-' else 0.5)
    for collection in ax.collections:
        if isinstance(collection, QuadMesh):
            collection.set_edgecolor('face')
            collection.set_linewidth(0.1)
            collection.set_antialiased(False)
        elif isinstance(collection, PathCollection):
            paths = collection.get_paths()
            sizes = collection.get_sizes()
            if paths and min((len(p.vertices) for p in paths)) > 3:
                if sizes.size == 1:
                    pass
                collection.set_linewidth(0.3)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

def configure(name):
    if name == 'supplementary_figure7':
        fig = plt.figure(figsize=(193 / 25.4, 220 / 25.4))
        fig.patch.set_alpha(0)
        raw = load('supplementary_figure10').axes.copy() + load('supplementary_figure12').axes.copy()[:3] + load('supplementary_figure9').axes.copy()[:4]
        rects = [(16, 13, 43, 28), (74, 13, 43, 28), (132, 13, 43, 28), (16, 62, 43, 28), (74, 62, 43, 28), (132, 62, 28, 28), (163, 62, 2, 28), (16, 110, 66, 27), (16, 157, 66, 33), (108, 110, 66, 27), (108, 157, 66, 33)]
        for a, r in zip(raw, rects):
            adopt(fig, a, source_rect(r))
            old = a.get_legend()
            a._source_legend_location = old._loc if old is not None and old._bbox_to_anchor is None else None
            for text in list(a.texts):
                if text.get_text().strip() in list('abcdefghijklmnop'):
                    text.remove()
        panels = {letter: raw[i] for i, letter in [(0, 'a'), (1, 'b'), (2, 'c'), (3, 'd'), (4, 'e'), (5, 'f'), (7, 'g'), (9, 'h'), (8, 'i'), (10, 'j')]}
        return (fig, panels, [list('abc'), list('def'), list('gh')], raw, raw.copy())

    fig = plt.figure(figsize=(193 / 25.4, 220 / 25.4))
    fig.patch.set_alpha(0)
    panel_axes, groups, special, source_axes = ({}, [], [], [])
    if name == 'figure2':
        raw = load(name).axes.copy()
        rects = [(15, 14, 29, 13), (113, 14, 64, 10), (113, 25, 64, 3), (17, 62, 65, 24), (108, 62, 65, 24), None, (22, 99, 86, 7), (22, 107, 86, 7), (22, 116, 86, 13), (132, 99, 42, 30), (61, 14, 29, 13), (15, 36, 29, 13), (61, 36, 29, 13), (113, 34, 64, 10), (113, 45, 64, 3)]
        for i, a in enumerate(raw):
            if rects[i] is not None:
                adopt(fig, a, source_rect(rects[i]))
                source_axes.append(a)
        panel_axes = {l: raw[i] for i, l in [(0, 'a'), (1, 'b'), (3, 'c'), (4, 'd'), (6, 'e'), (9, 'f')]}
        groups = [['c', 'd']]
        special = raw
    elif name == 'figure3':
        raw = load(name).axes.copy()
        rects = {3: (16, 53, 43, 27), 5: (132, 53, 43, 27), 6: (16, 99, 43, 25), 7: (74, 99, 43, 25), 8: (132, 99, 43, 25)}
        for i, rect in rects.items():
            adopt(fig, raw[i], source_rect(rect, 30))
            source_axes.append(raw[i])
        panel_axes = {l: raw[i] for i, l in [(3, 'd'), (5, 'f'), (6, 'g'), (7, 'h'), (8, 'i')]}
        groups = [['g', 'h', 'i']]
        special = raw
    elif name == 'figure4':
        raw = load(name).axes.copy()
        for i, rect in {2: (16, 54, 32, 32), 3: (59, 54, 32, 32), 4: (102, 54, 32, 32), 5: (145, 54, 32, 32)}.items():
            adopt(fig, raw[i], source_rect(rect, 28))
            source_axes.append(raw[i])
        adopt(fig, raw[6], source_rect((69, 101, 90, 2), 25))
        source_axes.append(raw[6])
        for i, rect in {8: (18, 125, 64, 25), 9: (114, 125, 61, 25)}.items():
            adopt(fig, raw[i], source_rect(rect, 20))
            source_axes.append(raw[i])
        panel_axes = {l: raw[i] for i, l in [(2, 'c'), (3, 'd'), (4, 'e'), (5, 'f'), (8, 'g'), (9, 'h')]}
        groups = [['d', 'e', 'f']]
        special = raw
    elif name == 'figure5':
        raw = load(name).axes.copy()
        for i, rect in {1: (18, 66, 52, 26), 2: (83, 66, 27, 26), 3: (122, 66, 53, 26)}.items():
            adopt(fig, raw[i], source_rect(rect, 17))
            source_axes.append(raw[i])
        for i, x in [(5, 82), (6, 143)]:
            adopt(fig, raw[i], (x, 133.5, 43, 43.5))
            source_axes.append(raw[i])
        panel_axes = {l: raw[i] for i, l in [(1, 'b'), (2, 'c'), (3, 'd'), (5, 'f'), (6, 'g')]}
        groups = [['b', 'c', 'd'], ['f', 'g']]
        special = raw
    else:
        number = int(name.replace('supplementary_figure', ''))
        sources = {1: [1], 2: [2], 3: [3, 5], 4: [4], 5: [6, 8], 6: [7], 7: [10, 12], 8: [9], 9: [11]}
        raw = []
        for old in sources[number]:
            raw += load('supplementary_figure' + str(old)).axes.copy()
        if number == 4:
            raw = [raw[i] for i in [0, 2, 3, 4]]
        if number == 7:
            raw = raw[:7]
        if number == 5:
            raw = raw[:5] + [raw[9]] + raw[6:9]
        if number == 6:
            raw += [load('figure4').axes[7]]
        layouts = {1: [(14, 10, 63, 25), (79, 10, 2, 25), (107, 10, 63, 25), (172, 10, 2, 25), (14, 49, 43, 21), (73, 49, 43, 21), (132, 49, 43, 21), (14, 83, 43, 21), (73, 83, 43, 21), (132, 83, 43, 21), (14, 117, 29, 21), (14, 155, 66, 14), (109, 155, 66, 14), (58, 117, 29, 21), (102, 117, 29, 21), (146, 117, 29, 21)], 2: [(14 + 44 * c, 16 + 45 * r, 29, 25) for r in range(4) for c in range(4)], 3: [(16, 12, 43, 28), (16, 55, 43, 28), (74, 12, 43, 28), (74, 55, 43, 28), (132, 12, 43, 28), (132, 55, 43, 28), (16, 98, 43, 28), (74, 98, 43, 28), (132, 98, 43, 28)], 4: [(16, 12, 66, 28), (108, 12, 66, 28), (16, 60, 66, 28), (108, 60, 66, 28)], 5: [(16 + 58 * c, [12, 55, 98][r], 43, 27) for r in range(3) for c in range(3)], 6: [(16, 15, 66, 28), (108, 15, 66, 28), (16, 62, 43, 35), (76, 62, 43, 35), (136, 62, 43, 35)], 7: [(16, 13, 43, 28), (74, 13, 43, 28), (132, 13, 43, 28), (16, 62, 43, 28), (74, 62, 43, 28), (132, 62, 28, 28), (163, 62, 2, 28)], 8: [(16, 12, 66, 27), (16, 54, 66, 29), (108, 12, 66, 27), (108, 54, 66, 29)], 9: [(16 + 41 * c, 10, 34, 17) for c in range(4)] + [(16, 41, 76, 29), (16, 54, 76, 16), (121, 41, 53, 29), (16, 81, 158, 21), (16, 107, 158, 20), (16, 132, 158, 18)]}
        for a, rect in zip(raw, layouts[number]):
            adopt(fig, a, source_rect(rect))
            source_axes.append(a)
        maps = {1: {0: 'a', 2: 'b', 4: 'c', 5: 'd', 6: 'e', 7: 'f', 8: 'g', 9: 'h', 10: 'i', 13: 'j', 14: 'k', 15: 'l', 11: 'm', 12: 'n'}, 3: {0: 'a', 2: 'b', 4: 'c', 1: 'd', 3: 'e', 5: 'f', 6: 'g', 7: 'h', 8: 'i'}, 7: {0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e', 5: 'f'}, 8: {0: 'a', 2: 'b', 1: 'c', 3: 'd'}, 9: {0: 'a', 4: 'b', 6: 'c', 7: 'd', 8: 'e', 9: 'f'}}
        mapping = maps.get(number, dict(enumerate('abcdefghijklmnop'[:len(raw)])))
        panel_axes = {l: raw[i] for i, l in mapping.items()}
        rows = {1: ['ab', 'cde', 'fgh', 'ijkl', 'mn'], 2: ['abcd', 'efgh', 'ijkl', 'mnop'], 3: ['abc', 'def', 'ghi'], 4: ['ab', 'cd'], 5: ['abc', 'def', 'ghi'], 6: ['ab', 'cde'], 7: ['abc', 'def'], 8: ['ab', 'cd'], 9: ['c']}
        groups = [list(s) for s in rows[number] if len(s) > 1]
        special = raw
    for a in source_axes:
        old_legend = a.get_legend()
        a._source_legend_location = old_legend._loc if old_legend is not None and old_legend._bbox_to_anchor is None else None
        for t in list(a.texts):
            if t.get_text().strip() in list('abcdefghijklmnop'):
                t.remove()
    return (fig, panel_axes, groups, special, source_axes)

def revise(name, fig, panels, raw):
    rebuilt = []
    if name == 'figure2':
        for i, identifier in zip([0, 10, 11, 12], ['464198958', '517645929', '488419491', '478828646']):
            raw[i].set_title('Model ' + identifier, pad=3)
            for line in raw[i].lines:
                if line.get_label() == 'NEST':
                    line.set_markerfacecolor('white')
                    line.set_markeredgewidth(0.6)
                elif line.get_label() == 'ENACTOME':
                    pass
        for i, identifier in [(1, '318808427'), (13, '478412623')]:
            raw[i].set_title('Neuron ' + identifier, pad=3)
        for i in [0, 1, 3, 4, 8, 10, 11, 12, 13]:
            for line in raw[i].lines:
                if line.get_label() == 'ENACTOME' and len(line.get_xdata()) > 100:
                    line.set_linestyle('--')
        fig.legend([Line2D([], [], color=ORANGE, marker='o', mfc='white', ms=3), Line2D([], [], color=BLUE, marker='o', ms=3)], ['NEST', 'ENACTOME'], loc='upper left', bbox_to_anchor=(18 / 193, 1 - 13 / 220), ncol=2, frameon=False, fontsize=6.2, handlelength=1.3, columnspacing=0.8)
        for i in [0, 10, 11, 12]:
            if raw[i].get_legend():
                raw[i].get_legend().remove()
        raw[9].set_aspect('equal', adjustable='box')
    elif name == 'figure3':
        a = panels['d']
        a.set_ylim(0.9993, 1.00003)
        a.set_yticks([0.9993, 0.9995, 0.9997, 0.9999, 1])
        a.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
        a.set_ylabel('Gradient cosine similarity')
        a.axhline(1, color=GREY, lw=0.55, ls='--', zorder=0)
        for l in ['g', 'h']:
            panels[l].set_xticks([1, 1.5, 2])
            panels[l].set_xlabel('Biological duration (s)')
        panels['g'].set_ylabel('Input preparation time (s)')
        panels['h'].set_ylabel('Simulation time (s)')
        panels['i'].set(xlabel='Optimization window (ms)', ylabel='Training-step time (s)')
        panels['i'].set_xticks([25, 50, 100])
    elif name == 'figure4':
        for line in panels['c'].lines:
            if line.get_label() == 'Local E':
                line.set_color(RED)
            elif line.get_label() == 'Broad I':
                line.set_color(BLUE)
            elif len(line.get_xdata()) == 2:
                line.set_color(ORANGE)
                line.set_linewidth(0.6)
        panels['g'].set(xticks=[0, 100, 200, 300], ylim=(-0.45, 1), yticks=[-0.4, 0, 0.4, 0.8])
        a = panels['h']
        a.clear()
        df = pd.read_csv(SRC / 'orientation/candidate_weight_by_source_class.csv')
        keys = ['initial', 'trained', 'finetuned']
        values = np.array([[100 * df.loc[(df.condition == k) & (df.source_class == cl), 'fraction_total_recurrent_abs_weight'].iloc[0] for k in keys] for cl in ['excitatory', 'inhibitory']])
        a.bar(range(3), values[0], width=0.5, color=RED, label='Local E')
        a.bar(range(3), values[1], bottom=values[0], width=0.5, color=BLUE, label='Broad I')
        a.set(xticks=range(3), xticklabels=['Initial', 'Trained', 'Fine-tuned'], ylim=(0, 70), ylabel='Share of total absolute\nrecurrent weight (%)')
        for i, value in enumerate(values.sum(0)):
            a.text(i, value + 1.4, f'{value:.1f}%', ha='center', va='bottom')
        rebuilt.append('h: source-class weight fractions')
        for a in [panels['d'], panels['e'], panels['f']]:
            mesh = a.collections[0]
            assert np.allclose(mesh.cmap(0.0), mesh.cmap(1.0)), 'Orientation LUT must remain cyclic'
        raw[6].spines[['top', 'right', 'left', 'bottom']].set_linewidth(0.4)
    elif name == 'figure5':
        a = panels['b']
        a.set_aspect('equal', adjustable='box')
        for line in a.lines:
            x, y = (np.asarray(line.get_xdata()), np.asarray(line.get_ydata()))
            if len(x) < 100:
                continue
            a.plot(x[0], y[0], marker='o', ms=3, mfc='white', mec=line.get_color(), lw=0)
            a.plot(x[-1], y[-1], marker='s', ms=3, mfc=line.get_color(), mec='white', mew=0.35, lw=0)
        a = panels['d']
        for t in list(a.texts):
            if t.get_text().strip() in ['Service', 'Action\nlatency', 'Action latency']:
                t.remove()
        a.set_yticks([0.77], ['Components'])
        a.text(0.015, 0.3, 'Total', transform=a.get_yaxis_transform(), ha='left', va='center', fontsize=6.5)
        for l in ['f', 'g']:
            panels[l].set_yticks([2, 1, 0], ['#1', '#2', '#3'])
            panels[l].set_ylabel('')
            for line in panels[l].lines:
                if line.get_transform() is panels[l].transData:
                    line.set_color('#A6B6C3')
                    line.set_alpha(1)
                    line.set_linewidth(0.8)
        panels['f'].set_ylabel('Rewired graph')
    elif name == 'supplementary_figure1':
        raw[3].set_ylabel('|Δ spike count|')
        selected = pd.read_csv(SOURCE_OUTPUT / 'tables/fi_curves.csv').cell_id.drop_duplicates().astype(str).tolist()
        assert len(selected) == 6
        for a, identifier in zip(raw[4:10], selected):
            a.set_title('Model ' + identifier, pad=3)
            for line in a.lines:
                if line.get_label() == 'NEST':
                    line.set_markerfacecolor('white')
                    line.set_markeredgewidth(0.6)
                elif line.get_label() == 'ENACTOME':
                    pass
        panels['i'].set_xlabel('Current levels with\nidentical counts (%)')
        panels['i'].set_ylabel('Parameterizations')
        panels['j'].set_xlabel('GLIF3 parameterization\n(sorted)')
        for l in ['k', 'l']:
            a = panels[l]
            a.set_aspect('equal', adjustable='box')
    elif name == 'supplementary_figure2':
        a = panels['i']
        xx = np.array([p.get_x() + p.get_width() / 2 for p in a.patches])
        yy = np.array([p.get_height() for p in a.patches])
        for p in list(a.patches):
            p.remove()
        a.scatter(xx, yy, s=12, c=[BLUE, ORANGE, GREY], zorder=3)
        a.set_ylim(-1.2, 0.25)
        a.set_yticks([-1, 0])
        a.axhline(0, color=GUIDE, lw=0.6, zorder=0)
        for x, y in zip(xx, yy):
            a.annotate(f'{y:.0f}'.replace('-', '−'), (x, y), xytext=(0, 5), textcoords='offset points', ha='center')
        rebuilt.append('i: zero and non-zero count differences retained exactly')
        for l in ['j', 'k', 'n']:
            a = panels[l]
            values = np.concatenate([np.asarray(line.get_ydata(), float) for line in a.lines if len(line.get_ydata()) > 2])
            lower = float(values.min())
            span = max(1 - lower, 0.000001 if l == 'j' else 0.0001)
            a.set_ylim(lower - span * 0.13, 1 + span * 0.13)
            a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
            a.yaxis.set_major_formatter(FormatStrFormatter('%.4f' if l != 'j' else '%.6f'))
            a.axhline(1, color=GUIDE, lw=0.55, ls='--', zorder=0)
        panels['f'].text(0.03, 0.96, 'Point size:\nneuron count', transform=panels['f'].transAxes, ha='left', va='top', fontsize=6.2)
        a = panels['o']
        lines = [l for l in a.lines if len(l.get_xdata()) > 10]
        rect = a._panel_rect
        a.remove()
        for i, line in enumerate(lines):
            small = fig.add_axes([0, 0, 1, 1])
            adopt(fig, small, (rect[0], rect[1] + i * rect[3] / 3, rect[2], rect[3] / 3 - 1.1))
            small.plot(line.get_xdata(), line.get_ydata(), color=[BLUE, ORANGE, GREY][i], lw=0.8)
            small.set_xlim(a.get_xlim())
            small.set_ylim(a.get_ylim())
            small.axhline(0, color=GUIDE, lw=0.4)
            small.set_yticks([-20, 20])
            small.tick_params(labelbottom=i == 2)
            if i == 1:
                small.set_ylabel('10-ms count residual')
            if i == 2:
                small.set_xlabel('Time (ms)')
            small.text(0.02, 0.9, 'Input ' + str(i + 1), transform=small.transAxes, fontsize=5.8, va='top')
            style(small)
            if i == 0:
                panels['o'] = small
        rebuilt.append('o: all three source residual series split into shared-scale rows')
    elif name == 'supplementary_figure3':
        panels['a'].set_xlabel('Process launch')
        panels['c'].set_ylabel('Training-step time (s)')
        panels['d'].set_xticks(range(6), ['A1', 'A2', 'A3', 'A4', 'A5', 'A6'])
        panels['d'].set_xlabel('Compaction test')
        panels['d'].set_yscale('linear')
        panels['d'].set_ylim(0, 0.0006)
        panels['d'].set_yticks([0, 0.0002, 0.0004, 0.0006], ['0', '2', '4', '6'])
        panels['d'].set_ylabel(r'Relative $L_2$ error ($\times 10^{-4}$)')
        a = panels['e']
        a.set_ylim(0.9993, 1.00003)
        a.set_yticks([0.9993, 0.9995, 0.9997, 0.9999, 1])
        a.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
        a.set_ylabel('Gradient cosine similarity')
        a.axhline(1, color=GUIDE, ls='--', lw=0.55, zorder=0)
        panels['f'].set_xticks([0, 1, 2], ['CSR-op.\nweights', 'Active\nsources', 'All weights\n(recurrent\ntests)'])
        panels['f'].set_ylabel('Max. relative $L_2$ error')
        old = panels['d'].get_legend()
        if old:
            for t in old.get_texts():
                t.set_text({'Active values': 'Active-source gradient', 'Reached weights': 'CSR-weight gradient'}.get(t.get_text(), t.get_text()))
        for c in panels['d'].collections:
            c.set_label({'Active values': 'Active-source gradient', 'Reached weights': 'CSR-weight gradient'}.get(c.get_label(), c.get_label()))
        for l in ['g', 'i']:
            panels[l].set_xticks([1, 1.5, 2])
        for l in 'ghi':
            panels[l].set_xlabel('Simulated duration (s)')
    elif name == 'supplementary_figure4':
        panels['b'].text(0.78, 12.1, '12° boundary', ha='right', va='bottom', color=GREY, fontsize=6.2)
        for l in ['c', 'd']:
            panels[l].set_xticks([0, 0.12, 0.24, 0.36, 0.48])
            panels[l].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    elif name == 'supplementary_figure5':
        panels['a'].set_ylim(bottom=0)
        panels['a'].set_yticks([0, 2, 4, 6])
        for a in [panels['a'], panels['b']]:
            a.set_xticks([1, 4, 8, 12, 14])
        for patch in panels['f'].patches[:3]:
            patch.set_facecolor(RED)
        for patch in panels['f'].patches[3:]:
            patch.set_facecolor(BLUE)
        panels['f'].set_xticks([0, 1, 2], ['Initial', 'Trained', 'Fine-tuned'])
        panels['f'].set_ylabel('Weight fraction')
        histogram = pd.read_csv(SRC / 'orientation/wiring_distance_histogram.csv')
        for letter, key, title in zip('ghi', ['initial', 'trained', 'finetuned'], ['Initial', 'Trained', 'Fine-tuned']):
            a = panels[letter]
            sub = histogram[histogram.condition == key].sort_values('bin_left_um')
            edges = np.r_[sub.bin_left_um.to_numpy(), sub.bin_right_um.iloc[-1]]
            source = sub.original_fraction_total_abs_weight.to_numpy()
            added = sub.added_fraction_total_abs_weight.to_numpy()
            a.clear()
            a.stairs(source, edges, baseline=0, fill=True, color='#AEBFCB', lw=0, label='Allen')
            a.stairs(source + added, edges, baseline=source, fill=True, color=ORANGE, lw=0, alpha=0.8, label='Added')
            a.stairs(source + added, edges, color=AXIS, lw=0.45)
            a.set(xlim=(0, 300), ylim=(0, 0.255), xlabel='Edge length (µm)', ylabel='Weight fraction / bin', xticks=[0, 100, 200, 300], yticks=[0, 0.1, 0.2])
            a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            a.set_title(title, pad=4)
        rebuilt.append('g–i: exact source 5-µm bin fractions, all bins retained and source 0–300 µm viewport')
    elif name == 'supplementary_figure6':
        for l in ['c', 'd']:
            panels[l].set_xlabel(r'Smoothing $\sigma$ (grid units)')
        a = panels['e']
        a.clear()
        r = pd.read_csv(SRC / 'orientation/orientation_spatial_null_summary.csv')
        yy = [2, 1, 0]
        mean = r.null_mean.to_numpy()
        lo = r.null_q025.to_numpy()
        hi = r.null_q975.to_numpy()
        obs = r.observed_h150.to_numpy()
        a.errorbar(mean, yy, xerr=[mean - lo, hi - mean], fmt='|', color=GREY, ms=5, capsize=2, lw=1, label='Spatial null (95%)', zorder=2)
        a.scatter(obs, yy, s=22, c=[GREY, ORANGE, BLUE], edgecolors='white', lw=0.3, zorder=3, label='Observed')
        a.set(xlim=(-0.005, 0.25), ylim=(-0.45, 2.65), yticks=yy, yticklabels=['Initial', 'Trained', 'Fine-tuned'], xticks=[0, 0.1, 0.2], xlabel='Homogeneity')
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y', length=0)
        for x, y in zip(obs, yy):
            a.annotate(f'{x:.3f}', (x, y), xytext=(0, 6), textcoords='offset points', ha='center')
        rebuilt.append('e: observed values and the same 250-permutation mean/95% intervals, connectors removed')
    elif name == 'supplementary_figure7':
        for l in ['a', 'b', 'c']:
            panels[l].set_xticks([0, 1], ['Intact', 'Rewired'])
        panels['d'].set_xticks([0, 1, 2], ['Active', 'Towards', 'Away'])
        panels['d'].set_ylim(0, 102)
        panels['d'].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        panels['f'].set_title('Edge-fraction change\n(p.p.)', pad=5, fontsize=6.5)
        raw[6].set_ylabel('')
    elif name == 'supplementary_figure8':
        panels['a'].set_xticks([0, 1, 2], ['Edge', 'Mid-field', 'Interior'])
        for t in list(panels['a'].texts):
            if t.get_text() in ['Intact V1', 'Rewired V1', 'Fixed cursor']:
                t.remove()
        for item in list(panels['a'].lines) + list(panels['a'].containers):
            item.set_label({'Intact': 'Intact V1', 'Global-degree': 'Rewired V1', 'No action': 'Fixed cursor'}.get(item.get_label(), item.get_label()))
        panels['c'].set_xlabel('Cursor lag (ms)')
        a = panels['d']
        lines = list(a.lines)
        rect = a._panel_rect
        a.remove()
        for k, action in enumerate(['toward', 'away']):
            small = fig.add_axes([0, 0, 1, 1])
            adopt(fig, small, (rect[0], rect[1] + k * (rect[3] + 3.5) / 2, rect[2], (rect[3] - 3.5) / 2))
            for line in lines:
                if line.get_label().endswith(action):
                    small.plot(line.get_xdata(), line.get_ydata(), color=BLUE if line.get_label().startswith('Intact') else ORANGE, lw=1, marker='o', ms=line.get_markersize(), label='Intact V1' if line.get_label().startswith('Intact') else 'Rewired V1')
            small.set(xlim=a.get_xlim(), ylim=(0, 100), yticks=[0, 50, 100], ylabel='Towards' if k == 0 else 'Away')
            small.set_xticks(a.get_xticks(), [t.get_text() for t in a.get_xticklabels()])
            small.tick_params(labelbottom=k == 1)
            small.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            if k == 1:
                small.set_xlabel('Pre-action error (px)')
            style(small)
            if k == 0:
                panels['d'] = small
        rebuilt.append('d: all four source action-fraction series retained in two shared-scale rows')
    elif name == 'supplementary_figure9':
        for i, a in enumerate(raw[:4]):
            c = a.collections[0]
            offset = np.asarray(c.get_offsets())
            colour = c.get_facecolors()
            assert len(offset) == 1
            target = np.asarray(a.patches[0].center)
            c.set_visible(False)
            a.patches[0].set_linewidth(0.6)
            a.scatter(target[0], target[1], marker='+', color=ORANGE, s=20, lw=0.8, zorder=4)
            a.scatter(offset[0, 0], offset[0, 1], marker='o', facecolors='none', edgecolors=BLUE, s=c.get_sizes(), lw=0.9, zorder=5)
            for spine in a.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.45)
                spine.set_color(GUIDE)
            a.set_xticks([])
            a.set_yticks([])
            for t in list(a.texts):
                if 'target / cursor' in t.get_text():
                    t.remove()
        raw[3].legend([Line2D([], [], color=ORANGE, marker='+', ls='none'), Line2D([], [], color=BLUE, marker='o', mfc='none', ls='none')], ['Target', 'Cursor'], fontsize=6.2, ncol=2, loc='upper right', bbox_to_anchor=(1, -0.03), frameon=False, handlelength=0.6, columnspacing=0.7)
        rebuilt.append('a: both source positions retained, distinct markers reveal coincident positions')
        raw[4].text(1.025, 20, '20 px', transform=raw[4].get_yaxis_transform(), ha='left', va='center', fontsize=6.2, color=GREY)
        for i in [7, 8, 9]:
            a = raw[i]
            a.set_xticks([0, 0.5, 1, 1.5, 2, 2.5])
            a.tick_params(labelbottom=i == 9)
            a.set_xlabel('Time (s)' if i == 9 else '')
            for c in a.collections:
                if isinstance(c, PathCollection):
                    c.set_linewidth(0.65 if i < 9 else 0.45)
                    c.set_alpha(1)
    if name == 'supplementary_figure7':
        behavior = {a: panels[b] for a, b in zip('abcd', 'ghij')}
        rebuilt += revise('supplementary_figure8', fig, behavior, raw[7:])
        panels['j'] = behavior['d']
    return rebuilt
def add_statistics(name, panels):
    tests = pd.read_csv(PAPER_DATA / 'tracking/statistical_tests.csv')
    mapping = {'figure5': {'c': 'Fig5c'}, 'supplementary_figure7': dict(zip('abc', ['S7a', 'S7b', 'S7c']))}.get(name, {})
    for letter, key in mapping.items():
        row = tests[tests.panel == key].iloc[0]
        a = panels[letter]
        p = row.p_holm4
        mark = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        transform = a.get_xaxis_transform()
        a.plot([0, 0, 1, 1], [1.01, 1.05, 1.05, 1.01], transform=transform, color=INK, lw=0.65, clip_on=False)
        a.text(0.5, 1.075, mark, transform=transform, ha='center', va='bottom', fontsize=7)


def build(name,output):
    internal='supplementary_figure9' if name=='supplementary_figure8' else name
    fig,panels,groups,raw,source_axes=configure(internal)
    for axis in source_axes:style(axis)
    revise(internal,fig,panels,raw)
    for axis in fig.axes:
        if axis not in source_axes:style(axis)
        for text in axis.get_xticklabels():text.set_rotation(0);text.set_ha('center')
    if internal=='supplementary_figure5':
        for letter in ['d','e']:
            for line,color in zip(panels[letter].lines[:3],[GREY,ORANGE,BLUE]):line.set_color(color);line.set_linestyle('-');line.set_linewidth(1.2)
    for letter,axis in panels.items():
        if internal=='figure2' and letter=='a':continue
        if internal=='supplementary_figure1' and letter in 'cdefgh':
            if letter=='c':legend(axis,outside=False,loc='lower right',ncol=1)
            elif axis.get_legend():axis.get_legend().remove()
        elif internal=='supplementary_figure5' and letter in 'defghi':
            if letter=='g':legend(axis,outside=False,loc='upper right',ncol=1)
            elif letter in 'df':legend(axis,ncol=3 if letter=='d' else 2)
            elif axis.get_legend():axis.get_legend().remove()
        elif internal=='figure4' and letter=='c':legend(axis,outside=False,loc='lower right',ncol=1)
        elif internal=='figure4' and letter=='g':legend(axis,outside=False,loc='upper right',ncol=1)
        elif internal=='figure5' and letter=='d':
            axis.legend(loc='lower left', bbox_to_anchor=(0, 1.045), ncol=5,
                        fontsize=6.2, frameon=False, handlelength=1.35, handletextpad=0.4,
                        columnspacing=0.7, borderaxespad=0)
        elif internal=='supplementary_figure6' and letter=='e':legend(axis,ncol=1)
        else:legend(axis)
    if internal=='figure3':panels['f'].set_ylim(bottom=.1)
    add_statistics(internal,panels)
    axes=list(fig.axes);mapping={axes.index(a):letter for letter,a in panels.items()}
    grouped=None;colorbar=None
    if name=='figure2':grouped={letter:[axes.index(raw[i]) for i in indices] for letter,indices in {'a':[0,10,11,12],'b':[1,2,13,14],'c':[3],'d':[4],'e':[6,7,8],'f':[9]}.items()}
    if name=='figure4':
        colorbar=axes.index(raw[6]);grouped={letter:[axes.index(axis)] for letter,axis in panels.items()}
        for letter in 'def':grouped[letter].append(colorbar)
    for letter,axis in panels.items():
        x,t,w,h=axis._panel_rect
        axis.text((x-10*SCALE)/193,1-(t-8)/220,letter,transform=fig.transFigure,fontsize=12,weight='bold',va='top',gid='panel-letter')
    export_panels(fig,name,mapping,output,groups=grouped,colorbar_index=colorbar,diagnostics_output=SOURCE_OUTPUT)
    plt.close('all')
    print('Rendered:',name,flush=True)
