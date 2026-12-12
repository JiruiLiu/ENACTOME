"""Editable orientation and online workflow schematic helpers."""
from . import evidence as base
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def box(ax, x, y, w, h, text, color='#42718C', face='#F4F8FA', fs=6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.012', lw=0.8, ec=color, fc=face))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color='#233645', linespacing=1.18)

def arrow(ax, a, b, color='#69818D', rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=0.8, color=color, shrinkA=2, shrinkB=2, connectionstyle=f'arc3,rad={rad}'))

def orientation(ax):
    ax.clear()
    ax.set(xlim=(-0.18, 1.05), ylim=(-0.08, 1.1))
    ax.axis('off')
    pos = ax.get_position()
    ax.set_position([pos.x0 - 0.065, pos.y0, pos.width + 0.065, pos.height])
    base.panel(ax, 'a', x=0, y=1.21)
    ax.text(-0.17, 1.03, 'Training', fontsize=5.5, color=base.MUTED)
    for x, w, label in [(-0.17, 0.21, 'Gabor\ninput'), (0.1, 0.19, 'LGN'), (0.35, 0.23, 'V1 patch\n65,536 cells')]:
        box(ax, x, 0.56, w, 0.27, label, fs=5.4)
    arrow(ax, (0.04, 0.695), (0.1, 0.695))
    arrow(ax, (0.29, 0.695), (0.35, 0.695))
    box(ax, 0.65, 0.75, 0.4, 0.24, 'Spike-timing-dependent\nweight updates', color=base.BLUE, fs=5.3)
    box(ax, 0.65, 0.41, 0.4, 0.24, 'Slower spatial\norganization update', color=base.ENACTOME, fs=5.3)
    arrow(ax, (0.58, 0.72), (0.65, 0.84))
    arrow(ax, (0.58, 0.64), (0.65, 0.53))
    ax.text(-0.17, 0.34, 'Independent grating evaluation', fontsize=5.5, color=base.MUTED)
    for x, w, label in [(-0.17, 0.28, 'Drifting\ngratings'), (0.24, 0.33, 'Same circuit\nthree states'), (0.72, 0.33, 'L2/3 E\norientation maps')]:
        box(ax, x, -0.01, w, 0.24, label, fs=5.3)
    arrow(ax, (0.11, 0.11), (0.24, 0.11))
    arrow(ax, (0.57, 0.11), (0.72, 0.11))
