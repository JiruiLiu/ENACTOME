"""Dispatch finalized figure artists to the active export function."""
from . import schematics
import numpy as np
NAMES = {'fidelity': 'figure2', 'execution': 'figure3', 'orientation': 'figure4', 'tracking': 'figure5', 'cell_fidelity': 'supplementary_figure1', 'circuit_fidelity': 'supplementary_figure2', 'gradients': 'supplementary_figure3', 'cartpole': 'supplementary_figure4', 'v1_performance': 'supplementary_figure5', 'orientation_training': 'supplementary_figure6', 'orientation_controls': 'supplementary_figure7', 'wiring_distance': 'supplementary_figure8', 'tracking_dynamics': 'supplementary_figure9', 'neural_controls': 'supplementary_figure10', 'tracking_timing': 'supplementary_figure11', 'tracking_controls': 'supplementary_figure12'}
export = None

def save(fig, stem, **kwargs):
    name = NAMES[stem]
    if name == 'figure2':
        for ax in fig.axes:
            if any((t.get_text() == 'Agreement with NEST' for t in ax.texts)):
                ax.set_ylim(-0.13, 1)
    if name == 'supplementary_figure2':
        for ax in fig.axes:
            if ax.get_xlabel() == 'Coincidence window (ms)':
                ax.set_xlabel('Observation interval (ms)')
    if name == 'figure3':
        for ax in fig.axes:
            for t in list(ax.texts):
                if 'Held-out task cost' in t.get_text():
                    t.remove()
                    ax.set_ylabel('Held-out task cost')
    if name == 'figure4':
        schematics.orientation(fig.axes[0])
        changes = {'Spike-timing-dependent\nweight updates': 'Spike-timing-dependent\nplasticity (STDP)', 'Slower spatial\norganization update': 'Slower spatial\norganization update'}
        for t in fig.axes[0].texts:
            if t.get_text() in changes:
                t.set_text(changes[t.get_text()])
    if name == 'supplementary_figure6':
        for ax in fig.axes:
            for t in ax.texts:
                if t.get_text() == 'Mean OSI':
                    t.set_text('Mean OSI (valid cells)')
            if ax.get_ylabel() == 'Response rate (Hz)' and ax.get_ylim()[0] < 0:
                ticks = np.array([0, 0.1, 1, 10, 100])
                ax.set_yticks(np.log10(ticks + 0.01), ['0', '0.1', '1', '10', '100'])
    export(fig, name)
