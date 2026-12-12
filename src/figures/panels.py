"""Export manuscript-letter panels directly from their Matplotlib artists."""
import json
from pathlib import Path

import numpy as np
from matplotlib.transforms import Bbox


def export_panels(fig, name, mapping, output, dpi=600, *, groups=None,
                  colorbar_index=None, diagnostics_output=None):
    """Keep all axes belonging to a panel, including traces and colourbars."""
    output = Path(output)
    destination = output / "panels" / name
    destination.mkdir(parents=True, exist_ok=True)
    axes = list(fig.axes)
    starts = sorted(mapping)
    if groups is None:
        groups = {mapping[i]: [i] for i in starts}
        for i in range(len(axes)):
            if i not in mapping:
                owner = max((j for j in starts if j < i), default=starts[0])
                groups[mapping[owner]].append(i)
    covered = set().union(*(set(v) for v in groups.values()))
    assert covered == set(range(len(axes))), (name, covered)
    visible = [a.get_visible() for a in axes]
    positions = [a.get_position().frozen() for a in axes]
    decorations = list(fig.texts) + list(fig.legends)
    decoration_visibility = [a.get_visible() for a in decorations]
    records = []
    try:
        for artist in decorations:
            artist.set_visible(False)
        for label, indices in sorted(groups.items()):
            axis_labels = [(a.get_xlabel(), a.get_ylabel()) for a in axes]
            if name == "supplementary_figure1" and label in "cdefgh":
                axes[indices[0]].set_ylabel("Firing rate (Hz)")
            for i, ax in enumerate(axes):
                ax.set_visible(visible[i] and i in indices)
            if name == "figure4" and colorbar_index in indices:
                main = positions[indices[0]]
                bar = positions[colorbar_index]
                axes[colorbar_index].set_position([main.x0, bar.y0, main.width, bar.height])
                axes[indices[0]].set_xlabel("Cortical $x$ (µm)")
                axes[indices[0]].set_ylabel("$z$ (µm)")
                axes[indices[0]].set_yticks([-400, 0, 400], ["−400", "0", "400"])
                axes[indices[0]].tick_params(axis="y", labelleft=True)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bounds = [axes[i].get_tightbbox(renderer) for i in indices if axes[i].get_visible()]
            bounds = [b for b in bounds if b is not None and np.isfinite(b.extents).all()]
            if not bounds:
                raise ValueError(f"No visible content for {name} {label}")
            shared_legend = None
            original = None
            if name == "figure2" and label in {"a", "b"} and fig.legends:
                original = fig.legends[0]
            inherited_legends = {
                "supplementary_figure1": {x: 4 for x in "defgh"},
                "supplementary_figure2": {"c": 0, "h": 4},
                "supplementary_figure4": {"d": 2, "e": 2},
                "supplementary_figure5": {"b": 0, "e": 3, "h": 6, "i": 6},
                "supplementary_figure6": {"d": 2},
            }
            donor = inherited_legends.get(name, {}).get(label)
            if donor is not None:
                original = axes[donor].get_legend()
            if original is not None:
                box = Bbox.union(bounds).transformed(fig.transFigure.inverted())
                shared_legend = fig.legend(original.legend_handles,
                    [t.get_text() for t in original.get_texts()], loc="lower left",
                    bbox_to_anchor=(box.x0 + 0.04, box.y1), bbox_transform=fig.transFigure,
                    ncol=2, frameon=False, fontsize=6.5, handlelength=1.2)
                for text in shared_legend.get_texts():
                    text.set_fontfamily(['Liberation Sans', 'DejaVu Sans'])
                fig.canvas.draw()
                bounds.append(shared_legend.get_window_extent(fig.canvas.get_renderer()))
            crop = Bbox.union(bounds).transformed(fig.dpi_scale_trans.inverted()).padded(0.08)
            filename = f"{name}_{label}.png" if label else f"{name}.png"
            fig.savefig(destination / filename, dpi=dpi, facecolor="white", bbox_inches=crop)
            if shared_legend is not None:
                shared_legend.remove()
            records.append({"panel": label, "file": str((destination / filename).relative_to(output)),
                            "axes": indices, "dpi": dpi, "size_inches": [crop.width, crop.height]})
            if name == "figure4":
                axes[colorbar_index].set_position(positions[colorbar_index])
            for ax, (xlabel, ylabel) in zip(axes, axis_labels):
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
    finally:
        for ax, state in zip(axes, visible):
            ax.set_visible(state)
        for artist, state in zip(decorations, decoration_visibility):
            artist.set_visible(state)
    if diagnostics_output is not None:
        diagnostics_output = Path(diagnostics_output)
        (diagnostics_output / "qa").mkdir(parents=True, exist_ok=True)
        (diagnostics_output / "qa" / f"{name}_panels.json").write_text(json.dumps(records, indent=2) + "\n")
    return records
