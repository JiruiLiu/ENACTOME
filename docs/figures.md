# Manuscript figures

```bash
enactome-figures
enactome-figures --figures figure5 supplementary_figure7
enactome-figures --output /absolute/path/to/figure_output
```

The command exports 96 PNGs at 600 dpi. It copies the Figure 1 overview
and plots 95 quantitative panels from the observations in `data/`. Each data
panel is saved as a separate lettered PNG under `panels/<figure>/`.
Rendering uses only the code archive and runs on a CPU.

| Figure | Panels | Content |
| --- | --- | --- |
| 1 | overview | System schematic |
| 2 | a–f | Cellular and network fidelity |
| 3 | d, f–i | Gradients, CartPole performance and execution time |
| 4 | c–h | Direction organization and candidate wiring |
| 5 | b–d, f,g | Tracking example, performance, service time and rewiring |
| S1 | a–n | Cell and component fidelity |
| S2 | a–p | Circuit and complete-V1 fidelity |
| S3 | a–i | Gradient and execution measurements |
| S4 | a–d | CartPole learning and robustness |
| S5 | a–i | Organization learning and wiring distances |
| S6 | a–e | Orientation robustness and spatial homogeneity |
| S7 | a–j | Neural activity, wiring and tracking behavior |
| S8 | a–f | Tracking execution and spike activity |

The plotting code preserves the manuscript palette, fonts, panel dimensions
and statistical brackets. Fig. 5c and S7a–c use violin densities, outlined
interquartile boxes and jittered observations. Fig. 3f uses matched-initialization lines, points and median/IQR summaries;
S3d and S7d,e use grouped bars.

Tracking observations describe the
2,052-neuron GLIF3 controller with original Allen weights and native background.
Graph controls use the three degree-preserving recurrent rewiring instances.
The example follows one complete test trajectory. Timing data contain five
process launches; the plotted values are their mean service times.

To rerun simulations, use the [experiment commands](experiments.md).
The fidelity and gradient audits underlie Figs. 2–3 and S1–3, CartPole
underlies Figs. 3 and S4, the direction-organization study underlies
Figs. 4 and S5–6, and tracking underlies Figs. 5 and S7–8.
The figure command reads the bundled manuscript observations by default.
