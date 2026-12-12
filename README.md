# ENACTOME

ENACTOME simulates and trains connectome-constrained GLIF3 networks on NVIDIA GPUs.
The package includes the Allen V1 sensory pathway, direction-organization and
tracking studies, numerical comparison experiments, and manuscript figure data.

![ENACTOME overview](docs/images/figure1.png)

## Installation

Use Python 3.11 or later on Linux and an NVIDIA GPU with a CUDA 13-compatible
driver (version 580 or later). From the extracted package directory:

```bash
python -m pip install -e '.[figures,experiments]'
python -c "import jax; print(jax.devices())"
```

Installation includes the CUDA 13 JAX runtime and its CUDA libraries.
See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)
for GPU requirements. Extract `ENACTOME.zip` into a code directory, then extract
`Allen_V1_param.zip` into its `Allen_V1_param/` subdirectory. Both archives contain
their contents directly, without an enclosing folder. A separate resource location
can be selected with `ENACTOME_ALLEN_ROOT`; see the [Allen resource instructions](docs/allen_resources.md).

## Examples

### LGN + complete V1 simulation

Present an image for 100 ms and save the V1 response:

```bash
python examples/allen_v1/media_to_v1.py docs/images/figure1.png \
  --duration-sec 0.1 --baseline-ms 0 --tail-ms 0 \
  --output outputs/v1_short.h5 --gpu 0
```

Run a longer presentation with automatic 10-second simulation windows:

```bash
python examples/allen_v1/media_to_v1.py docs/images/figure1.png \
  --duration-sec 10.05 --baseline-ms 0 --tail-ms 0 --window-ms 10000 \
  --output outputs/v1_long.h5 --gpu 0
```

Replace the image path with your own image or video. LGN filter history,
membrane and synaptic states, and delayed events continue across windows.
Visual frames are mapped automatically to the LGN time grid. The default
input frame rate is 60 Hz; `--fps` selects another rate. Each HDF5 file contains one continuous recording.
See [images and videos](docs/media_example.md) for input and recording options.

### Minimal simulation and BPTT examples

These four-cell examples demonstrate the shared GLIF3 simulation and training
interfaces without Allen resource files:

```bash
python examples/short_simulation.py
python examples/long_simulation.py
python examples/bptt_training.py
```

The short example advances one 100-ms window. The long example shows automatic
and explicit window handling. The BPTT example fits synaptic weights through
two successive simulation windows using surrogate gradients.

### Spike counts to fluorescence

```bash
python examples/spike_to_fluorescence.py
```

Convert spike-count sequences to fluorescence on the GPU using a causal
calcium kernel and sigmoid observation model. See the
[fluorescence example](docs/fluorescence.md) for array shapes and parameters.

## Recreate manuscript figures

```bash
enactome-figures --output /absolute/path/to/figure_output
```

This exports the Figure 1 overview and plots 95 quantitative panels from
the included observations. The command runs on a CPU and writes 96 PNGs at 600 dpi.
See [the figure guide](docs/figures.md) for panel organization.

## Direction organization

```bash
enactome-orientation --config configs/orientation_train.json --gpu 0
enactome-orientation --config configs/orientation_finetune.json --gpu 0
```

The training schedule comprises 12 epochs followed by two epochs with smaller
plasticity multipliers. See [the experiment guide](docs/experiments.md) for
configuration details and the study orchestrator.

## Tracking

The sensory pathway uses the original Allen weights and native background
input. LGN spatial projections, 1-ms temporal filtering, spike sampling and
input-table construction run on the GPU. The 2,052-neuron controller contains
1,024 memory neurons, 1,024 hidden neurons and four output neurons. Its current
position estimate selects among five cursor actions every 50 ms.

Extract sensory features, train a controller from random weights through GLIF3
dynamics, and evaluate it on 64 test trajectories:

```bash
enactome-tracking features --condition intact --gpu 0
enactome-tracking train --condition intact --gpu 0
enactome-tracking evaluate --condition intact --gpu 0
```

The same commands accept `rewired_1`, `rewired_2` and `rewired_3`.
`enactome-allen-v1 controls --gpus 0` prepares, trains and evaluates all four
conditions. Readout-cell indices are specified in `configs/tracking_readout.npy`.
Sensory normalization, PCA and memory normalization are fitted from training
activity. Training uses surrogate-gradient backpropagation through the spiking
controller, with position and auxiliary velocity targets. The action decoder
uses position. Fitted parameters and checkpoints are saved under
`outputs/tracking/<condition>/`; `--model` selects a checkpoint for evaluation.

## Paths and outputs

Run commands from any directory after installation. `ENACTOME_HOME` can identify
an extracted package explicitly. `ENACTOME_ALLEN_ROOT` selects the Allen resource
directory; `ENACTOME_OUTPUTS` selects the output directory. By default, generated
inputs, processed graphs, training records and evaluations are placed in
`outputs/` inside the extracted package.

- [Experiments](docs/experiments.md)
- [Model loading](docs/sonata.md)
- [Images and videos](docs/media_example.md)
- [Architecture](docs/architecture.md)
- [Data](docs/data.md)

## License

ENACTOME is released under the [(Apache-2.0)](https://github.com/jaxleyverse/jaxley/blob/main/LICENSE) license.
