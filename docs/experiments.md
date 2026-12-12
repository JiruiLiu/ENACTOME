# Experiments

## Complete study

```bash
enactome-allen-v1 all --gpus 0 --plan
enactome-allen-v1 tracking --gpus 0
enactome-allen-v1 controls --gpus 0
```

The plan lists commands without executing them. The tracking stage extracts
sensory features, trains the intact GLIF3 controller and evaluates it. The
controls stage also trains and evaluates three recurrent rewiring instances.
Completed steps are recorded in `outputs/allen_v1_study.json`.

## Tracking

`configs/tracking_protocol.json` specifies the stimulus and trajectory splits:
1,408 training trajectories, 16 validation trajectories and 64 test trajectories.
Each trajectory lasts 10 s, with 40-Hz visual frames and 20-Hz cursor decisions.
LGN filtering and neural integration use 1-ms steps.

```bash
enactome-tracking features --condition intact --gpu 0
enactome-tracking train --condition intact --gpu 0
enactome-tracking evaluate --condition intact --gpu 0
enactome-tracking online --seeds 611062017 --gpu 0
```

Each condition has its own sensory transform and controller. `rewired_1`,
`rewired_2` and `rewired_3` preserve each neuron's total recurrent in-degree and
out-degree, source delay/receptor out-degree, weights and virtual connectivity.
Their seeds are 20260730, 20260731 and 20260732.

Training starts from random controller weights and optimizes the hard GLIF3
forward dynamics through surrogate gradients. AdamW uses 40-decision windows,
batches of 64, gradient clipping and an exponential moving average of weights.
The validation tracking error selects among the training checkpoints. Sensory
normalization, PCA and memory normalization are fitted using training activity
only. `configs/tracking_readout.npy` specifies the 15,060 readout-cell indices.
The trained model is saved at `outputs/tracking/<condition>/model.npz`;
`--model` selects an explicit model for evaluation. With `--output`, training and
evaluation use that directory. Feature extraction does not require a checkpoint.

## Direction organization

```bash
enactome-orientation --config configs/orientation_train.json --gpu 0
enactome-orientation --config configs/orientation_finetune.json --gpu 0
```

A spatial patch from the Allen network is augmented with distance-structured
candidate synapses. Training uses STDP and a response-dependent organization rule. The first
configuration runs 12 epochs; the second runs two epochs with plasticity
multipliers 0.25 and 0.08. Evaluation allows 1,048,576 propagated events per step.
The initial, trained and fine-tuned states are shown in Fig. 4 and S5–6.

## CartPole and numerical comparisons

```bash
enactome-cartpole --gpus 0 --seeds 0,1,2,3,4
enactome-audits gradients --gpu 0
enactome-audits active_events --gpu 0
enactome-audits reproduce_fidelity --gpu 0
```

The fidelity workflow additionally requires NEST with `glif_psc` and the
`reference` dependency group. NEST supplies the scientific reference simulator;
ENACTOME runs on the GPU. All generated results are written under `outputs/`.
