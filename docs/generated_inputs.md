# Generated study inputs

The tracking and media LGN front end maps visual frames onto its 1-ms temporal grid using a
zero-order hold. The filter duration is independent of visual frame rate.
The online interface carries causal filter history across successive windows.
GPU sampling uses a trajectory seed; native background events use a separate
seeded Poisson source with its original Allen projection weights and delays.

Tracking feature extraction retains LGN, V1 and background state throughout
each 10-s trajectory. Direction-organization inputs are generated from the
grating configuration. Its GPU evaluator samples the temporal kernels at the
visual frame rate and applies the corresponding integration interval; the
kernels themselves are defined on a 1-ms grid.
Input manifests record stimulus parameters and seeds. Regenerating inputs is
performed by the experiment entry points documented in `experiments.md`.
