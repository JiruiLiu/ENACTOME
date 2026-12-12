# Spike counts to fluorescence

`enactome.observations.spike_to_fluorescence` converts a neuron-by-time array
of spike counts into fluorescence traces on the GPU:

```python
import numpy as np
from enactome.observations import spike_to_fluorescence

spikes = np.zeros((2, 3000), dtype=np.float32)
spikes[0, [100, 200, 300]] = 1
spikes[1, 500:1000:20] = 1
fluorescence = spike_to_fluorescence(spikes, dt=0.001)
print(fluorescence.shape)  # (2, 3000)
```

The input contains counts per time bin. A value of 2 represents two events in
that bin. `dt` is the bin duration in seconds; it must match the simulation
output. The output is a float32 JAX array with the same shape.

The causal calcium kernel is
`(1 - exp(-t / tau_rise)) * exp(-t / tau_decay)`, with defaults of 0.1 s and
1.5 s for the rise and decay constants and a 5 s kernel duration. Calcium is
mapped to fluorescence by `F_max / (1 + exp(-k * (calcium - c_half)))`, with
`k=1`, `c_half=6` and `F_max=0.1`. Consequently, zero spikes give a small
positive fluorescence baseline. These values are relative fluorescence,
not baseline-normalized ΔF/F.

For a simulation result shaped `(time, batch, neurons)`, select a batch and
transpose the spike array:

```python
fluorescence = spike_to_fluorescence(result.spikes[:, 0, :].T, dt=0.001)
```

Each call starts from zero calcium history. For a recording assembled from
successive simulation windows, concatenate their spike counts along time
before conversion. Parameters are fixed for each compilation; gradients can
propagate through the spike-count input.

Run the complete example to save two traces under `ENACTOME_OUTPUTS`:

```bash
python examples/spike_to_fluorescence.py
```
