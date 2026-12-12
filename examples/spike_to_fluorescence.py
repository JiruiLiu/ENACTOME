"""Convert two spike-count sequences to fluorescence on the GPU."""
import numpy as np
from enactome.observations import spike_to_fluorescence
from enactome.paths import OUTPUTS

spikes = np.zeros((2, 3000), dtype=np.float32)
spikes[0, [100, 200, 300]] = 1
spikes[1, 500:1000:20] = 1
fluorescence = np.asarray(spike_to_fluorescence(spikes, dt=0.001))
output = OUTPUTS / 'examples' / 'fluorescence.npz'
output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(output, time_seconds=np.arange(3000) * 0.001,
                    spikes=spikes, fluorescence=fluorescence)
print(f'Fluorescence traces: {output}')
