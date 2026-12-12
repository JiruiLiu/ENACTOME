# Image or video to Allen V1

Set `ENACTOME_ALLEN_ROOT` as described in the README and install the
`experiments` dependencies. Supply one image or video:

```bash
python examples/allen_v1/media_to_v1.py image.jpg --output outputs/image_response.h5 --gpu 0
python examples/allen_v1/media_to_v1.py video.mp4 --output outputs/video_response.h5 --gpu 0
```

The equivalent installed command is `enactome-allen-v1-media`. Neither command
requires a pretrained checkpoint. Both use the downloaded Allen network and
ENACTOME's LGN and V1 implementations.

Frames become grayscale and are fitted into a 120-pixel-high, 240-pixel-wide
canvas. Default padding and the lead-in/tail are neutral gray (0 in the LGN
contrast convention); black is -1 and white is +1. `--resize stretch` stretches
to the canvas, and `--resize center_crop` fills it by cropping the center.

Defaults are 60 Hz visual input, 1 ms V1 steps, 500 ms gray lead-in, 250 ms
gray tail, and a 1 s static-image presentation. Videos run for their entire
duration. `--duration-sec` limits a video clip or sets the image presentation.
Video resampling holds the most recent source frame. `--source-fps` overrides
its recorded frame rate. The GPU maps each frame to the corresponding 1-ms samples, including at 60 Hz.

The default V1 window is 10 seconds (`--window-ms 10000`). Neural state and
delayed input history continue across windows. The last window uses only the
remaining duration, including when the entire stimulus is shorter than 10 seconds.

One output file contains the full time interval:

| Dataset | Meaning |
| --- | --- |
| `time_ms` | Global V1 sample times |
| `node_ids` | SONATA IDs of recorded V1 neurons |
| `spikes` | Boolean response, shape time × batch × recorded neurons |
| `voltage` | Membrane voltage in mV, same shape |
| `stimulus/frames` | Prepared contrast frames, shape frames × 120 × 240 |
| `inputs/lgn/node_ids` | LGN neuron IDs for input events |
| `inputs/lgn/timestamps` | LGN event times in ms on the same global timeline |

The complete V1 network is simulated; `--sample-neurons` chooses how many
neurons' traces are recorded (default 64). The file's `stimulus_json` attribute
stores source and preprocessing settings. `complete` marks a finished run.

```python
import h5py

with h5py.File("outputs/image_response.h5", "r") as result:
    times = result["time_ms"][:]
    neuron_ids = result["node_ids"][:]
    first_neuron_spikes = result["spikes"][:, 0, 0]
    first_neuron_voltage = result["voltage"][:, 0, 0]
```

The long simulation example produces the same response datasets in
`outputs/long_simulation/simulation.h5`. Both retain state continuously and
use a single result file; there is no manual splitting or concatenation step.

LGN filter-bank caches are stored under `outputs/lgn_cache/`, and the imported
network cache is stored under `outputs/model_cache/`. The general input
precomputation interfaces (`prepare_window_inputs` and
`build_window_batch_precomputed`) remain available in `enactome.inputs`.

The default input frame rate is 60 Hz. Set `--fps` to use another rate.
The streaming LGN inherits the frame rate used to build its filter bank.
