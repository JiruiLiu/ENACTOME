# Allen V1 model resources

Extract `Allen_V1_param.zip` into an `Allen_V1_param/` directory. The archive
contains `network/`, `components/` and `inputs/` directly. If obtaining the
resources separately, download
the **GLIF Network** associated with Billeh et al. from the Allen Institute's
public model collection:

- [Allen Institute model page](https://brain-map.org/our-research/computational-modeling/models-of-the-mouse-primary-visual-cortex)
- [Public model download folder linked by Allen Institute](https://www.dropbox.com/sh/w5u31m3hq6u2x5m/AACpYpeWnm6s_qJDpmgrYgP7a?dl=0)
- [Model publication](https://doi.org/10.1016/j.neuron.2020.01.040)

Select the GLIF point-neuron network in that folder. Keep the SONATA `network`
files, GLIF cell parameter JSON files, synaptic parameter JSON files and LGN
filter parameter JSON files. Arrange the downloaded resources as follows
(copy or link the provider's cell-model directory here if it has a different
name):

```text
Allen_V1_param/
├── network/
│   ├── v1_nodes.h5
│   ├── v1_node_types.csv
│   ├── v1_v1_edges.h5
│   ├── v1_v1_edge_types.csv
│   ├── lgn_nodes.h5
│   ├── lgn_node_types.csv
│   ├── lgn_v1_edges.h5
│   ├── lgn_v1_edge_types.csv
│   ├── bkg_nodes.h5
│   ├── bkg_node_types.csv
│   ├── bkg_v1_edges.h5
│   └── bkg_v1_edge_types.csv
├── inputs/
│   ├── spikes.trial_0.h5  # Official LGN replay for network fidelity
│   └── spikes.bkg.h5      # Official background replay for network fidelity
└── components/
    ├── cell_models/nest_models/  # JSON files named by v1_node_types.csv
    ├── synaptic_models/
    └── filter_models/
```

Set the location once before running Allen-based examples or experiments:

```bash
export ENACTOME_ALLEN_ROOT=./Allen_V1_param
```

Alternatively, place this directory at `Allen_V1_param/`. The code
reads local files and does not download the model automatically. The package
supplies its own configuration in `configs/allen.json`; no locally modified
Allen configuration or simulation output needs to be downloaded.

The network and model parameters occupy about 4.3 GiB locally. The largest
individual file, `network/v1_v1_edges.h5`, is 4,268,325,804 bytes (about
4.0 GiB). A working Allen directory can be larger when it also contains
stimulus files and simulation outputs.

Allen resources remain subject to the provider's
[terms of use](https://alleninstitute.org/legal/terms-use/).
