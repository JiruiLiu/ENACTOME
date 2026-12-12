# SONATA model interface

ENACTOME separates the model description from simulation and learning. The
SONATA configuration identifies node files, node-type tables, edge files,
edge-type tables and parameter directories. Population names are read from HDF5
node groups; edge endpoints come from the `node_population` attributes on
`source_node_id` and `target_node_id`. Filenames need not contain `v1`, `lgn`
or `bkg`.

```bash
enactome-simulate --config /absolute/path/to/model.json \
  --output outputs/my_model --duration-ms 10000 --window-ms 10000 --dt-ms 1
```

The default simulation window is 10 seconds (`--window-ms 10000`). A shorter
final window advances only the remaining time. The command automatically reuses
matching model and spike-input caches, builds missing cache entries, and
writes one HDF5 recording containing sampled voltage/spike traces. Neural and delayed
input state continue across window boundaries. The generic entry point does
not build an Allen LGN front end or select cortical layers.

## Supported representation

The current importer accepts one simulated node population and zero or more
virtual spike-source populations. A simulated population may contain multiple
cell types, each with its own parameter JSON. It accepts recurrent edges and
virtual-to-simulated edges, including several edge populations. All simulated
cells use the shared GLIF3 equations and a consistent number of adaptation
currents and synaptic receptors. SONATA is a data format; selecting a different
file does not add a new neuron equation or biophysical compartment solver.

The combined model configuration contains `networks`, `components` and optional
`inputs`/`manifest` sections. Node type tables supply `dynamics_params` and
normally `model_type` (`virtual` for input populations). `ei` and `layer` are
optional for simulation; Allen learning/readout protocols use those annotations.
For tables without `model_type`, specify the populations explicitly:

```json
"enactome": {
  "simulated_population": "circuit",
  "virtual_populations": ["stimulus", "noise"],
  "background_populations": ["noise"]
}
```

The cell parameter JSON fields are `V_m`, `V_th`, `g`, `E_L`, `C_m`, `V_reset`,
`t_ref`, `asc_init`, `asc_decay`, `asc_amps` and `tau_syn`, using the GLIF parameter
units represented in the Allen/NEST-compatible schema. Synaptic edge-type
records supply delays and a `dynamics_params` JSON with a one-based
`receptor_type`; the importer converts it to a zero-based receptor index.
Edge weights currently use the `0/syn_weight` dataset in each edge population.
Spike inputs use SONATA HDF5 `spikes/<population>/node_ids` and `timestamps`
(in milliseconds), with that population's name as the configuration `node_set`.

For additional cell equations or SONATA encodings, add an explicit adapter to
these shared data structures. The simulation API can also consume constructed
`ProcessedGLIF3NetworkData`, as illustrated by the four-cell examples.
