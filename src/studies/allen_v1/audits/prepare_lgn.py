"""Generate audit stimuli and an independent BMTK FilterNet reference."""
import argparse
import json
import os
import random
import shutil
from enactome.paths import PACKAGE_ROOT, EXPERIMENT_DATA, ALLEN_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("enactome", "bmtk"))
    args = parser.parse_args()
    root = EXPERIMENT_DATA / "audits"
    root.mkdir(parents=True, exist_ok=True)
    if args.engine == "enactome":
        from enactome.studies.allen_v1.lgn import run_lgn_jax_simulation, convert_to_raster_format
        from enactome.studies.allen_v1.orientation.stimuli import write_spike_h5, generate_bkg_spikes
        result = run_lgn_jax_simulation(PACKAGE_ROOT / "configs/lgn.json", random_seed=42)
        write_spike_h5(root / "lgn_spikes.h5", "lgn", convert_to_raster_format(result))
        generate_bkg_spikes(EXPERIMENT_DATA / "tracking/background_spikes.h5",
                            duration_ms=11000., seed=42, rate_hz=1000.)
        return
    import numpy as np
    from bmtk.simulator import filternet
    simulation = json.loads((PACKAGE_ROOT / "configs/lgn_stimulus.json").read_text())
    simulation.pop("manifest", None)
    def config_relative(path):
        return "${configdir}/" + os.path.relpath(path, root)

    simulation["components"] = {"filter_models_dir": config_relative(ALLEN_ROOT / "components/filter_models")}
    simulation["networks"] = {"nodes": [{
        "nodes_file": config_relative(ALLEN_ROOT / "network/lgn_nodes.h5"),
        "node_types_file": config_relative(ALLEN_ROOT / "network/lgn_node_types.csv"),
    }], "edges": []}
    simulation["output"] = {"output_dir": "${configdir}/bmtk",
                            "spikes_file": "spikes.h5", "log_file": "log.txt"}
    simulation["target_simulator"] = "LGNModel"
    config_file = root / "bmtk_config.json"
    config_file.write_text(json.dumps(simulation, indent=2) + "\n")
    np.random.seed(42)
    random.seed(42)
    config = filternet.Config.from_json(str(config_file))
    config.build_env()
    network = filternet.FilterNetwork.from_config(config)
    simulator = filternet.FilterSimulator.from_config(config, network)
    # Match the per-cell Poisson seed stream after model construction.
    np.random.seed(42)
    random.seed(42)
    simulator.run()
    shutil.copy2(root / "bmtk/spikes.h5", root / "lgn_reference.h5")
    (root / "reference.json").write_text(json.dumps({
        "engine": "BMTK FilterNet", "seed": 42, "config": config_file.name,
        "output": "lgn_reference.h5",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
