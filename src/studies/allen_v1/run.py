"""Prepare and run the Allen V1 study from downloaded SONATA resources."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
from enactome.paths import PACKAGE_ROOT, OUTPUTS, ALLEN_ROOT


def commands(gpus):
    first = gpus[0]
    joined = ",".join(gpus)
    stages = ",".join(gpus[:3])
    prefix = "enactome.studies.allen_v1."
    plan = []

    def add(group, name, module, *args):
        plan.append((group, name, [sys.executable, "-m", module, *map(str, args)]))

    add("prepare", "orientation_patch", prefix + "orientation.prepare")
    add("prepare", "tracking_inputs", prefix + "tracking.prepare", "--gpu", first)
    add("prepare", "reference_inputs", prefix + "audits.prepare")
    for phase in ("train", "finetune"):
        add("orientation", "orientation_" + phase, prefix + "orientation.launch",
            "--config", f"configs/orientation_{phase}.json", "--gpu", first)
    for condition in ('intact', 'rewired_1', 'rewired_2', 'rewired_3'):
        group = 'tracking' if condition == 'intact' else 'controls'
        for phase in ('features', 'train', 'evaluate'):
            add(group, condition + '_' + phase, prefix + 'tracking.launch', phase,
                '--condition', condition, '--gpu', first)
    add('tracking', 'online_tracking', prefix + 'tracking.launch', 'online',
        '--condition', 'intact', '--seeds', '611062017', '--gpu', first)
    add("cartpole", "cartpole", "enactome.experiments.cartpole.run", "--gpus", joined, "--seeds", "0,1,2,3,4")
    for name in ("gradients", "active_events", "cell_fidelity"):
        add("audits", name, prefix + "audits." + name, "--gpu", first)
    for name in ("circuit_fidelity",):
        add("audits", name, prefix + "audits." + name)
    for name, flag, conditions in (
        ("network_fidelity", "--regime", ("sparse_lgn_only", "sparse_lgn_bkg", "elevated_lgn_bkg")),
        ("visual_fidelity", "--seed", (32720, 32721, 32722)),
    ):
        add("audits", name + "_prepare", prefix + "audits." + name, "prepare")
        for condition in conditions:
            add("audits", f"{name}_{condition}_nest", prefix + "audits." + name, "nest", flag, condition)
            add("audits", f"{name}_{condition}_enactome", prefix + "audits." + name,
                "pallas", flag, condition, "--gpu", first)
        add("audits", name + "_aggregate", prefix + "audits." + name, "aggregate")
    add("audits", "network_trace", prefix + "audits.reproduce_fidelity", "--stage", "network-trace")
    add("audits", "component_fidelity", prefix + "audits.component_fidelity")
    add("audits", "fidelity_figure_data", prefix + "audits.reproduce_fidelity", "--stage", "assemble")
    add("audits", "fresh_fidelity_figures", prefix + "audits.reproduce_fidelity", "--stage", "render")
    add("audits", "backward", prefix + "audits.backward", "--gpu", first,
        "--output", OUTPUTS / "audits/backward.json")
    add("audits", "benchmark", prefix + "audits.benchmark", "--gpu", first,
        "--config", OUTPUTS / "inputs/benchmark.json", "--output-dir", OUTPUTS / "audits/benchmark",
        "--cache-file", OUTPUTS / "model_cache/fidelity_v1.pkl", "--no-rebuild-cache")
    add("figures", "paper_figures", "enactome.figures.build")
    return plan


def benchmark_config():
    from enactome.paths import EXPERIMENT_DATA, resource_manifest, relative_config_paths
    config = json.loads((PACKAGE_ROOT / "configs/allen.json").read_text())
    config["manifest"].update(resource_manifest())
    config["inputs"] = {population: {"input_type": "spikes", "module": "h5", "node_set": population,
        "input_file": str(path)} for population, path in {
            "lgn": EXPERIMENT_DATA / "audits/lgn_spikes.h5",
            "bkg": EXPERIMENT_DATA / "tracking/background_spikes.h5",
        }.items()}
    path = OUTPUTS / "inputs/benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(relative_config_paths(config, path.parent), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "prepare", "orientation", "tracking", "controls",
                                         "cartpole", "audits", "figures"), default="all", nargs="?")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--plan", action="store_true", help="Print commands without starting experiments")
    parser.add_argument("--rerun", action="store_true", help="Run stages even when the study journal marks them complete")
    args = parser.parse_args()
    gpus = tuple(value.strip() for value in args.gpus.split(",") if value.strip())
    if not gpus or len(set(gpus)) != len(gpus):
        parser.error("--gpus requires distinct identifiers")
    # Include input generation before stages that consume it. Completed steps resume.
    dependencies = {
        "all": {"prepare", "orientation", "tracking", "controls", "cartpole", "audits", "figures"},
        "prepare": {"prepare"}, "orientation": {"prepare", "orientation"},
        "tracking": {"prepare", "tracking"}, "controls": {"prepare", "tracking", "controls"},
        "audits": {"prepare", "audits"},
        "cartpole": {"cartpole"}, "figures": {"figures"},
    }
    plan = [row for row in commands(gpus) if row[0] in dependencies[args.stage]]
    if args.stage == "orientation":
        plan = [row for row in plan if row[0] != "prepare" or row[1] == "orientation_patch"]
    elif args.stage in {"tracking", "controls"}:
        plan = [row for row in plan if row[0] != "prepare" or row[1] == "tracking_inputs"]
    elif args.stage == "audits":
        plan = [row for row in plan if row[1] != "orientation_patch"]
    if args.plan:
        import shlex
        for _, name, command in plan:
            print(name + ": " + shlex.join(command))
        return
    if args.stage not in {"cartpole", "figures"} and not (ALLEN_ROOT / "network/v1_nodes.h5").is_file():
        parser.error("Set ENACTOME_ALLEN_ROOT to the downloaded Allen GLIF network directory")
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    benchmark_config()
    journal_file = OUTPUTS / "allen_v1_study.json"
    journal = json.loads(journal_file.read_text()) if journal_file.exists() else {"steps": {}}
    environment = os.environ.copy()
    environment.setdefault("ENACTOME_OUTPUTS", str(OUTPUTS))
    for _, name, command in plan:
        digest = hashlib.sha256(json.dumps(command).encode()).hexdigest()
        previous = journal["steps"].get(name, {})
        if not args.rerun and previous.get("status") == "complete" and previous.get("command_sha256") == digest:
            print(f"Completed: {name}", flush=True)
            continue
        journal["steps"][name] = {"command": command, "command_sha256": digest, "status": "running"}
        journal_file.write_text(json.dumps(journal, indent=2) + "\n")
        print(f"Running: {name}", flush=True)
        try:
            step_environment = environment.copy()
            step_environment["CUDA_VISIBLE_DEVICES"] = gpus[0]
            subprocess.run(command, cwd=PACKAGE_ROOT, env=step_environment, check=True)
        except (subprocess.CalledProcessError, KeyboardInterrupt):
            journal["steps"][name]["status"] = "incomplete"
            journal_file.write_text(json.dumps(journal, indent=2) + "\n")
            raise
        journal["steps"][name]["status"] = "complete"
        journal_file.write_text(json.dumps(journal, indent=2) + "\n")


if __name__ == "__main__":
    main()
