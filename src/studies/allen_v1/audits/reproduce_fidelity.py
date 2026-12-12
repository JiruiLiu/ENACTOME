"""Generate fidelity figure inputs from raw Allen resources under OUTPUTS."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from enactome.paths import PACKAGE_ROOT, OUTPUTS

SOURCE = OUTPUTS / "audits/source_data"
FIGURE_DATA = OUTPUTS / "fidelity_reproduction/figure_data"


def network_trace():
    """Export the prespecified elevated-input neuron sample from audit runs."""
    import numpy as np

    run = OUTPUTS / "audits/network_fidelity/runs/elevated_lgn_bkg"
    summary = json.loads((run / "pallas/summary.json").read_text())
    from .protocol import validate_run
    validate_run(summary, "float32")
    if summary["event_overflow"]:
        raise ValueError("Cannot export a network trace with dropped events")
    with np.load(run / "pallas/sample_spikes.npz") as sample, np.load(run / "nest/spikes.npz") as nest:
        nodes = sample["sampled_node_ids"]
        keep = np.isin(nest["node_ids"], nodes)
        destination = SOURCE / "fidelity"
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / "v1_spikes.npz",
            sampled_node_ids=nodes, nest_node_ids=nest["node_ids"][keep],
            nest_timestamps_ms=nest["timestamps_ms"][keep],
            enactome_node_ids=nodes[sample["spike_sample_columns"]],
            enactome_timestamps_ms=(sample["spike_steps"] + 1) * float(summary["dt_ms"]),
            dt_ms=float(summary["dt_ms"]), duration_ms=float(summary["duration_ms"]),
            regime="elevated_lgn_bkg", enactome_state_dtype=summary["state_dtype"],
            nest_state_dtype="native double precision")


def assemble():
    """Map generated fidelity results to the plotting schema."""
    for filename, expected in (
        ("glif3_fidelity_summary.json", "float64"),
        ("complete_v1_multistate_fidelity.json", "float32"),
        ("tracking_like_long_v1_fidelity.json", "float32"),
    ):
        metadata = json.loads((SOURCE / filename).read_text())
        actual = metadata["numeric_protocol"]["enactome_state_dtype"]
        if actual != expected:
            raise ValueError(f"{filename}: expected {expected}, found {actual}; rerun before assembling.")
    required = (
        "glif3_fidelity_summary.json", "glif3_fidelity_curves.npz",
        "glif3_fi_all_types.csv", "glif3_four_receptor_all_types.csv",
        "complete_v1_multistate_fidelity_summary.csv", "complete_v1_multistate_group_rates.csv",
        "tracking_like_long_v1_fidelity_summary.csv", "tracking_like_long_v1_temporal_counts.csv",
        "tracking_like_long_v1_group_rates.csv",
        "circuits/summary.json",
        "circuits/network/summary.json",
        "fidelity/receptor_trace.npz",
        "fidelity/receptor_high_count.npz",
        "fidelity/v1_spikes.npz",
    )
    missing = [name for name in required if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Complete the fresh fidelity runs first: {missing}")
    for path in sorted(SOURCE.rglob("*")):
        if not path.is_file() or path.suffix not in {".csv", ".json", ".npz"}:
            continue
        relative = path.relative_to(SOURCE)
        if relative.parts[0] == "fidelity":
            targets = [FIGURE_DATA / relative]
        else:
            targets = [FIGURE_DATA / "fidelity" / relative]
            if len(relative.parts) == 1 and path.suffix in {".csv", ".json"}:
                targets.append(FIGURE_DATA / "analyses" / relative)
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return FIGURE_DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--stage", choices=("all", "network-trace", "assemble", "render"), default="all")
    args = parser.parse_args()
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = args.gpu
    environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    def run(module, *arguments):
        subprocess.run([sys.executable, "-m", module, *map(str, arguments)],
                       cwd=PACKAGE_ROOT, env=environment, check=True)

    prefix = "enactome.studies.allen_v1.audits."
    if args.stage == "network-trace":
        network_trace()
        return
    if args.stage == "all":
        run(prefix + "prepare")
        run("enactome.studies.allen_v1.tracking.prepare", "--phase", "generate",
            "--gpu", args.gpu, "--seeds", "32720:32723", "--skip-connectivity")
        for name in ("cell_fidelity", "circuit_fidelity"):
            run(prefix + name, "--gpu", args.gpu)
        for name, flag, conditions in (
            ("network_fidelity", "--regime", ("sparse_lgn_only", "sparse_lgn_bkg", "elevated_lgn_bkg")),
            ("visual_fidelity", "--seed", (32720, 32721, 32722)),
        ):
            run(prefix + name, "prepare")
            for condition in conditions:
                run(prefix + name, "nest", flag, condition)
                run(prefix + name, "pallas", flag, condition, "--gpu", args.gpu)
            run(prefix + name, "aggregate")
        network_trace()
        run(prefix + "component_fidelity")
    if args.stage in {"all", "assemble"}:
        assemble()
    if args.stage in {"all", "render"}:
        environment["ENACTOME_PAPER_DATA"] = str(FIGURE_DATA)
        run("enactome.figures.build", "--figures", "figure2", "supplementary_figure1",
            "supplementary_figure2", "--output", OUTPUTS / "fidelity_reproduction/figures")


if __name__ == "__main__":
    main()
