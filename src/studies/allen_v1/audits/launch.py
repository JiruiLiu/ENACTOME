"""Launch a numerical or execution experiment in its own process."""
import argparse
import subprocess
import sys
import os
from enactome.paths import PACKAGE_ROOT

EXPERIMENTS = (
    "prepare", "reproduce_fidelity", "gradients", "active_events",
    "cell_fidelity", "component_fidelity", "circuit_fidelity", "network_fidelity",
    "visual_fidelity", "benchmark", "backward",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        parser.print_help()
        return
    args, extra = parser.parse_known_args()
    environment=os.environ.copy()
    if "--gpu" in extra:environment["CUDA_VISIBLE_DEVICES"]=extra[extra.index("--gpu")+1]
    subprocess.run(
        [sys.executable, "-m", f"enactome.studies.allen_v1.audits.{args.experiment}", *extra],
        cwd=PACKAGE_ROOT, check=True, env=environment,
    )


if __name__ == "__main__":
    main()
