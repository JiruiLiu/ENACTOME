"""Prepare the full-network cache at the fidelity experiments' time resolution."""
from . import protocol as _protocol
_protocol.configure("float32")

import argparse
import shutil
import subprocess
import sys
from enactome.paths import PACKAGE_ROOT, OUTPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    from enactome.sonata import build_processed_cache
    directory = OUTPUTS / "model_cache"
    source = build_processed_cache(
        model_config_path=PACKAGE_ROOT / "configs/allen.json", cache_dir=directory,
        network_sample_size=None, network_sample_seed=42, dt_ms=0.1, rebuild=False,
    )
    destination = directory / "fidelity_v1.pkl"
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    print(destination)
    for engine in ("enactome", "bmtk"):
        subprocess.run([sys.executable, "-m", "enactome.studies.allen_v1.audits.prepare_lgn", engine],
                       cwd=PACKAGE_ROOT, check=True)


if __name__ == "__main__":
    main()
