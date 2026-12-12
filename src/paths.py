"""Locations of package data, downloaded Allen resources and writable outputs."""

import os
from pathlib import Path


def _root():
    configured = os.environ.get("ENACTOME_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    raise FileNotFoundError("Set ENACTOME_HOME to the extracted ENACTOME directory.")


PACKAGE_ROOT = _root()
PAPER_DATA = Path(os.environ.get("ENACTOME_PAPER_DATA", PACKAGE_ROOT / "data")).expanduser().resolve()
OUTPUTS = Path(os.environ.get("ENACTOME_OUTPUTS", PACKAGE_ROOT / "outputs")).expanduser().resolve()
ALLEN_ROOT = Path(os.environ.get("ENACTOME_ALLEN_ROOT", PACKAGE_ROOT / "Allen_V1_param")).expanduser().resolve()
EXPERIMENT_DATA = Path(os.environ.get("ENACTOME_EXPERIMENT_DATA", OUTPUTS / "inputs" / "allen_v1")).expanduser().resolve()


def resource_manifest():
    """SONATA variables for resources already present on the local filesystem."""
    return {"$ALLEN_ROOT": str(ALLEN_ROOT), "$ENACTOME_OUTPUTS": str(OUTPUTS),
            "$EXPERIMENT_DATA": str(EXPERIMENT_DATA)}


def relative_config_paths(config, config_dir):
    """Anchor absolute SONATA paths to the JSON file's directory."""
    if isinstance(config, dict):
        return {key: relative_config_paths(value, config_dir) for key, value in config.items()}
    if isinstance(config, list):
        return [relative_config_paths(value, config_dir) for value in config]
    if isinstance(config, str) and Path(config).is_absolute():
        return "${configdir}/" + os.path.relpath(config, config_dir)
    return config


def resolve_path(value):
    """Resolve configuration paths relative to the extracted package."""
    text = str(value)
    for variable, location in resource_manifest().items():
        text = text.replace(variable, location)
    path = Path(text).expanduser()
    if not path.is_absolute() and path.parts and path.parts[0] == "outputs":
        return OUTPUTS.joinpath(*path.parts[1:])
    return path if path.is_absolute() else PACKAGE_ROOT / path
