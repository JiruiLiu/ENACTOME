"""Fixed numerical settings for each manuscript fidelity experiment."""
import os
import sys


def configure(dtype):
    """Select precision before importing the shared engine; NEST stays double."""
    if dtype not in {"float32", "float64"}:
        raise ValueError(f"Unsupported fidelity precision: {dtype}")
    loaded = sys.modules.get("enactome.precision")
    if loaded is not None and loaded.DTYPE_NAME != dtype:
        raise RuntimeError(f"Run this {dtype} fidelity experiment in a fresh process.")
    os.environ["ENACTOME_DTYPE"] = dtype


def validate_run(summary, dtype):
    """Validate the precision recorded in each source observation."""
    actual = summary.get("state_dtype")
    if actual != dtype:
        raise ValueError(f"Expected a {dtype} run, found {actual!r}; rerun the simulation before aggregating.")
