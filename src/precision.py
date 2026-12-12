"""Process-wide arithmetic precision for the shared simulation engine.

Set ENACTOME_DTYPE before importing the engine. Float32 is the default for
complete V1 simulation, benchmarks and applications. Cellular and controlled-
circuit fidelity entry points select float64 before importing this module.
"""
import os

import jax
import numpy as np

DTYPE_NAME = os.environ.get("ENACTOME_DTYPE", "float32").strip().lower()
if DTYPE_NAME not in {"float32", "float64"}:
    raise ValueError("ENACTOME_DTYPE must be float32 or float64")
if DTYPE_NAME == "float64":
    jax.config.update("jax_enable_x64", True)
FLOAT_DTYPE = np.float64 if DTYPE_NAME == "float64" else np.float32
