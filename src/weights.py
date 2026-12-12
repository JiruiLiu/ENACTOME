"""CSR weight assembly and checkpoint projection helpers."""

from __future__ import annotations

from enactome.precision import FLOAT_DTYPE

import ast
from pathlib import Path
from typing import Any, Dict, List, Tuple

from enactome.core import (
    CSRTripletData,
    CSRSpec,
    empty_csr_spec,
)

import jax
import jax.numpy as jnp
import msgpack
import numpy as np


def tuple_key(value: str) -> Tuple[Any, ...]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, tuple):
        raise ValueError(f"Checkpoint key is not a tuple: {value!r}")
    return parsed


def decode_msgpack_array(value: Any) -> Any:
    if isinstance(value, msgpack.ExtType) and value.code == 1:
        shape, dtype_name, raw = msgpack.unpackb(value.data, raw=False, strict_map_key=False)
        return np.frombuffer(raw, dtype=np.dtype(dtype_name)).reshape(tuple(shape)).copy()
    if isinstance(value, dict):
        return {key: decode_msgpack_array(child) for key, child in value.items()}
    if isinstance(value, list):
        return [decode_msgpack_array(child) for child in value]
    return value


def load_checkpoint_weights(path: Path) -> Dict[Tuple[Any, ...], Any]:
    payload = msgpack.unpackb(
        Path(path).read_bytes(),
        raw=False,
        strict_map_key=False,
        ext_hook=lambda code, data: msgpack.ExtType(code, data),
    )
    weights = decode_msgpack_array(payload["weights"])
    return {tuple_key(key): value for key, value in weights.items()}


def projected_triplet_data(
    triplet: CSRTripletData,
    checkpoint_weights: Dict[Tuple[Any, ...], Any],
    weight_key: Tuple[Any, ...],
) -> np.ndarray:
    data = checkpoint_weights.get(
        weight_key,
        {"weight": np.asarray(triplet.data, dtype=FLOAT_DTYPE)},
    )["weight"]
    if int(data.shape[0]) != int(triplet.data.shape[0]):
        raise ValueError(
            f"Checkpoint weight shape mismatch for {weight_key}: "
            f"{data.shape} vs {triplet.data.shape}."
        )
    data = np.asarray(data, dtype=FLOAT_DTYPE)
    sign = np.where(np.asarray(triplet.data, dtype=FLOAT_DTYPE) > 0.0, 1.0, -1.0).astype(FLOAT_DTYPE)
    data = np.abs(data) * sign
    return data.astype(FLOAT_DTYPE, copy=False)


def build_fused_csr_spec(
    triplets: Dict[Tuple[int, int], CSRTripletData],
    checkpoint_weights: Dict[Tuple[Any, ...], Any],
    *,
    prefix: Tuple[str, str],
    num_sources: int,
    num_targets: int,
    num_receptors: int,
    max_delay: int,
) -> CSRSpec:
    n_rows = int(max_delay) * int(num_sources)
    n_cols = int(num_receptors) * int(num_targets)
    shape = (n_rows, n_cols)
    if not triplets:
        return empty_csr_spec(shape)

    prepared: List[Tuple[int, int, CSRTripletData, np.ndarray, np.ndarray]] = []
    row_counts_global = np.zeros((n_rows,), dtype=np.int64)
    for key, triplet in sorted(triplets.items()):
        delay, receptor = int(key[0]), int(key[1])
        if delay < 1 or delay > int(max_delay):
            raise ValueError(f"Delay {delay} is outside fused CSR max_delay={max_delay}.")
        if receptor < 0 or receptor >= int(num_receptors):
            raise ValueError(f"Receptor {receptor} is outside fused CSR num_receptors={num_receptors}.")
        if tuple(int(v) for v in triplet.shape) != (int(num_sources), int(num_targets)):
            raise ValueError(
                f"Triplet {key} shape {triplet.shape} does not match "
                f"({int(num_sources)}, {int(num_targets)})."
            )
        weight_key = ("network", prefix[1], (delay, receptor), "weight")
        data = projected_triplet_data(
            triplet,
            checkpoint_weights,
            weight_key,
        )
        row_counts = np.diff(np.asarray(triplet.indptr, dtype=np.int64))
        row_start = (delay - 1) * int(num_sources)
        row_counts_global[row_start : row_start + int(num_sources)] += row_counts
        prepared.append((delay, receptor, triplet, data, row_counts))

    indptr64 = np.empty((n_rows + 1,), dtype=np.int64)
    indptr64[0] = 0
    np.cumsum(row_counts_global, out=indptr64[1:])
    nnz = int(indptr64[-1])
    if nnz > np.iinfo(np.int32).max:
        raise ValueError(f"Fused CSR nnz={nnz} exceeds int32 indptr capacity.")

    data_out = np.empty((nnz,), dtype=FLOAT_DTYPE)
    cols_out = np.empty((nnz,), dtype=np.int32)
    cursor = indptr64[:-1].copy()
    for delay, receptor, triplet, data, row_counts in prepared:
        source_rows = np.flatnonzero(row_counts)
        row_base = (delay - 1) * int(num_sources)
        col_base = receptor * int(num_targets)
        triplet_indptr = np.asarray(triplet.indptr, dtype=np.int64)
        triplet_cols = np.asarray(triplet.indices, dtype=np.int32)
        for source_row in source_rows:
            count = int(row_counts[source_row])
            src_start = int(triplet_indptr[source_row])
            src_end = src_start + count
            dst_start = int(cursor[row_base + int(source_row)])
            dst_end = dst_start + count
            data_out[dst_start:dst_end] = data[src_start:src_end]
            cols_out[dst_start:dst_end] = triplet_cols[src_start:src_end] + np.int32(col_base)
            cursor[row_base + int(source_row)] += count

    return CSRSpec(
        indptr=jnp.asarray(indptr64.astype(np.int32, copy=False), dtype=jnp.int32),
        cols=jnp.asarray(cols_out, dtype=jnp.int32),
        shape=shape,
        data=jnp.asarray(data_out, dtype=FLOAT_DTYPE),
    )


def merge_csr_specs(recurrent: CSRSpec, virtual: CSRSpec) -> CSRSpec:
    if int(recurrent.shape[1]) != int(virtual.shape[1]):
        raise ValueError(f"CSR output dims differ: {recurrent.shape} vs {virtual.shape}")
    rec_indptr = np.asarray(jax.device_get(recurrent.indptr), dtype=np.int64)
    virt_indptr = np.asarray(jax.device_get(virtual.indptr), dtype=np.int64)
    rec_nnz = int(rec_indptr[-1]) if rec_indptr.size else 0
    indptr = np.concatenate([rec_indptr, virt_indptr[1:] + rec_nnz]).astype(np.int32, copy=False)
    cols = jnp.concatenate([recurrent.cols, virtual.cols], axis=0)
    data = jnp.concatenate([recurrent.data, virtual.data], axis=0)
    return CSRSpec(
        indptr=jnp.asarray(indptr, dtype=jnp.int32),
        cols=jnp.asarray(cols, dtype=jnp.int32),
        shape=(int(recurrent.shape[0]) + int(virtual.shape[0]), int(recurrent.shape[1])),
        data=jnp.asarray(data, dtype=FLOAT_DTYPE),
    )

