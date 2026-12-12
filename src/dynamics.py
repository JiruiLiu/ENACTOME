"""JAX/Pallas GLIF3 dynamics and event-CSR propagation kernels."""
from __future__ import annotations
from enactome.precision import FLOAT_DTYPE
import functools
from typing import Any, Dict, Optional, Tuple
from enactome.core import GlifConstants, SynapseParams, EVENT_CAPACITY_ALIGNMENT, EVENT_COMPACT_BLOCK_SIZE, EVENT_CAPACITY_HEADROOM, ProcessedGLIF3NetworkData, SimulationCarry, SimulationResult, WindowBatch, SimulationSpec, spike_surrogate
import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu
def _pallas_load(ref, index, *, mask=None, other=None):
    """Load a masked value through the Triton Pallas API."""
    return plgpu.load(ref.at[index], mask=mask, other=other)

def _pallas_store(ref, index, value, *, mask=None):
    """Store a masked value through the Triton Pallas API."""
    return plgpu.store(ref.at[index], value, mask=mask)

def _triton_compiler_params(*, num_warps: int):
    """Create Triton compiler parameters."""
    return plgpu.CompilerParams(num_warps=int(num_warps))

def compute_glif_constants(processed: ProcessedGLIF3NetworkData, *, dt_ms: float=1.0) -> GlifConstants:
    pop = processed.population
    p = {key: jnp.asarray(value, dtype=FLOAT_DTYPE) for (key, value) in pop.param_arrays.items()}
    asc = {key: jnp.asarray(value, dtype=FLOAT_DTYPE) for (key, value) in pop.asc_arrays.items()}
    tau_syn = jnp.asarray(pop.tau_syn_array, dtype=FLOAT_DTYPE)
    v_reset = p['V_reset']
    v_th = p['V_th']
    safe_scale = v_th - v_reset + (jnp.abs(v_th - v_reset) < 1e-08).astype(FLOAT_DTYPE) * 1e-08

    def to_t(v):
        return (v - v_reset) / safe_scale
    tau_m = p['C_m'] / p['g']
    tau_syn_2d = tau_syn
    dt = jnp.asarray(float(dt_ms), dtype=FLOAT_DTYPE)
    alpha_decay = jnp.exp(-dt / tau_syn_2d)
    alpha_coupling = dt * alpha_decay
    alpha_input_scaling = jnp.e / tau_syn_2d
    p33 = jnp.exp(-dt / tau_m)
    p30 = 1.0 / p['g'] * (1.0 - p33)
    tau_m_expanded = tau_m[None, :]
    g_expanded = p['g'][None, :]
    c_m_expanded = tau_m_expanded * g_expanded
    tau_diff = tau_m_expanded - tau_syn_2d
    abs_tau_diff = jnp.abs(tau_diff)
    eps = jnp.asarray(1e-12, dtype=FLOAT_DTYPE)
    small_diff_mask = (abs_tau_diff < eps).astype(FLOAT_DTYPE)
    safe_tau_diff = tau_diff + small_diff_mask * (eps - tau_diff)
    beta = tau_syn_2d * tau_m_expanded / safe_tau_diff
    gamma = beta / c_m_expanded
    inv_beta = safe_tau_diff / (tau_syn_2d * tau_m_expanded)
    exp_h_tau_syn = jnp.exp(-dt / tau_syn_2d)
    expm1_h_tau = jnp.expm1(dt * inv_beta)
    p31_regular = gamma * exp_h_tau_syn * (beta * expm1_h_tau - dt)
    p32_regular = gamma * exp_h_tau_syn * expm1_h_tau
    exp_h_tau = jnp.exp(-dt / tau_m_expanded)
    p31_singular = 0.5 * dt * dt / c_m_expanded * exp_h_tau
    p32_singular = dt / c_m_expanded * exp_h_tau
    h_min_regular = 1e-07 * tau_m_expanded * tau_m_expanded / jnp.maximum(abs_tau_diff, eps)
    use_regular = ((_dt := dt) > h_min_regular) & (abs_tau_diff > eps)
    use_regular_mask = use_regular.astype(FLOAT_DTYPE)
    p31 = p31_singular + use_regular_mask * (p31_regular - p31_singular)
    p32 = p32_singular + use_regular_mask * (p32_regular - p32_singular)
    asc_decay = asc['asc_decay']
    asc_r = jnp.ones((int(asc_decay.shape[0]), 1), dtype=FLOAT_DTYPE)
    asc_decay_factor = jnp.exp(-asc_decay * dt)
    asc_integ_coeffs = (1.0 - jnp.exp(-asc_decay * dt)) / (asc_decay * dt)
    asc_ref_decay = asc_r * jnp.exp(-asc_decay * p['t_ref'][None, :])
    ref_ratio = p['t_ref'] / dt
    nearest = jnp.round(ref_ratio)
    close = (jnp.abs(ref_ratio - nearest) < 1e-09).astype(FLOAT_DTYPE)
    ref_ratio = ref_ratio + close * (nearest - ref_ratio)
    ref_steps = jnp.maximum(1.0, jnp.ceil(ref_ratio))
    return GlifConstants(v_m=p['V_m'], v_m_t=to_t(p['V_m']), e_l_t=to_t(p['E_L']), v_reset_t=to_t(p['V_reset']), v_th_t=to_t(p['V_th']), safe_scale=safe_scale, alpha_decay=alpha_decay, alpha_coupling=alpha_coupling, alpha_input_scaling=alpha_input_scaling, p33=p33, p30=p30, p31=p31, p32=p32, asc_init=asc['asc_init'], asc_amps=asc['asc_amps'], asc_decay_factor=asc_decay_factor, asc_integ_coeffs=asc_integ_coeffs, asc_ref_decay=asc_ref_decay, ref_steps=ref_steps, num_neurons=int(pop.num_neurons), num_receptors=int(processed.connectivity.num_receptors), recurrent_max_delay=int(processed.connectivity.recurrent_max_delay), virtual_max_delay=int(processed.connectivity.virtual_max_delay))

def initial_state(constants: GlifConstants, batch_size: int, *, event_capacity: int) -> Dict[str, jnp.ndarray]:
    n = int(constants.num_neurons)
    asc0 = constants.asc_init[:, None, :]
    state = {'v': jnp.broadcast_to(constants.v_m_t[None, :], (batch_size, n)), 'ref_count': jnp.zeros((batch_size, n), dtype=FLOAT_DTYPE), 'asc': jnp.broadcast_to(asc0, (constants.asc_init.shape[0], batch_size, n)), 'syn_y1': jnp.zeros((constants.num_receptors, batch_size, n), dtype=FLOAT_DTYPE), 'syn_y2': jnp.zeros((constants.num_receptors, batch_size, n), dtype=FLOAT_DTYPE), 'buffer_step': jnp.asarray(0, dtype=jnp.int32), 'rate_trace': jnp.zeros((batch_size, 1), dtype=FLOAT_DTYPE)}
    capacity = int(event_capacity)
    if capacity <= 0:
        raise ValueError('event_capacity must be positive.')
    ring_shape = (constants.recurrent_max_delay + 1, capacity)
    state['event_batch_ring'] = jnp.full(ring_shape, -1, dtype=jnp.int32)
    state['event_row_ring'] = jnp.full(ring_shape, -1, dtype=jnp.int32)
    state['event_value_ring'] = jnp.zeros(ring_shape, dtype=FLOAT_DTYPE)
    state['event_count_ring'] = jnp.zeros((constants.recurrent_max_delay + 1,), dtype=jnp.int32)
    return state

def _compact_events_kernel(source_ref, _event_batch_in_ref, _event_row_in_ref, _event_value_in_ref, _count_in_ref, event_batch_ref, event_row_ref, event_value_ref, event_count_ref, *, num_source_rows: int, total_source_values: int, max_events: int, block_size: int) -> None:
    block_id = pl.program_id(0)
    offsets = block_id * block_size + jnp.arange(block_size, dtype=jnp.int32)
    valid = offsets < total_source_values
    batch_idx = offsets // num_source_rows
    source_row = offsets - batch_idx * num_source_rows
    source_values = _pallas_load(source_ref, (batch_idx, source_row), mask=valid, other=0.0)
    is_event = valid & (source_values > 0.0)
    event_i32 = is_event.astype(jnp.int32)
    local_rank = jnp.cumsum(event_i32, axis=0, dtype=jnp.int32) - 1
    block_event_count = jnp.sum(event_i32, axis=0, dtype=jnp.int32)
    global_start = plgpu.atomic_add(event_count_ref, (), block_event_count, mask=True)
    output_index = global_start + local_rank
    store_mask = is_event & (output_index < max_events)
    _pallas_store(event_batch_ref, output_index, batch_idx.astype(jnp.int32), mask=store_mask)
    _pallas_store(event_row_ref, output_index, source_row.astype(jnp.int32), mask=store_mask)
    _pallas_store(event_value_ref, output_index, source_values, mask=store_mask)

def compact_events(sources: jnp.ndarray, *, max_events: int, block_size: int=EVENT_COMPACT_BLOCK_SIZE) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compact dense source rows into padded event tuples."""
    batch_size = int(sources.shape[0])
    num_source_rows = int(sources.shape[1])
    total_source_values = int(batch_size * num_source_rows)
    event_batch0 = jnp.full((int(max_events),), -1, dtype=jnp.int32)
    event_row0 = jnp.full((int(max_events),), -1, dtype=jnp.int32)
    event_value0 = jnp.zeros((int(max_events),), dtype=sources.dtype)
    event_count0 = jnp.zeros((), dtype=jnp.int32)
    compact_call = pl.pallas_call(functools.partial(_compact_events_kernel, num_source_rows=num_source_rows, total_source_values=total_source_values, max_events=int(max_events), block_size=int(block_size)), out_shape=(jax.ShapeDtypeStruct((int(max_events),), jnp.int32), jax.ShapeDtypeStruct((int(max_events),), jnp.int32), jax.ShapeDtypeStruct((int(max_events),), sources.dtype), jax.ShapeDtypeStruct((), jnp.int32)), grid=(pl.cdiv(total_source_values, int(block_size)),), input_output_aliases={1: 0, 2: 1, 3: 2, 4: 3}, compiler_params=_triton_compiler_params(num_warps=4), interpret=False, name='compact_events')
    return compact_call(sources, event_batch0, event_row0, event_value0, event_count0)

@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def compact_events_with_source_grad(sources: jnp.ndarray, max_events: int, block_size: int, gradient_scale: float, gradient_clip: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compact events while differentiating active values at fixed topology."""
    return compact_events(sources, max_events=int(max_events), block_size=int(block_size))

def _compact_events_with_source_grad_fwd(sources: jnp.ndarray, max_events: int, block_size: int, gradient_scale: float, gradient_clip: float):
    del gradient_scale, gradient_clip
    outputs = compact_events(sources, max_events=int(max_events), block_size=int(block_size))
    (event_batch, event_row, _, event_count) = outputs
    return (outputs, (event_batch, event_row, event_count, sources.shape))

def _compact_events_with_source_grad_bwd(max_events: int, block_size: int, gradient_scale: float, gradient_clip: float, residual: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Tuple[int, ...]], cotangents: Tuple[Any, Any, jnp.ndarray, Any]):
    del block_size
    (event_batch, event_row, event_count, source_shape) = residual
    event_value_bar = cotangents[2]
    positions = jnp.arange(int(max_events), dtype=jnp.int32)
    valid = (positions < event_count) & (event_batch >= 0) & (event_row >= 0)
    safe_batch = jnp.maximum(event_batch, 0)
    safe_row = jnp.maximum(event_row, 0)
    propagated_bar = event_value_bar * jnp.asarray(float(gradient_scale), dtype=event_value_bar.dtype)
    if float(gradient_clip) > 0.0:
        propagated_bar = jnp.clip(propagated_bar, -float(gradient_clip), float(gradient_clip))
    source_bar = jnp.zeros(source_shape, dtype=event_value_bar.dtype)
    source_bar = source_bar.at[safe_batch, safe_row].add(jnp.where(valid, propagated_bar, jnp.zeros_like(propagated_bar)))
    return (source_bar,)
compact_events_with_source_grad.defvjp(_compact_events_with_source_grad_fwd, _compact_events_with_source_grad_bwd)

def build_events(sources: jnp.ndarray, *, max_events: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build padded event tuples and the unpadded event count."""
    return compact_events(sources, max_events=int(max_events))

def build_events_with_source_grad(sources: jnp.ndarray, *, max_events: int, gradient_scale: float, gradient_clip: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    return compact_events_with_source_grad(sources, int(max_events), int(EVENT_COMPACT_BLOCK_SIZE), float(gradient_scale), float(gradient_clip))

def _event_csr_kernel(event_batch_ref, event_row_ref, event_value_ref, indptr_ref, cols_ref, data_ref, _out_in_ref, out_ref, *, max_events: int, edge_block_size: int) -> None:
    event_index = pl.program_id(0)
    batch_idx = _pallas_load(event_batch_ref, event_index, mask=event_index < max_events, other=-1)
    source_row = _pallas_load(event_row_ref, event_index, mask=event_index < max_events, other=-1)
    valid_event = (event_index < max_events) & (batch_idx >= 0) & (source_row >= 0)
    source_value = _pallas_load(event_value_ref, event_index, mask=valid_event, other=0.0)
    row_start = _pallas_load(indptr_ref, source_row, mask=valid_event, other=0)
    row_end = _pallas_load(indptr_ref, source_row + 1, mask=valid_event, other=0)
    num_edge_blocks = pl.cdiv(row_end - row_start, jnp.asarray(edge_block_size, dtype=row_start.dtype))

    def body(edge_block_index, _):
        edge_index = row_start + edge_block_index * edge_block_size + jnp.arange(edge_block_size, dtype=jnp.int32)
        edge_mask = valid_event & (edge_index < row_end)
        target_cols = _pallas_load(cols_ref, edge_index, mask=edge_mask, other=0)
        weights = _pallas_load(data_ref, edge_index, mask=edge_mask, other=0.0)
        plgpu.atomic_add(out_ref, (batch_idx, target_cols), (source_value * weights).astype(out_ref.dtype), mask=edge_mask)
        return None
    jax.lax.fori_loop(jnp.int32(0), num_edge_blocks, body, None)

def _event_csr_grad_kernel(event_batch_ref, event_row_ref, event_value_ref, indptr_ref, cols_ref, y_bar_ref, _data_bar_in_ref, data_bar_ref, *, max_events: int, edge_block_size: int) -> None:
    event_index = pl.program_id(0)
    batch_idx = _pallas_load(event_batch_ref, event_index, mask=event_index < max_events, other=-1)
    source_row = _pallas_load(event_row_ref, event_index, mask=event_index < max_events, other=-1)
    valid_event = (event_index < max_events) & (batch_idx >= 0) & (source_row >= 0)
    source_value = _pallas_load(event_value_ref, event_index, mask=valid_event, other=0.0)
    row_start = _pallas_load(indptr_ref, source_row, mask=valid_event, other=0)
    row_end = _pallas_load(indptr_ref, source_row + 1, mask=valid_event, other=0)
    num_edge_blocks = pl.cdiv(row_end - row_start, jnp.asarray(edge_block_size, dtype=row_start.dtype))

    def body(edge_block_index, _):
        edge_index = row_start + edge_block_index * edge_block_size + jnp.arange(edge_block_size, dtype=jnp.int32)
        edge_mask = valid_event & (edge_index < row_end)
        target_cols = _pallas_load(cols_ref, edge_index, mask=edge_mask, other=0)
        cotangents = _pallas_load(y_bar_ref, (batch_idx, target_cols), mask=edge_mask, other=0.0)
        plgpu.atomic_add(data_bar_ref, edge_index, source_value * cotangents, mask=edge_mask)
        return None
    jax.lax.fori_loop(jnp.int32(0), num_edge_blocks, body, None)

def _event_value_grad_kernel(event_batch_ref, event_row_ref, indptr_ref, cols_ref, data_ref, y_bar_ref, _value_bar_in_ref, value_bar_ref, *, max_events: int, edge_block_size: int) -> None:
    event_index = pl.program_id(0)
    batch_idx = _pallas_load(event_batch_ref, event_index, mask=event_index < max_events, other=-1)
    source_row = _pallas_load(event_row_ref, event_index, mask=event_index < max_events, other=-1)
    valid_event = (event_index < max_events) & (batch_idx >= 0) & (source_row >= 0)
    row_start = _pallas_load(indptr_ref, source_row, mask=valid_event, other=0)
    row_end = _pallas_load(indptr_ref, source_row + 1, mask=valid_event, other=0)
    num_edge_blocks = pl.cdiv(row_end - row_start, jnp.asarray(edge_block_size, dtype=row_start.dtype))

    def body(edge_block_index, accumulator):
        edge_index = row_start + edge_block_index * edge_block_size + jnp.arange(edge_block_size, dtype=jnp.int32)
        edge_mask = valid_event & (edge_index < row_end)
        target_cols = _pallas_load(cols_ref, edge_index, mask=edge_mask, other=0)
        weights = _pallas_load(data_ref, edge_index, mask=edge_mask, other=0.0)
        cotangents = _pallas_load(y_bar_ref, (batch_idx, target_cols), mask=edge_mask, other=0.0)
        return accumulator + jnp.sum(jnp.where(edge_mask, weights * cotangents, 0.0))
    value_bar = jax.lax.fori_loop(0, num_edge_blocks, body, jnp.asarray(0.0, dtype=data_ref.dtype))
    _pallas_store(value_bar_ref, event_index, value_bar, mask=event_index < max_events)

def _apply_event_csr(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, indptr: jnp.ndarray, cols: jnp.ndarray, data: jnp.ndarray, shape: Tuple[int, int], *, max_events: int, edge_block_size: int) -> jnp.ndarray:
    out0 = jnp.zeros((int(shape[0]), int(shape[1])), dtype=data.dtype)
    forward_call = pl.pallas_call(functools.partial(_event_csr_kernel, max_events=int(max_events), edge_block_size=int(edge_block_size)), out_shape=jax.ShapeDtypeStruct((int(shape[0]), int(shape[1])), data.dtype), grid=(int(max_events),), input_output_aliases={6: 0}, compiler_params=_triton_compiler_params(num_warps=4), interpret=False, name='event_csr')
    return forward_call(event_batch, event_row, event_value, indptr, cols, data, out0)

def _events_to_dense_sources(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, event_count: jnp.ndarray, *, batch_size: int, num_source_rows: int, max_events: int, dtype: jnp.dtype) -> jnp.ndarray:
    """Reduce duplicate event rows in fixed (batch, row) order before unique-index
    assignment.
    """
    max_events = int(max_events)
    valid = (jnp.arange(max_events, dtype=event_count.dtype) < event_count) & (event_batch >= 0) & (event_row >= 0)
    num_dense = int(batch_size) * int(num_source_rows)
    sentinel = jnp.asarray(num_dense, dtype=jnp.int32)
    safe_batch = jnp.maximum(event_batch, 0).astype(jnp.int32)
    safe_row = jnp.maximum(event_row, 0).astype(jnp.int32)
    flat_keys = safe_batch * jnp.asarray(int(num_source_rows), dtype=jnp.int32) + safe_row
    flat_keys = jnp.where(valid, flat_keys, sentinel)
    order = jnp.argsort(flat_keys, stable=True)
    sorted_keys = flat_keys[order]
    sorted_values = jnp.where(valid, event_value, jnp.zeros_like(event_value)).astype(dtype)[order]
    sorted_valid = sorted_keys < sentinel
    positions = jnp.arange(max_events, dtype=jnp.int32)
    previous_keys = jnp.concatenate([jnp.asarray([sentinel], dtype=sorted_keys.dtype), sorted_keys[:-1]])
    next_keys = jnp.concatenate([sorted_keys[1:], jnp.asarray([sentinel], dtype=sorted_keys.dtype)])
    group_start = sorted_valid & ((positions == 0) | (sorted_keys != previous_keys))
    prefix = jnp.cumsum(sorted_values)
    group_start_positions = jnp.where(group_start, positions, jnp.zeros_like(positions))
    start_positions = jax.lax.associative_scan(jnp.maximum, group_start_positions)
    group_prefix = prefix[start_positions] - sorted_values[start_positions]
    group_running_sum = prefix - group_prefix
    group_end = sorted_valid & ((positions == max_events - 1) | (sorted_keys != next_keys))
    unique_keys = jnp.where(group_end, sorted_keys, sentinel)
    unique_values = jnp.where(group_end, group_running_sum, jnp.zeros_like(group_running_sum))
    dense_flat = jnp.zeros((num_dense,), dtype=dtype)
    dense_flat = dense_flat.at[unique_keys].set(unique_values, mode='drop')
    return dense_flat.reshape((int(batch_size), int(num_source_rows)))

def _csr_matvec_scan(matrix: jsparse.CSR, vectors: jnp.ndarray, *, transpose: bool) -> jnp.ndarray:
    """Accumulate CSR edges sequentially for deterministic value gradients."""
    data = jnp.asarray(matrix.data)
    cols = jnp.asarray(matrix.indices, dtype=jnp.int32)
    indptr = jnp.asarray(matrix.indptr, dtype=jnp.int32)
    (num_rows, num_cols) = (int(matrix.shape[0]), int(matrix.shape[1]))
    if vectors.ndim != 2:
        raise ValueError('ordered CSR matvec expects a [batch, feature] array')
    batch_size = int(vectors.shape[0])
    output_size = num_cols if bool(transpose) else num_rows
    output_dtype = jnp.result_type(vectors, data)
    output0 = jnp.zeros((batch_size, output_size), dtype=output_dtype)
    edge_count = int(data.shape[0])
    edge_indices = jnp.arange(edge_count, dtype=jnp.int32)
    source_rows = jnp.searchsorted(indptr, edge_indices, side='right') - 1

    def body(edge_index: jnp.ndarray, output: jnp.ndarray) -> jnp.ndarray:
        if bool(transpose):
            output_index = cols[edge_index]
            contribution = (vectors[:, source_rows[edge_index]] * data[edge_index]).astype(output.dtype)
        else:
            output_index = source_rows[edge_index]
            contribution = (vectors[:, cols[edge_index]] * data[edge_index]).astype(output.dtype)
        old = jax.lax.dynamic_slice(output, (jnp.asarray(0, dtype=jnp.int32), output_index), (batch_size, 1))
        return jax.lax.dynamic_update_slice(output, old + contribution[:, None], (jnp.asarray(0, dtype=jnp.int32), output_index))
    return jax.lax.fori_loop(0, edge_count, body, output0)

def _stable_sorted_segment_block(keys: jnp.ndarray, values: jnp.ndarray, valid: jnp.ndarray, *, num_targets: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Sort a fixed-size edge block by target and reduce duplicate targets in order."""
    block_size = int(keys.shape[0])
    sentinel = jnp.asarray(int(num_targets), dtype=jnp.int32)
    safe_keys = jnp.asarray(keys, dtype=jnp.int32)
    safe_keys = jnp.where(valid, safe_keys, sentinel)
    order = jnp.argsort(safe_keys, stable=True)
    sorted_keys = safe_keys[order]
    sorted_values = jnp.where(valid, values, jnp.zeros_like(values))[order]
    sorted_valid = sorted_keys < sentinel
    positions = jnp.arange(block_size, dtype=jnp.int32)
    previous_keys = jnp.concatenate([jnp.asarray([sentinel], dtype=sorted_keys.dtype), sorted_keys[:-1]])
    next_keys = jnp.concatenate([sorted_keys[1:], jnp.asarray([sentinel], dtype=sorted_keys.dtype)])
    group_start = sorted_valid & ((positions == 0) | (sorted_keys != previous_keys))
    prefix = jnp.cumsum(sorted_values)
    group_start_positions = jnp.where(group_start, positions, jnp.zeros_like(positions))
    start_positions = jax.lax.associative_scan(jnp.maximum, group_start_positions)
    group_prefix = prefix[start_positions] - sorted_values[start_positions]
    group_running_sum = prefix - group_prefix
    group_end = sorted_valid & ((positions == block_size - 1) | (sorted_keys != next_keys))
    update_keys = jnp.where(group_end, sorted_keys, sentinel)
    update_values = jnp.where(group_end, group_running_sum, jnp.zeros_like(group_running_sum))
    return (update_keys, update_values)

def add_capacity_overflow_sentinel(values: jnp.ndarray, event_count: jnp.ndarray, max_events: int) -> jnp.ndarray:
    """Poison outputs with NaN when the padded event buffer is full."""
    capacity = jnp.asarray(int(max_events), dtype=event_count.dtype)
    overflow = event_count > capacity
    return values + jnp.asarray(jnp.where(overflow, jnp.nan, 0.0), dtype=values.dtype)

def _apply_event_csr_grad(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, indptr: jnp.ndarray, cols: jnp.ndarray, y_bar: jnp.ndarray, nnz: int, *, max_events: int, edge_block_size: int) -> jnp.ndarray:
    data_bar0 = jnp.zeros((int(nnz),), dtype=y_bar.dtype)
    data_grad_call = pl.pallas_call(functools.partial(_event_csr_grad_kernel, max_events=int(max_events), edge_block_size=int(edge_block_size)), out_shape=jax.ShapeDtypeStruct((int(nnz),), y_bar.dtype), grid=(int(max_events),), input_output_aliases={6: 0}, compiler_params=_triton_compiler_params(num_warps=4), interpret=False, name='event_csr_grad')
    return data_grad_call(event_batch, event_row, event_value, indptr, cols, y_bar, data_bar0)

def _apply_event_value_grad(event_batch: jnp.ndarray, event_row: jnp.ndarray, indptr: jnp.ndarray, cols: jnp.ndarray, data: jnp.ndarray, y_bar: jnp.ndarray, *, max_events: int, edge_block_size: int) -> jnp.ndarray:
    value_bar0 = jnp.zeros((int(max_events),), dtype=y_bar.dtype)
    value_grad_call = pl.pallas_call(functools.partial(_event_value_grad_kernel, max_events=int(max_events), edge_block_size=int(edge_block_size)), out_shape=jax.ShapeDtypeStruct((int(max_events),), y_bar.dtype), grid=(int(max_events),), input_output_aliases={6: 0}, compiler_params=_triton_compiler_params(num_warps=4), interpret=False, name='event_value_grad')
    return value_grad_call(event_batch, event_row, indptr, cols, data, y_bar, value_bar0)

@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9))
def apply_event_csr(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, event_count: jnp.ndarray, data: jnp.ndarray, indptr: jnp.ndarray, cols: jnp.ndarray, shape: Tuple[int, int], max_events: int, edge_block_size: int) -> jnp.ndarray:
    out = _apply_event_csr(event_batch, event_row, event_value, indptr, cols, data, (int(shape[0]), int(shape[1])), max_events=int(max_events), edge_block_size=int(edge_block_size))
    return add_capacity_overflow_sentinel(out, event_count, int(max_events))

def _apply_event_csr_fwd(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, event_count: jnp.ndarray, data: jnp.ndarray, indptr: jnp.ndarray, cols: jnp.ndarray, shape: Tuple[int, int], max_events: int, edge_block_size: int) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    out = _apply_event_csr(event_batch, event_row, event_value, indptr, cols, data, (int(shape[0]), int(shape[1])), max_events=int(max_events), edge_block_size=int(edge_block_size))
    guarded_out = add_capacity_overflow_sentinel(out, event_count, int(max_events))
    return (guarded_out, (event_batch, event_row, event_value, event_count, data, indptr, cols))

def _apply_event_csr_bwd(shape: Tuple[int, int], max_events: int, edge_block_size: int, residual: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray], y_bar: jnp.ndarray) -> Tuple[None, None, jnp.ndarray, None, jnp.ndarray, None, None]:
    (event_batch, event_row, event_value, event_count, data, indptr, cols) = residual
    clean_y_bar = jnp.nan_to_num(y_bar, nan=0.0, posinf=0.0, neginf=0.0)
    data_bar = _apply_event_csr_grad(event_batch, event_row, event_value, indptr, cols, clean_y_bar, int(cols.shape[0]), max_events=int(max_events), edge_block_size=int(edge_block_size))
    event_value_bar = _apply_event_value_grad(event_batch, event_row, indptr, cols, data, clean_y_bar, max_events=int(max_events), edge_block_size=int(edge_block_size))
    return (None, None, event_value_bar, None, data_bar, None, None)
apply_event_csr.defvjp(_apply_event_csr_fwd, _apply_event_csr_bwd)

def merge_events(candidate_batch: jnp.ndarray, candidate_row: jnp.ndarray, candidate_value: jnp.ndarray, candidate_valid: jnp.ndarray, event_count: jnp.ndarray, *, max_events: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    compact_indices = jnp.nonzero(candidate_valid, size=int(max_events), fill_value=-1)[0]
    safe_indices = jnp.maximum(compact_indices, 0)
    event_batch = jnp.where(compact_indices >= 0, candidate_batch[safe_indices], jnp.asarray(-1, dtype=jnp.int32))
    event_row = jnp.where(compact_indices >= 0, candidate_row[safe_indices], jnp.asarray(-1, dtype=jnp.int32))
    event_value = jnp.where(compact_indices >= 0, candidate_value[safe_indices], jnp.zeros((int(max_events),), dtype=candidate_value.dtype))
    return (event_batch.astype(jnp.int32), event_row.astype(jnp.int32), event_value, event_count.astype(jnp.int32))

def build_step_events(state: Dict[str, jnp.ndarray], window_input: WindowBatch, step_idx: jnp.ndarray, constants: GlifConstants, spec: SimulationSpec) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    max_events = int(spec.max_events)
    input_capacity = int(window_input.event_indices.shape[2])
    num_virtual_sources = int(spec.num_virtual_sources)
    virtual_source_base = int(constants.recurrent_max_delay) * int(constants.num_neurons)
    batch_size = int(window_input.event_indices.shape[0])
    candidate_batches = []
    candidate_rows = []
    candidate_values = []
    candidate_valids = []
    total_count = jnp.asarray(0, dtype=jnp.int32)
    input_overflow_rows = jnp.asarray(0, dtype=jnp.int32)
    positions = jnp.arange(max_events, dtype=jnp.int32)
    for delay in range(1, constants.recurrent_max_delay + 1):
        slot = (state['buffer_step'] - delay) % (constants.recurrent_max_delay + 1)
        delayed_batch = state['event_batch_ring'][slot]
        delayed_row = state['event_row_ring'][slot]
        delayed_value = state['event_value_ring'][slot]
        delayed_count = state['event_count_ring'][slot]
        candidate_batches.append(delayed_batch)
        candidate_rows.append(delayed_row + jnp.asarray((delay - 1) * constants.num_neurons, dtype=jnp.int32))
        candidate_values.append(delayed_value)
        candidate_valids.append((positions < delayed_count) & (delayed_batch >= 0) & (delayed_row >= 0))
        total_count = total_count + delayed_count
    batch_grid = jnp.broadcast_to(jnp.arange(batch_size, dtype=jnp.int32)[:, None], (batch_size, input_capacity)).reshape(-1)
    for delay in range(1, constants.virtual_max_delay + 1):
        raw_row_idx = step_idx - int(delay)
        row_idx = jnp.maximum(raw_row_idx, 0)
        valid_step = raw_row_idx >= 0
        event_indices = window_input.event_indices[:, row_idx, :]
        event_weights = window_input.event_weights[:, row_idx, :]
        row_counts = window_input.row_counts[:, row_idx]
        flat_indices = event_indices.reshape(-1)
        flat_weights = event_weights.reshape(-1)
        candidate_batches.append(batch_grid)
        candidate_rows.append(flat_indices + jnp.asarray(virtual_source_base + (int(delay) - 1) * num_virtual_sources, dtype=jnp.int32))
        candidate_values.append(flat_weights)
        candidate_valids.append(valid_step & (flat_indices >= 0) & (flat_weights > 0.0))
        total_count = total_count + jnp.where(valid_step, jnp.sum(row_counts), jnp.asarray(0, dtype=jnp.int32))
        input_overflow_rows = input_overflow_rows + jnp.where(valid_step, jnp.sum(row_counts > input_capacity).astype(jnp.int32), jnp.asarray(0, dtype=jnp.int32))
    candidate_batch = jnp.concatenate(candidate_batches, axis=0)
    candidate_row = jnp.concatenate(candidate_rows, axis=0)
    candidate_value = jnp.concatenate(candidate_values, axis=0)
    candidate_valid = jnp.concatenate(candidate_valids, axis=0)
    overflow_bonus = jnp.where(input_overflow_rows > 0, jnp.asarray(max_events, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32))
    return merge_events(candidate_batch, candidate_row, candidate_value, candidate_valid, total_count + overflow_bonus, max_events=max_events)

def apply_event_updates(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, event_count: jnp.ndarray, params: SynapseParams, spec: SimulationSpec, output_shape: Tuple[int, int]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    updates = apply_event_csr(event_batch, event_row, event_value, event_count, params.weights, spec.csr_indptr, spec.csr_cols, output_shape, spec.max_events, spec.edge_block_size)
    return (updates, event_count.astype(FLOAT_DTYPE))

def glif_step(constants: GlifConstants, state: Dict[str, jnp.ndarray], syn_inputs: jnp.ndarray, membrane_input: Optional[jnp.ndarray]=None, surrogate_gradient_scale: float=0.3, numerical_quantum: float=0.0) -> Tuple[Dict[str, jnp.ndarray], jnp.ndarray]:
    if float(numerical_quantum) < 0.0:
        raise ValueError('numerical_quantum must be non-negative')

    def quantize(values: jnp.ndarray) -> jnp.ndarray:
        if float(numerical_quantum) == 0.0:
            return values
        quantum = jnp.asarray(float(numerical_quantum), dtype=values.dtype)
        rounded = jnp.round(values / quantum) * quantum
        return values + jax.lax.stop_gradient(rounded - values)
    v = state['v']
    ref_count = state['ref_count']
    asc = state['asc']
    syn_inputs = quantize(jnp.asarray(syn_inputs))
    syn_y1 = state['syn_y1']
    syn_y2 = state['syn_y2']
    in_ref = jax.lax.stop_gradient(ref_count > 0.0)
    ref_count_dec = jnp.maximum(ref_count - 1.0, 0.0)
    in_ref_mask = in_ref.astype(FLOAT_DTYPE)
    not_ref_mask = 1.0 - in_ref_mask
    alpha_decay = constants.alpha_decay[:, None, :]
    alpha_input_scaling = constants.alpha_input_scaling[:, None, :]
    alpha_coupling = constants.alpha_coupling[:, None, :]
    new_syn_y1 = alpha_decay * syn_y1 + alpha_input_scaling * jnp.moveaxis(syn_inputs, 0, 1)
    new_syn_y2 = alpha_decay * syn_y2 + alpha_coupling * syn_y1
    asc_contribution = jnp.sum(asc * constants.asc_integ_coeffs[:, None, :], axis=0)
    total_asc_current = not_ref_mask * asc_contribution
    if membrane_input is None:
        membrane_current = jnp.zeros_like(total_asc_current)
    else:
        membrane_current = jnp.asarray(membrane_input, dtype=total_asc_current.dtype)
    decayed_asc = asc * constants.asc_decay_factor[:, None, :]
    new_asc = in_ref_mask[None, :, :] * asc + (1.0 - in_ref_mask[None, :, :]) * decayed_asc
    syn_contribution = jnp.sum(constants.p31[:, None, :] * syn_y1 + constants.p32[:, None, :] * syn_y2, axis=0)
    base_delta_t = (total_asc_current + membrane_current) * constants.p30[None, :] / constants.safe_scale[None, :]
    syn_delta_t = syn_contribution / constants.safe_scale[None, :]
    v_base = constants.e_l_t[None, :] + (v - constants.e_l_t[None, :]) * constants.p33[None, :] + base_delta_t
    v_candidate = in_ref_mask * constants.v_reset_t[None, :] + not_ref_mask * (v_base + syn_delta_t)
    v_candidate = quantize(v_candidate)
    threshold_gap = constants.v_th_t - constants.e_l_t
    safe_threshold_gap = threshold_gap + (jnp.abs(threshold_gap) < 1e-08).astype(FLOAT_DTYPE) * 1e-08
    membrane_normalized = (v_candidate - constants.v_th_t[None, :]) / safe_threshold_gap[None, :]
    surrogate_spikes = spike_surrogate(membrane_normalized)
    hard_spikes = jax.lax.stop_gradient(surrogate_spikes)
    spikes = (hard_spikes + jnp.asarray(float(surrogate_gradient_scale), dtype=surrogate_spikes.dtype) * (surrogate_spikes - hard_spikes)) * not_ref_mask
    new_v = v_candidate + spikes * (constants.v_reset_t[None, :] - v_candidate)
    spike_response = constants.asc_amps[:, None, :] + new_asc * constants.asc_ref_decay[:, None, :]
    final_asc = new_asc + spikes[None, :, :] * (spike_response - new_asc)
    new_ref_count = ref_count_dec + spikes * (constants.ref_steps[None, :] - ref_count_dec)
    next_state = dict(state)
    next_state.update({'v': new_v, 'ref_count': new_ref_count, 'asc': final_asc, 'syn_y1': new_syn_y1, 'syn_y2': new_syn_y2})
    return (next_state, spikes)

def initial_feature_state(constants: GlifConstants, spec: SimulationSpec, batch_size: int) -> Dict[str, jnp.ndarray]:
    state = initial_state(constants, int(batch_size), event_capacity=spec.max_events)
    state['rate_trace'] = jnp.zeros((int(batch_size), int(spec.sample_neuron_indices.shape[0])), dtype=FLOAT_DTYPE)
    return state

def simulate_activity_features_stateful(params: SynapseParams, constants: GlifConstants, spec: SimulationSpec, window_batch: WindowBatch, state: Dict[str, jnp.ndarray]) -> Tuple[SimulationResult, Dict[str, jnp.ndarray]]:
    batch_size = int(window_batch.event_indices.shape[0])
    num_sampled_neurons = int(spec.sample_neuron_indices.shape[0])
    frame_acc0 = jnp.zeros((batch_size, spec.frames_per_window, num_sampled_neurons), dtype=FLOAT_DTYPE)
    initial_carry = SimulationCarry(state=state, frame_acc=frame_acc0, membrane_acc=jnp.zeros_like(frame_acc0), spike_sum=jnp.asarray(0.0, dtype=FLOAT_DTYPE), sampled_spike_sum=jnp.asarray(0.0, dtype=FLOAT_DTYPE), event_sum=jnp.asarray(0.0, dtype=FLOAT_DTYPE), event_max=jnp.asarray(0.0, dtype=FLOAT_DTYPE), event_overflow=jnp.asarray(0.0, dtype=FLOAT_DTYPE))

    def scan_step(carry: SimulationCarry, step_idx: jnp.ndarray) -> Tuple[SimulationCarry, None]:
        state = carry.state
        detach_now = jnp.asarray(False)
        if spec.detach_at_warmup:
            detach_now = detach_now | (step_idx == int(spec.warmup_steps))
        if int(spec.bptt_truncate_steps) > 0:
            relative_step = step_idx - int(spec.warmup_steps)
            detach_now = detach_now | (relative_step > 0) & (relative_step % int(spec.bptt_truncate_steps) == 0)
        if spec.detach_at_warmup or int(spec.bptt_truncate_steps) > 0:
            state = jax.tree_util.tree_map(lambda value: jax.lax.cond(detach_now, lambda operand: jax.lax.stop_gradient(operand), lambda operand: operand, value), state)
        event_count = jnp.asarray(0.0, dtype=FLOAT_DTYPE)
        (event_batch, event_row, event_value, event_count) = build_step_events(state, window_batch, step_idx, constants, spec)
        (updates, event_count) = apply_event_updates(event_batch, event_row, event_value, event_count, params, spec, (batch_size, int(spec.csr_shape[1])))
        syn_updates = updates.reshape((batch_size, constants.num_receptors, constants.num_neurons))
        event_sum = carry.event_sum
        event_max = carry.event_max
        event_overflow = carry.event_overflow
        event_sum = event_sum + event_count
        event_max = jnp.maximum(event_max, event_count)
        overflow = event_count > float(spec.max_events)
        event_overflow = event_overflow + overflow.astype(FLOAT_DTYPE)
        (state, spikes) = glif_step(constants, state, syn_updates, surrogate_gradient_scale=spec.surrogate_gradient_scale, numerical_quantum=spec.numerical_quantum)
        write_slot = state['buffer_step']
        state = dict(state)
        if spec.propagate_event_gradients:
            (spike_batch, spike_row, spike_value, spike_count) = build_events_with_source_grad(spikes, max_events=spec.max_events, gradient_scale=spec.event_gradient_scale, gradient_clip=spec.event_gradient_clip)
        else:
            (spike_batch, spike_row, spike_value, spike_count) = build_events(jax.lax.stop_gradient(spikes), max_events=spec.max_events)
        state['event_batch_ring'] = state['event_batch_ring'].at[write_slot].set(spike_batch)
        state['event_row_ring'] = state['event_row_ring'].at[write_slot].set(spike_row)
        state['event_value_ring'] = state['event_value_ring'].at[write_slot].set(spike_value)
        state['event_count_ring'] = state['event_count_ring'].at[write_slot].set(spike_count)
        state['buffer_step'] = (state['buffer_step'] + 1) % (constants.recurrent_max_delay + 1)
        sampled_spikes = spikes[:, spec.sample_neuron_indices]
        spike_sum = carry.spike_sum + jnp.sum(spikes)
        sampled_spike_sum = carry.sampled_spike_sum + jnp.sum(sampled_spikes)
        active = step_idx >= spec.warmup_steps
        spike_rates = sampled_spikes / spec.dt_sec
        updated_trace = spec.rate_filter_alpha * state['rate_trace'] + (1.0 - spec.rate_filter_alpha) * spike_rates
        state['rate_trace'] = jnp.where(active, updated_trace, state['rate_trace'])
        frame_idx = spec.frame_step_index[step_idx]
        frame_valid = frame_idx >= 0
        safe_idx = jnp.maximum(frame_idx, 0)
        add_value = jnp.where(frame_valid, state['rate_trace'], jnp.zeros_like(state['rate_trace']))
        frame_acc = carry.frame_acc.at[:, safe_idx, :].add(add_value)
        sampled_v = state['v'][:, spec.sample_neuron_indices]
        sampled_rest = constants.e_l_t[spec.sample_neuron_indices][None, :]
        sampled_threshold = constants.v_th_t[spec.sample_neuron_indices][None, :]
        membrane_scale = sampled_threshold - sampled_rest
        membrane_scale = membrane_scale + (jnp.abs(membrane_scale) < 1e-08).astype(FLOAT_DTYPE) * 1e-08
        membrane_value = (sampled_v - sampled_rest) / membrane_scale
        membrane_add = jnp.where(frame_valid, membrane_value, jnp.zeros_like(membrane_value))
        membrane_acc = carry.membrane_acc.at[:, safe_idx, :].add(membrane_add)
        return (SimulationCarry(state=state, frame_acc=frame_acc, membrane_acc=membrane_acc, spike_sum=spike_sum, sampled_spike_sum=sampled_spike_sum, event_sum=event_sum, event_max=event_max, event_overflow=event_overflow), None)
    (final_carry, _) = jax.lax.scan(scan_step, initial_carry, jnp.arange(spec.total_steps, dtype=jnp.int32))
    frame_rates = final_carry.frame_acc / spec.frame_counts[None, :, None]
    radius = spec.temporal_context_bins // 2
    padded = jnp.pad(frame_rates, ((0, 0), (radius, radius), (0, 0)), mode='edge')
    context = [padded[:, offset:offset + spec.frames_per_window, :] for offset in range(spec.temporal_context_bins)]
    features = jnp.concatenate(context, axis=2) / spec.rate_scale
    frame_membrane = final_carry.membrane_acc / spec.frame_counts[None, :, None]
    padded_membrane = jnp.pad(frame_membrane, ((0, 0), (radius, radius), (0, 0)), mode='edge')
    membrane_context = [padded_membrane[:, offset:offset + spec.frames_per_window, :] for offset in range(spec.temporal_context_bins)]
    membrane_features = jnp.concatenate(membrane_context, axis=2)
    event_mean = final_carry.event_sum / jnp.asarray(max(1, int(spec.total_steps)), dtype=FLOAT_DTYPE)
    event_capacity = jnp.asarray(spec.max_events, dtype=FLOAT_DTYPE)
    capacity_alignment = jnp.asarray(float(EVENT_CAPACITY_ALIGNMENT), dtype=FLOAT_DTYPE)
    recommended_raw = final_carry.event_max * jnp.asarray(EVENT_CAPACITY_HEADROOM, dtype=FLOAT_DTYPE)
    event_recommended = jnp.maximum(capacity_alignment, jnp.ceil(recommended_raw / capacity_alignment) * capacity_alignment)
    return (SimulationResult(features=features, membrane_features=membrane_features, network_spike_sum=final_carry.spike_sum, sampled_spike_sum=final_carry.sampled_spike_sum, event_sum=final_carry.event_sum, event_max=final_carry.event_max, event_mean=event_mean, event_overflow=final_carry.event_overflow, event_capacity=event_capacity, event_recommended=event_recommended), final_carry.state)

def simulate_activity_features(params: SynapseParams, constants: GlifConstants, spec: SimulationSpec, window_batch: WindowBatch) -> SimulationResult:
    state = initial_feature_state(constants, spec, int(window_batch.event_indices.shape[0]))
    (result, _) = simulate_activity_features_stateful(params, constants, spec, window_batch, state)
    return result
