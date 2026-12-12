"""Optimizer and input helpers for orientation experiments."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import jax
import jax.numpy as jnp
import numpy as np
import enactome.api as glif3

Array = jax.Array

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class AdamState:
    m: Any
    v: Any
    step: Array

    def tree_flatten(self):
        return (self.m, self.v, self.step), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        m, v, step = children
        return cls(m=m, v=v, step=step)


def _tree_zeros_like(tree: Any) -> Any:
    return jax.tree_util.tree_map(jnp.zeros_like, tree)


def init_adam(params: Any) -> AdamState:
    return AdamState(m=_tree_zeros_like(params), v=_tree_zeros_like(params), step=jnp.asarray(0, dtype=jnp.int32))


def adam_update(
    params: Any,
    grads: Any,
    state: AdamState,
    *,
    learning_rate: Any,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-8,
) -> Tuple[Any, AdamState]:
    step = state.step + jnp.asarray(1, dtype=state.step.dtype)
    m = jax.tree_util.tree_map(lambda m0, g: beta1 * m0 + (1.0 - beta1) * g, state.m, grads)
    v = jax.tree_util.tree_map(lambda v0, g: beta2 * v0 + (1.0 - beta2) * jnp.square(g), state.v, grads)
    b1 = 1.0 - beta1 ** step.astype(jnp.float32)
    b2 = 1.0 - beta2 ** step.astype(jnp.float32)

    def apply_one(lr_value: Any, p: Array, m_i: Array, v_i: Array) -> Array:
        m_hat = m_i / b1
        v_hat = v_i / b2
        lr = jnp.asarray(lr_value, dtype=jnp.asarray(p).dtype)
        return p - lr * m_hat / (jnp.sqrt(v_hat) + float(eps))

    if isinstance(params, dict) and isinstance(learning_rate, Mapping):
        default_lr = learning_rate.get("default", 0.0)
        new_params: Dict[str, Any] = {}
        for key in params:
            lr = learning_rate.get(key, default_lr)
            new_params[key] = jax.tree_util.tree_map(
                lambda p, m_i, v_i, lr=lr: apply_one(lr, p, m_i, v_i),
                params[key],
                m[key],
                v[key],
            )
    else:
        new_params = jax.tree_util.tree_map(
            lambda p, m_i, v_i: apply_one(learning_rate, p, m_i, v_i),
            params,
            m,
            v,
        )
    return new_params, AdamState(m=m, v=v, step=step)


def sanitize_nonfinite_tree(tree: Any) -> Tuple[Any, Array]:
    leaves = [jnp.asarray(x) for x in jax.tree_util.tree_leaves(tree)]
    if not leaves:
        count = jnp.asarray(0, dtype=jnp.int32)
    else:
        count = sum(jnp.sum(~jnp.isfinite(x)).astype(jnp.int32) for x in leaves)
    sanitized = jax.tree_util.tree_map(
        lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)),
        tree,
    )
    return sanitized, count


def _combine_scalar_norms(norms: Sequence[Array]) -> Array:
    if not norms:
        return jnp.asarray(0.0, dtype=jnp.float32)
    values = jnp.stack([jnp.asarray(norm, dtype=jnp.float32) for norm in norms])
    max_abs = jnp.max(jnp.abs(values))
    safe_max_abs = jnp.maximum(max_abs, 1.0e-30)
    scaled_sum = jnp.sum(jnp.square(values / safe_max_abs))
    return jnp.where(max_abs > 0.0, max_abs * jnp.sqrt(scaled_sum), jnp.asarray(0.0, dtype=jnp.float32))


def _clip_grad_tree_global(grads: Any, max_norm: float) -> Tuple[Any, Array, Array, Array, Array]:
    grads, nonfinite_count = sanitize_nonfinite_tree(grads)
    leaves = [jnp.asarray(x) for x in jax.tree_util.tree_leaves(grads) if jnp.asarray(x).size]
    if not leaves:
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return grads, zero, nonfinite_count, jnp.asarray(1.0, dtype=jnp.float32), zero
    grad_max_abs = jnp.asarray(0.0, dtype=jnp.float32)
    for x in leaves:
        grad_max_abs = jnp.maximum(grad_max_abs, jnp.max(jnp.abs(x)))
    safe_max_abs = jnp.maximum(grad_max_abs, 1.0e-30)
    scaled_sq_sum = sum(jnp.sum(jnp.square(x / safe_max_abs)) for x in leaves)
    scaled_norm = jnp.sqrt(scaled_sq_sum)
    norm = jnp.where(grad_max_abs > 0.0, grad_max_abs * scaled_norm, jnp.asarray(0.0, dtype=jnp.float32))
    if float(max_norm) <= 0.0:
        return grads, norm, nonfinite_count, jnp.asarray(1.0, dtype=jnp.float32), grad_max_abs
    # Compute scale as (max_norm / max_abs) / scaled_norm so clipping remains
    # finite even when max_abs * scaled_norm would overflow in float32.
    raw_scale = (float(max_norm) / safe_max_abs) / jnp.maximum(scaled_norm, 1.0e-30)
    scale = jnp.where(
        grad_max_abs > 0.0,
        jnp.minimum(jnp.asarray(1.0, dtype=jnp.float32), raw_scale),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    return jax.tree_util.tree_map(lambda g: g * scale, grads), norm, nonfinite_count, scale, grad_max_abs


def clip_grads(grads: Any, max_norm: float) -> Tuple[Any, Array, Array, Array, Array]:
    """Clip each trainable parameter group independently to preserve heterogeneous gradient
    scales.
    """
    if not isinstance(grads, dict):
        return _clip_grad_tree_global(grads, max_norm)

    clipped: Dict[str, Any] = {}
    norms = []
    scales = []
    max_abses = []
    nonfinite_counts = []
    for key in sorted(grads):
        clipped_value, norm, nonfinite_count, scale, grad_max_abs = _clip_grad_tree_global(
            grads[key],
            max_norm,
        )
        clipped[key] = clipped_value
        norms.append(norm)
        scales.append(scale)
        max_abses.append(grad_max_abs)
        nonfinite_counts.append(nonfinite_count)

    if not norms:
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return clipped, zero, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1.0, dtype=jnp.float32), zero
    total_norm = _combine_scalar_norms(norms)
    min_scale = jnp.min(jnp.stack([jnp.asarray(scale, dtype=jnp.float32) for scale in scales]))
    max_abs = jnp.max(jnp.stack([jnp.asarray(value, dtype=jnp.float32) for value in max_abses]))
    nonfinite_total = jnp.sum(jnp.stack([jnp.asarray(count, dtype=jnp.int32) for count in nonfinite_counts]))
    return clipped, total_norm, nonfinite_total, min_scale, max_abs


def _segment_sum_by_index(values: Array, indices: Array, size: int) -> Array:
    values = jnp.asarray(values, dtype=jnp.float32)
    indices = jnp.asarray(indices, dtype=jnp.int32)
    if int(values.size) == 0 or int(indices.size) == 0 or int(size) <= 0:
        return jnp.zeros((max(0, int(size)),), dtype=jnp.float32)
    return jnp.zeros((int(size),), dtype=jnp.float32).at[indices].add(values)


def _segment_abs_sum_by_index(values: Array, indices: Array, size: int) -> Array:
    return _segment_sum_by_index(jnp.abs(jnp.asarray(values, dtype=jnp.float32)), indices, int(size))


def _frame_step_index(total_steps: int, warmup_steps: int, frames_per_window: int, steps_per_frame: int) -> np.ndarray:
    frame_idx = np.full((int(total_steps),), -1, dtype=np.int32)
    for frame in range(int(frames_per_window)):
        start = int(warmup_steps) + frame * int(steps_per_frame)
        stop = min(start + int(steps_per_frame), int(total_steps))
        if start < int(total_steps):
            frame_idx[start:stop] = frame
    return frame_idx


def build_simulation_spec(
    bundle: Any,
    *,
    sample_neuron_indices: np.ndarray,
    window_frames: int,
    sampling_rate: float,
    dt_ms: float,
    warmup_ms: float,
    rate_tau_ms: float,
    rate_scale: float,
    max_events: int,
    temporal_context_bins: int = 1,
    edge_block_size: int = 256,
    checkpoint_weights: Optional[Dict[Tuple[Any, ...], Any]] = None,
    include_sonata_virtual: bool = True,
) -> Tuple[glif3.SimulationSpec, glif3.CSRSpec]:
    processed = bundle.processed_data
    checkpoint_weights = checkpoint_weights or {}
    recurrent = glif3.build_fused_csr_spec(
        processed.connectivity.csr_triplets,
        checkpoint_weights,
        prefix=("network", "recurrent_conn"),
        num_sources=int(processed.population.num_neurons),
        num_targets=int(processed.population.num_neurons),
        num_receptors=int(processed.connectivity.num_receptors),
        max_delay=int(processed.connectivity.recurrent_max_delay),
    )
    if bool(include_sonata_virtual):
        virtual = glif3.build_fused_csr_spec(
            processed.connectivity.virtual_csr_triplets,
            checkpoint_weights,
            prefix=("network", "virtual_conn"),
            num_sources=len(processed.connectivity.virtual_id_list),
            num_targets=int(processed.population.num_neurons),
            num_receptors=int(processed.connectivity.num_receptors),
            max_delay=int(processed.connectivity.virtual_max_delay),
        )
        csr = glif3.merge_csr_specs(recurrent, virtual)
        num_virtual_sources = len(processed.connectivity.virtual_id_list)
    else:
        csr = recurrent
        num_virtual_sources = 0
    steps_per_frame = max(1, int(round(1000.0 / (float(sampling_rate) * float(dt_ms)))))
    warmup_steps = int(round(float(warmup_ms) / float(dt_ms)))
    total_steps = warmup_steps + int(window_frames) * steps_per_frame
    frame_idx = _frame_step_index(total_steps, warmup_steps, int(window_frames), steps_per_frame)
    frame_counts = np.full((int(window_frames),), steps_per_frame, dtype=np.float32)
    dt_sec = float(dt_ms) / 1000.0
    tau_sec = max(float(rate_tau_ms) / 1000.0, dt_sec)
    return (
        glif3.SimulationSpec(
            csr_shape=csr.shape,
            csr_indptr=csr.indptr,
            csr_cols=csr.cols,
            num_virtual_sources=int(num_virtual_sources),
            sample_neuron_indices=jnp.asarray(sample_neuron_indices, dtype=jnp.int32),
            frame_step_index=jnp.asarray(frame_idx, dtype=jnp.int32),
            frame_counts=jnp.asarray(frame_counts, dtype=jnp.float32),
            total_steps=int(total_steps),
            warmup_steps=int(warmup_steps),
            frames_per_window=int(window_frames),
            temporal_context_bins=int(temporal_context_bins),
            rate_filter_alpha=float(math.exp(-dt_sec / tau_sec)),
            dt_sec=float(dt_sec),
            rate_scale=float(rate_scale),
            max_events=int(max_events),
            edge_block_size=int(edge_block_size),
        ),
        csr,
    )


def _frame_inputs_to_step_inputs(frame_inputs_ti: Array, spec: glif3.SimulationSpec) -> Array:
    frame_inputs_ti = jnp.asarray(frame_inputs_ti, dtype=jnp.float32)
    if int(frame_inputs_ti.shape[1]) == 0:
        return jnp.zeros((int(spec.total_steps), 0), dtype=jnp.float32)
    step_dt_ms = float(spec.dt_sec) * 1000.0
    steps_per_frame = max(
        1,
        int(round((int(spec.total_steps) - int(spec.warmup_steps)) / max(1, int(spec.frames_per_window)))),
    )
    frame_dt_ms = float(steps_per_frame) * step_dt_ms
    t_frames = jnp.arange(frame_inputs_ti.shape[0], dtype=jnp.float32) * frame_dt_ms
    t_steps = (jnp.arange(int(spec.total_steps), dtype=jnp.float32) - float(spec.warmup_steps)) * step_dt_ms
    return jax.vmap(lambda y: jnp.interp(t_steps, t_frames, y), in_axes=1, out_axes=1)(frame_inputs_ti)


def _structured_external_drive(
    step_input: Array,
    projection_channels: Array,
    projection_targets: Array,
    projection_weights: Array,
    projection_bias: Array,
    *,
    num_neurons: int,
) -> Array:
    drive = jnp.zeros((int(num_neurons),), dtype=jnp.float32)
    bias = jnp.asarray(projection_bias, dtype=jnp.float32)
    if int(bias.size) == int(num_neurons):
        drive = drive + bias
    if int(projection_targets.shape[0]) == 0:
        return drive
    edge_values = projection_weights * step_input[projection_channels]
    return drive.at[projection_targets].add(edge_values)
