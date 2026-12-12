"""Small JAX training helpers shared by simulator applications."""

from __future__ import annotations

import functools
from typing import Any, Callable, Tuple

from enactome.core import TrainState

import jax
import jax.numpy as jnp


def tree_l2_norm(tree: Any) -> jnp.ndarray:
    leaves = [jnp.asarray(leaf) for leaf in jax.tree_util.tree_leaves(tree) if jnp.asarray(leaf).size]
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float32)
    max_abs_values = [
        jnp.max(jnp.abs(jnp.nan_to_num(leaf, nan=0.0, posinf=0.0, neginf=0.0)))
        for leaf in leaves
    ]
    max_abs = functools.reduce(jnp.maximum, max_abs_values)
    scale = jnp.maximum(max_abs, jnp.asarray(1e-30, dtype=jnp.float32))
    sq_sum = sum(
        jnp.sum(jnp.square(jnp.nan_to_num(leaf, nan=0.0, posinf=0.0, neginf=0.0) / scale))
        for leaf in leaves
    )
    return max_abs * jnp.sqrt(sq_sum)


def clip_grads_by_global_norm(
    grads: Any,
    max_norm: float,
) -> Tuple[Any, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    raw_norm = tree_l2_norm(grads)
    if float(max_norm) > 0.0:
        clip_norm = jnp.asarray(float(max_norm), dtype=jnp.float32)
        scale = jnp.minimum(
            jnp.asarray(1.0, dtype=jnp.float32),
            clip_norm / (raw_norm + jnp.asarray(1e-6, dtype=jnp.float32)),
        )
        clipped = jax.tree_util.tree_map(lambda g: g * scale, grads)
        clipped_norm = raw_norm * scale
        return clipped, raw_norm, clipped_norm, scale
    return grads, raw_norm, raw_norm, jnp.asarray(1.0, dtype=jnp.float32)


def apply_sgd_update(params: Any, grads: Any, learning_rate: float) -> Any:
    lr = jnp.asarray(float(learning_rate), dtype=jnp.float32)
    return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)


def make_loss_fn(loss_fn: Callable[..., Tuple[jnp.ndarray, Any]]):
    return jax.jit(loss_fn)


def make_train_step(
    loss_fn: Callable[..., Tuple[jnp.ndarray, Any]],
    *,
    learning_rate: float,
    gradient_clip_norm: float,
):
    @jax.jit
    def train_step(state: TrainState, *args: Any):
        (loss, aux), grads = jax.value_and_grad(lambda params: loss_fn(params, *args), has_aux=True)(state.params)
        grads_for_update, raw_norm, clipped_norm, clip_scale = clip_grads_by_global_norm(grads, gradient_clip_norm)
        new_params = apply_sgd_update(state.params, grads_for_update, learning_rate)
        new_state = TrainState(params=new_params, step=state.step + jnp.asarray(1, dtype=state.step.dtype))
        return new_state, (loss, aux, raw_norm, clipped_norm, clip_scale), grads_for_update

    return train_step

