"""GPU evaluation of frame-sampled Allen LGN filters for grating studies."""
from typing import Sequence,Tuple,Dict
import time
import numpy as np
from ..lgn import _UnitSpec,_CellSpec,_MovieSpec
_JAX_EVAL_BATCH=None

def _heaviside_shift(x: np.ndarray, shift: float) -> np.ndarray:
    y = x + float(shift)
    return np.heaviside(y, 0.5) * y

def _get_jax_eval_batch():
    global _JAX_EVAL_BATCH
    if _JAX_EVAL_BATCH is not None:
        return _JAX_EVAL_BATCH
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from jax import lax

    @jax.jit
    def eval_batch(movie_flat, spatial_kernels, temporal_kernels, frame_rate):
        spatial_response = movie_flat @ spatial_kernels
        k_len = temporal_kernels.shape[0]
        n_units = temporal_kernels.shape[1]
        n_steps = spatial_response.shape[0]
        padded = jnp.pad(spatial_response, ((k_len - 1, 0), (0, 0)))

        def add_lag(acc, lag):
            window = lax.dynamic_slice(padded, (lag, 0), (n_steps, n_units))
            return (acc + window * temporal_kernels[lag, :], None)
        out, _ = lax.scan(add_lag, jnp.zeros_like(spatial_response), jnp.arange(k_len))
        return out * (1000.0 / frame_rate)
    _JAX_EVAL_BATCH = eval_batch
    return _JAX_EVAL_BATCH

def evaluate_frame_rates(unit_specs: Sequence[_UnitSpec], cell_specs: Sequence[_CellSpec], movie: _MovieSpec, batch_size: int=512) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    if batch_size <= 0:
        raise ValueError('batch_size must be positive.')
    import jax
    jax.config.update('jax_enable_x64',True)
    if jax.default_backend()!='gpu':raise RuntimeError('Grating evaluation requires a GPU.')
    import jax.numpy as jnp
    n_units = len(unit_specs)
    n_cells = len(cell_specs)
    n_steps = int(movie.data.shape[0])
    linear = np.empty((n_units, n_steps), dtype=np.float64)
    movie_flat = np.asarray(movie.data.reshape(movie.data.shape[0], -1), dtype=np.float64)
    movie_flat_jax = jnp.asarray(movie_flat)
    eval_batch = _get_jax_eval_batch()
    frame_rate = jnp.asarray(float(movie.frame_rate), dtype=jnp.float64)
    t0 = time.perf_counter()
    for start in range(0, n_units, int(batch_size)):
        end = min(n_units, start + int(batch_size))
        chunk = unit_specs[start:end]
        k_max = max((len(spec.temporal) for spec in chunk))
        spatial = np.stack([spec.spatial for spec in chunk], axis=1)
        temporal = np.zeros((k_max, len(chunk)), dtype=np.float64)
        for i, spec in enumerate(chunk):
            k = len(spec.temporal)
            temporal[k_max - k:, i] = spec.temporal
        linear_chunk = eval_batch(movie_flat_jax, jnp.asarray(spatial, dtype=jnp.float64), jnp.asarray(temporal, dtype=jnp.float64), frame_rate)
        linear_chunk.block_until_ready()
        linear_chunk = np.asarray(linear_chunk, dtype=np.float64)
        linear[start:end, :] = linear_chunk.T
    rate_eval_sec = time.perf_counter() - t0
    rates = np.empty((n_cells, n_steps), dtype=np.float64)
    for cell_index, spec in enumerate(cell_specs):
        if spec.transfer == 'identity':
            rates[cell_index] = linear[spec.unit_indices[0]]
        elif spec.transfer == 'shifted_relu':
            rates[cell_index] = _heaviside_shift(linear[spec.unit_indices[0]], spec.shifts[0])
        elif spec.transfer == 'sum_shifted_relu':
            rates[cell_index] = _heaviside_shift(linear[spec.unit_indices[0]], spec.shifts[0]) + _heaviside_shift(linear[spec.unit_indices[1]], spec.shifts[1])
        else:
            raise NotImplementedError(f'Unsupported transfer kind: {spec.transfer}')
    node_ids = np.asarray([spec.node_id for spec in cell_specs], dtype=np.int64)
    return (node_ids, rates, {'rate_eval_sec': float(rate_eval_sec), 'n_units': float(n_units)})
