"""GPU evaluation with float32 products and a float64 synaptic accumulator."""
from contextlib import contextmanager
import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import enactome.dynamics as dynamics


def apply(event_batch, event_row, event_value, indptr, cols, data, shape, *, max_events, edge_block_size):
    out = jnp.zeros(tuple(shape), dtype=jnp.float64)
    call = pl.pallas_call(
        functools.partial(dynamics._event_csr_kernel, max_events=max_events, edge_block_size=edge_block_size),
        out_shape=jax.ShapeDtypeStruct(out.shape, out.dtype), grid=(max_events,),
        input_output_aliases={6: 0}, compiler_params=dynamics._triton_compiler_params(num_warps=4),
        interpret=False, name='float64_synaptic_sum')
    return call(event_batch, event_row, event_value, indptr, cols, data, out).astype(data.dtype)


@contextmanager
def evaluation_accumulator():
    """Trace evaluation with stable sums and retain float32 training dynamics."""
    jax.config.update('jax_enable_x64', True)
    original = dynamics._apply_event_csr
    jax.clear_caches()
    dynamics._apply_event_csr = apply
    try:
        yield
    finally:
        dynamics._apply_event_csr = original
        jax.clear_caches()
