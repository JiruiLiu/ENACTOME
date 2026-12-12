"""Compact LGN spike events on-device before host dictionary/file export."""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np

@partial(jax.jit,static_argnames=['capacity'])
def _event_indices(matrix,*,capacity):
    return jnp.nonzero(matrix.reshape(-1),size=capacity,fill_value=-1)[0]

def spike_matrix_to_dict_device(matrix,node_ids,*,dt_ms=1.):
    matrix=jnp.asarray(matrix,jnp.bool_);node_ids=np.asarray(node_ids)
    if matrix.ndim!=2 or matrix.shape[0]!=len(node_ids) or matrix.shape[1]<1:raise ValueError('spike matrix must have one nonempty time row per LGN cell')
    if not np.isfinite(dt_ms) or dt_ms<=0:raise ValueError('dt_ms must be positive')
    count=int(jnp.count_nonzero(matrix))
    if count==0:return {}
    # A power-of-two buffer reuses compilations across nearby spike counts.
    # Its size is selected from the exact device count, so no events are lost.
    capacity=1<<(count-1).bit_length()
    indices=np.asarray(_event_indices(matrix,capacity=capacity))[:count]
    cells=indices//matrix.shape[1];times=(indices%matrix.shape[1]+1).astype(np.float64)*dt_ms
    counts=np.bincount(cells,minlength=len(node_ids));offsets=np.concatenate([[0],np.cumsum(counts)])
    return {int(node_ids[cell]):times[offsets[cell]:offsets[cell+1]] for cell in np.flatnonzero(counts)}
