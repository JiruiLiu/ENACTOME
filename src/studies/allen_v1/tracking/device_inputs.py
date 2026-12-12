"""Seeded background events and GPU input-table generation."""
import numpy as np

def background_times(seed, duration_ms=10000):
    rng=np.random.default_rng(np.random.SeedSequence([611041,int(seed)]))
    times=np.cumsum(rng.exponential(1.,max(24000,int(duration_ms*2.4))))
    if times[-1]<=duration_ms:raise RuntimeError('Background event buffer exhausted.')
    return times[times<duration_ms]

def prepare(network,bank,node_lookup,seed,control_steps=200):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from enactome.core import WindowBatch
    from enactome.inputs import load_events,event_rows
    columns=np.asarray(node_lookup)[np.asarray(bank.node_ids,dtype=np.intp)]
    if np.any(columns<0) or len(np.unique(columns))!=len(columns):raise ValueError('Tracking requires unique connected LGN columns')
    bg=np.asarray(network.bundle.background_virtual_col_indices)
    if len(bg)!=1 or bg[0] in columns:raise ValueError('Tracking requires one separate background source')
    if network.spec.total_steps!=50:raise ValueError('Tracking requires a 50 ms control window')
    counts=[]
    cache={int(network.bundle.background_virtual_ids[0]):background_times(seed,control_steps*50)}
    for step in range(control_steps):
        _,times,_=load_events(cache,network.bundle.background_virtual_ids,start_sec=step*.05,duration_sec=.05,column_lookup=network.bundle.all_virtual_id_to_col)
        rows,_=event_rows(times,dt_ms=1.,total_steps=50)
        counts.append(np.bincount(rows,minlength=51).astype(np.float32))
    counts=np.asarray(counts)
    if not np.all(counts.sum(axis=1)>0):raise ValueError('Native background must be present in every window')
    counts=jax.device_put(counts);cols=jnp.asarray(columns,jnp.int32)
    @jax.jit
    def pack(spikes,background_series,step):
        background=background_series[step]
        # Event rows use the preceding integration bin and exclude local t=0.
        dense=jnp.zeros((51,int(network.spec.num_virtual_sources)),jnp.float32)
        dense=dense.at[:49,cols].set(spikes[:,1:].T.astype(jnp.float32))
        dense=dense.at[:,int(bg[0])].set(background)
        def row(values):
            indices=jnp.nonzero(values>0,size=256,fill_value=-1)[0].astype(jnp.int32)
            weights=jnp.where(indices>=0,values[jnp.maximum(indices,0)],0.).astype(jnp.float32)
            return indices,weights,jnp.sum(values>0,dtype=jnp.int32)
        indices,weights,n=jax.vmap(row)(dense)
        return WindowBatch(indices[None],weights[None],n[None])
    return pack,counts
