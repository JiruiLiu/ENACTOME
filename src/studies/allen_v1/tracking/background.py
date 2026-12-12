"""Parallel CSR edge tiles for shared Allen background inputs."""
def install(network):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import enactome.dynamics as d
    pl, gpu = d.pl, d.plgpu
    n = int(network.constants.num_neurons)
    base = int(network.constants.recurrent_max_delay)*n
    rows = [base+(delay-1)*int(network.spec.num_virtual_sources)+int(col)
            for delay in range(1,int(network.constants.virtual_max_delay)+1)
            for col in network.bundle.background_virtual_col_indices]
    ptr = np.asarray(network.spec.csr_indptr)
    block = 128
    starts, ends, slots = [], [], []
    for slot,row in enumerate(rows):
        for start in range(int(ptr[row]),int(ptr[row+1]),block):
            starts.append(start);ends.append(int(ptr[row+1]));slots.append(slot)
    if not rows: return dict(background_rows=[],tiles=0,tile_edges=block)
    original = d._event_csr_kernel
    def apply(event_batch,event_row,event_value,indptr,cols,data,shape,*,max_events,edge_block_size):
        # Background events are shared by the targets of each virtual source.
        masks = jnp.stack([(event_row==row)&(event_batch==0) for row in rows])
        bg_values = jnp.sum(jnp.where(masks,event_value[None,:],0.),axis=1)
        clean_rows = jnp.where(jnp.any(masks,axis=0),-1,event_row)
        starts_arr=jnp.asarray(starts,jnp.int32);ends_arr=jnp.asarray(ends,jnp.int32);slots_arr=jnp.asarray(slots,jnp.int32)
        def kernel(b,r,v,p,c,w,bgv,ts,te,ti,_out,y):
            pid=pl.program_id(0)
            def ordinary():
                original(b,r,v,p,c,w,_out,y,max_events=max_events,edge_block_size=edge_block_size)
            def background():
                tile=pid-max_events
                start=d._pallas_load(ts,tile);end=d._pallas_load(te,tile);slot=d._pallas_load(ti,tile)
                value=d._pallas_load(bgv,slot)
                edge=start+jnp.arange(block);valid=(edge<end)&(value!=0.)
                target=d._pallas_load(c,edge,mask=valid,other=0)
                weight=d._pallas_load(w,edge,mask=valid,other=0.)
                gpu.atomic_add(y,(0,target),value*weight,mask=valid)
            jax.lax.cond(pid<max_events,ordinary,background)
        call=pl.pallas_call(kernel,out_shape=jax.ShapeDtypeStruct(tuple(shape),data.dtype),grid=(max_events+len(starts),),input_output_aliases={10:0},compiler_params=d._triton_compiler_params(num_warps=4),interpret=False,name='background_tiled')
        return call(event_batch,clean_rows,event_value,indptr,cols,data,bg_values,starts_arr,ends_arr,slots_arr,jnp.zeros(tuple(shape),data.dtype))
    d._apply_event_csr = apply
    return dict(background_rows=rows,tiles=len(starts),tile_edges=block)
