"""Fit sensory normalization and a GPU PCA projection from training activity."""
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np


def fit_preprocessing(features, seeds, output, *, components):
    """Fit the sensory projection and prior-boundary memory normalization."""
    features=Path(features);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if not seeds:raise ValueError('Sensory preprocessing requires training trajectories.')
    count=0;shape=None
    for seed in seeds:
        with np.load(features/f'trajectory_{seed}.npz') as data:
            values=data['features']
        if values.ndim!=2 or not np.isfinite(values).all():
            raise ValueError('Sensory features must be finite time-by-feature arrays.')
        if shape is None:
            shape=values.shape
            summed=np.zeros(shape[-1],np.float64);squared=np.zeros_like(summed)
        if values.shape!=shape:raise ValueError('Training trajectories must have matching feature shapes.')
        summed+=values.sum(0,dtype=np.float64)
        squared+=np.einsum('tf,tf->f',values,values,dtype=np.float64)
        count+=len(values)
    steps,dimension=shape
    if not 0<components<=min(count,dimension):
        raise ValueError('PCA components must not exceed the number of training observations or features.')
    mean=(summed/count).astype(np.float32)
    scale=np.maximum(np.sqrt(np.maximum(squared/count-(summed/count)**2,0)).astype(np.float32),1e-6)
    transform={'base_mean':mean,'base_scale':scale}
    # Stage normalized activity on disk; GPU matrix operations use bounded blocks.
    with TemporaryDirectory(prefix='preprocessing-',dir=output) as temporary:
        values=np.lib.format.open_memmap(Path(temporary)/'normalized.npy',mode='w+',
                                         dtype=np.float32,shape=(count,dimension))
        for index,seed in enumerate(seeds):
            with np.load(features/f'trajectory_{seed}.npz') as data:
                values[index*steps:(index+1)*steps]=np.clip((data['features']-mean)/scale,-5,5)
        values.flush()
        mean=np.zeros(dimension,np.float64)
        for start in range(0,count,4096):mean+=values[start:start+4096].sum(0,dtype=np.float64)
        mean=(mean/count).astype(np.float32);rank=min(components+32,dimension,count)
        projection=jax.random.normal(jax.random.PRNGKey(61105128),(dimension,rank))/np.sqrt(dimension)
        product=jax.jit(lambda a,b:a@b)
        scores=[]
        for start in range(0,count,4096):
            scores.append(np.asarray(product(jax.device_put(values[start:start+4096]-mean),projection)))
        q,_=jnp.linalg.qr(jax.device_put(np.concatenate(scores)),mode='reduced');del scores
        z=jnp.zeros((dimension,rank),jnp.float32)
        for start in range(0,count,4096):
            block=jax.device_put(values[start:start+4096]-mean);z=z+block.T@q[start:start+len(block)]
        scores=[]
        for start in range(0,count,4096):
            scores.append(np.asarray(product(jax.device_put(values[start:start+4096]-mean),z)))
        q,_=jnp.linalg.qr(jax.device_put(np.concatenate(scores)),mode='reduced');del scores
        b=jnp.zeros((rank,dimension),jnp.float32)
        for start in range(0,count,4096):
            block=jax.device_put(values[start:start+4096]-mean);b=b+q[start:start+len(block)].T@block
        eigenvalues,eigenvectors=jnp.linalg.eigh(b@b.T);order=np.arange(rank-1,rank-components-1,-1)
        singular=jnp.sqrt(jnp.maximum(eigenvalues[order],1e-12))
        rotation=np.asarray((eigenvectors[:,order].T@b)/singular[:,None])
        pca_scale=np.maximum(np.asarray(singular)/np.sqrt(count),1e-6).astype(np.float32)
        transform.update(pca_mean=mean,pca_rotation=rotation,pca_scale=pca_scale)
        # Passive GLIF membrane states at decision boundaries provide four memories.
        taus=np.array([20.,60.,180.,540.]);decay=jnp.asarray(np.exp(-50/taus).astype(np.float32))
        @jax.jit
        def memories(current):
            def step(state,value):
                result=jnp.concatenate([value,state.reshape(-1)])
                return decay[:,None]*state+(1-decay[:,None])*value[None,:],result
            return jax.lax.scan(step,jnp.zeros((4,components),jnp.float32),current)[1]
        summed=np.zeros(components*5,np.float64);squared=np.zeros_like(summed)
        projection=jax.device_put(rotation.T)
        for index in range(len(seeds)):
            current=product(jax.device_put(values[index*steps:(index+1)*steps]-mean),projection)/pca_scale
            raw=np.asarray(memories(current))
            summed+=raw.sum(0,dtype=np.float64)
            squared+=np.einsum('tf,tf->f',raw,raw,dtype=np.float64)
        transform.update(memory_mean=(summed/count).astype(np.float32),
            memory_scale=np.maximum(np.sqrt(np.maximum(squared/count-(summed/count)**2,0)).astype(np.float32),1e-6),
            memory_taus_ms=taus)
        del values
    return transform
