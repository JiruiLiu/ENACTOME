"""Train a 2,052-neuron GLIF3 tracking controller from random weights."""
from pathlib import Path
import json
import numpy as np
import jax
import jax.numpy as jnp
import optax
from .controller import sequence
from .memory import physical_memory,project_features
from .decoder import track
from .experiment import protocol
from .preprocessing import fit_preprocessing
from .seed_specs import parse_seed_spec


def prepare_inputs(features,output):
    """Fit training-set sensory transforms and apply physical memory cells."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    settings=protocol();splits=settings['splits']
    v=fit_preprocessing(features,parse_seed_spec(splits['train']),output,
                        components=settings['controller']['components'])
    np.savez_compressed(output/'preprocessing.npz',**v)
    project=jax.jit(lambda x:project_features(x,v))
    memory=jax.jit(lambda x:physical_memory(x,jnp.asarray(v['memory_mean']),jnp.asarray(v['memory_scale'])))
    for split in ['train','validation','test']:
        seeds=parse_seed_spec(splits[split]);values=[];positions=[]
        for seed in seeds:
            with np.load(Path(features)/f'trajectory_{seed}.npz') as data:
                x,spikes=memory(project(jnp.asarray(data['features'][None])))
                if float(spikes):raise RuntimeError('Memory neurons must remain subthreshold.')
                values.append(np.asarray(x[0]));positions.append(data['positions'])
        positions=np.array(positions,np.float32);velocity=np.diff(positions,axis=1,prepend=positions[:,:1])
        targets=np.concatenate([(positions-np.array([59.5,119.5],np.float32))/119.5,velocity/5.],axis=-1)
        np.save(output/f'{split}_inputs.npy',np.array(values));np.save(output/f'{split}_targets.npy',targets)
        np.save(output/f'{split}_positions.npy',positions);np.save(output/f'{split}_seeds.npy',seeds)


def fit(data,output,*,steps=None,batch_size=None,seed=None):
    """Optimize position and auxiliary velocity predictions through GLIF3 dynamics."""
    data=Path(data);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    settings=protocol()['controller']
    steps=settings['training_steps'] if steps is None else steps
    batch_size=settings['batch_size'] if batch_size is None else batch_size
    seed=settings['seed'] if seed is None else seed
    for name,value,minimum in [('steps',steps,1),('batch_size',batch_size,1),('seed',seed,0)]:
        if type(value) is not int or value<minimum:raise ValueError(f'{name} must be an integer >= {minimum}.')
    width=settings['hidden_populations'];copies=settings['neurons_per_population']
    input_width=settings['components']*(1+len(settings['memory_taus_ms']))
    window=settings['window_decisions']
    rng=np.random.default_rng(seed)
    params=dict(encoder=rng.normal(0,1/np.sqrt(input_width),(input_width,width)).astype(np.float32),
        encoder_bias=np.full(width,1.5,np.float32),recurrent=rng.normal(0,.01,(width,width)).astype(np.float32),
        direct=rng.normal(0,.01,(width,4)).astype(np.float32),bias=np.zeros(4,np.float32))
    params=jax.tree.map(jnp.asarray,params);ema=params
    x=jnp.asarray(np.load(data/'train_inputs.npy'));y=jnp.asarray(np.load(data/'train_targets.npy'))
    validation=jnp.asarray(np.load(data/'validation_inputs.npy'));truth=np.load(data/'validation_positions.npy')
    if x.ndim!=3 or x.shape[-1]!=input_width or y.shape!=(*x.shape[:2],4) or x.shape[1]<window:
        raise ValueError('Training inputs and targets must match the configured components and window length.')
    if validation.ndim!=3 or validation.shape[-1]!=input_width or truth.shape!=(*validation.shape[:2],2):
        raise ValueError('Validation inputs and positions must match the configured components.')
    if len(x)<batch_size:raise ValueError('Training set is smaller than batch_size.')
    schedule=optax.cosine_decay_schedule(settings['learning_rate'],steps,alpha=.02)
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(schedule,weight_decay=.001));opt_state=optimizer.init(params)
    @jax.jit
    def update(p,state,ema,ids,start):
        xx=x[ids];yy=y[ids]
        warm=jax.tree.map(jax.lax.stop_gradient,sequence(p,xx,copies=copies,warmup_steps=start))
        inputs=jax.lax.dynamic_slice(xx,(0,start,0),(batch_size,window,input_width))
        target=jax.lax.dynamic_slice(yy,(0,start,0),(batch_size,window,4))
        def loss(p):
            values,*_=sequence(p,inputs,copies=copies,initial_state=warm,rematerialize=True)
            return jnp.mean((values[...,:2]-target[...,:2])**2)+settings['velocity_loss_weight']*jnp.mean((values[...,2:]-target[...,2:])**2)
        value,grad=jax.value_and_grad(loss)(p);updates,state=optimizer.update(grad,state,p);p=optax.apply_updates(p,updates)
        return p,state,jax.tree.map(lambda e,v:.99*e+.01*v,ema,p),value,optax.global_norm(grad)
    infer=jax.jit(lambda p:sequence(p,validation,copies=copies)[0]);history=[];best=float('inf')
    for step in range(1,steps+1):
        ids=jnp.asarray(rng.choice(len(x),batch_size,replace=False));start=jnp.asarray(rng.choice(np.arange(0,x.shape[1]-window+1,window)))
        params,opt_state,ema,loss,norm=update(params,opt_state,ema,ids,start)
        if not np.isfinite(float(loss)) or not np.isfinite(float(norm)):raise RuntimeError('Nonfinite training loss or gradient.')
        if step==1 or step%100==0 or step==steps:
            row=dict(step=step,loss=float(loss),gradient_norm=float(norm))
            for name,p in [('weights',params),('averaged_weights',ema)]:
                estimates=np.asarray(infer(p));metrics,_=track(estimates[...,:2]*119.5+np.array([59.5,119.5],np.float32),truth)
                row[name]=metrics['mean_error_px']
                if row[name]<best:
                    best=row[name]
                    with np.load(data/'preprocessing.npz') as z:preprocessing=dict(z)
                    np.savez_compressed(output/'model.npz',**preprocessing,**{'model_'+k:np.asarray(v) for k,v in p.items()})
                    (output/'selection.json').write_text(json.dumps(dict(step=step,weights=name,validation_error_px=best),indent=2))
            history.append(row);(output/'training.json').write_text(json.dumps(history,indent=2));print(row,flush=True)
    return history
