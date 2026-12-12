"""GLIF memory populations for four sensory timescales."""

import numpy as np
import jax,jax.numpy as jnp
from .glif_motor import GlifMotorConfig,initial_glif_motor_state,glif_motor_step

def physical_memory(inputs,mean,scale,initial_state=None,return_final_state=False):
    """Generate prior-boundary memory inputs with actual one-ms GLIF cells."""
    from .glif_motor import initialize_glif_motor
    components=inputs.shape[-1];neurons=components*4
    config=GlifMotorConfig(population_count=neurons,neurons_per_action=1,substeps_per_control=50,recurrent_enabled=False,logit_gain=1.,membrane_logit_gain=0.)
    params=initialize_glif_motor(components,config,seed=733)
    taus=np.repeat([20.,60.,180.,540.],components);fraction=(np.exp(-1/taus)-.9)/.099
    params=params._replace(input_weights=jnp.asarray(np.tile(np.eye(components,dtype=np.float32),(1,4))*.1),recurrent_weights=jnp.zeros((neurons,neurons)),bias_current=jnp.zeros(neurons),membrane_decay_logits=jnp.asarray(np.log(fraction/(1-fraction)).astype(np.float32)),threshold_raw=jnp.full((neurons,),np.log(np.expm1(19.5))),asc_amplitudes=jnp.zeros((2,neurons)))
    def step(state,current):
        result=jnp.concatenate([current,state.membrane/.1],axis=-1)
        spikes,state,_=glif_motor_step(params,state,current,config)
        return state,(result,jnp.sum(spikes))
    final,(result,spikes)=jax.lax.scan(step,initial_glif_motor_state(config,inputs.shape[0]) if initial_state is None else initial_state,jnp.swapaxes(inputs,0,1))
    outputs=((jnp.swapaxes(result,0,1)-mean)/scale,jnp.sum(spikes))
    return (outputs,final) if return_final_state else outputs


def project_features(features, transform):
    """Standardize V1 features and project them onto the sensory components."""
    return ((jnp.clip((features-transform['base_mean'])/transform['base_scale'],-5,5)
             -transform['pca_mean']) @ jnp.asarray(transform['pca_rotation'].T))/transform['pca_scale']
