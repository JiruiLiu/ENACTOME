"""Hard GLIF dynamics for training randomly initialized recurrent controllers."""

import numpy as np
import jax,jax.numpy as jnp
from .glif_motor import GlifMotorConfig,GlifMotorParams,initial_glif_motor_state

def sequence(parameters,inputs,*,copies=4,initial_state=None,return_final_state=False,surrogate_scale=0.3,rematerialize=False,warmup_steps=None):
    from .surrogate import glif_motor_step as motor_step
    width=parameters['encoder'].shape[1]
    config=GlifMotorConfig(population_count=width,neurons_per_action=copies,substeps_per_control=50,surrogate_gradient_scale=surrogate_scale,recurrent_enabled=False,logit_gain=.2,membrane_logit_gain=0.)
    fraction=(np.exp(-.1)-.9)/.099
    # External projection is factored to avoid repeating the feature multiply
    # for every cell in the same population. Its identity weights only copy I.
    hidden=GlifMotorParams(jnp.repeat(jnp.eye(width),copies,1),jnp.zeros((1,1)),jnp.tile(jnp.linspace(-.05,.05,copies),width),jnp.full((width*copies,),np.log(fraction/(1-fraction))),jnp.full((width*copies,),np.log(np.expm1(.5))),jnp.zeros((2,width*copies)),jnp.zeros((2,width*copies)))
    head_config=GlifMotorConfig(population_count=4,neurons_per_action=1,substeps_per_control=50,surrogate_gradient_scale=surrogate_scale,recurrent_enabled=False,logit_gain=1.,membrane_logit_gain=1.)
    hfrac=(.91-.9)/.099
    head=GlifMotorParams(parameters['direct'],jnp.zeros((1,1)),parameters['bias'],jnp.full((4,),np.log(hfrac/(1-hfrac))),jnp.full((4,),np.log(np.expm1(19.5))),jnp.zeros((2,4)),jnp.zeros((2,4)))
    hidden_state=initial_glif_motor_state(config,inputs.shape[0])

    initial=(hidden_state,initial_glif_motor_state(head_config,inputs.shape[0]),jnp.zeros((inputs.shape[0],width))) if initial_state is None else initial_state
    def step(state,current):
        hidden_state,head_state,previous_counts=state
        synaptic_current=current@parameters['encoder']+previous_counts@parameters['recurrent']+parameters['encoder_bias']
        counts,hidden_state,rate=motor_step(hidden,hidden_state,synaptic_current,config)
        _,head_state,head_rate=motor_step(head,head_state,counts,head_config)
        return (hidden_state,head_state,counts),(head_state.membrane,rate,head_rate,counts)
    if warmup_steps is not None:
        return jax.lax.fori_loop(0,warmup_steps,lambda t,state:step(state,inputs[:,t])[0],initial)
    final,(estimates,rates,head_rates,counts)=jax.lax.scan(jax.checkpoint(step) if rematerialize else step,initial,jnp.swapaxes(inputs,0,1))
    outputs=(jnp.swapaxes(estimates,0,1),jnp.mean(rates),jnp.max(head_rates),jnp.swapaxes(counts,0,1))
    return (outputs,final) if return_final_state else outputs
