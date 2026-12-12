from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from enactome.core import spike_surrogate
from .environment import ACTION_NAMES

class GlifMotorParams(NamedTuple):
    input_weights: jnp.ndarray
    recurrent_weights: jnp.ndarray
    bias_current: jnp.ndarray
    membrane_decay_logits: jnp.ndarray
    threshold_raw: jnp.ndarray
    asc_decay_logits: jnp.ndarray
    asc_amplitudes: jnp.ndarray

class GlifMotorState(NamedTuple):
    membrane: jnp.ndarray
    refractory_count: jnp.ndarray
    asc: jnp.ndarray
    spikes: jnp.ndarray

@dataclass(frozen=True)
class GlifMotorConfig:
    population_count: int = len(ACTION_NAMES)
    neurons_per_action: int = 32
    substeps_per_control: int = 50
    refractory_steps: int = 2
    surrogate_gradient_scale: float = 0.3
    logit_gain: float = 20.0
    membrane_logit_gain: float = 1.0
    numerical_quantum: float = 0.0
    input_prefix_features: int = 0
    recurrent_enabled: bool = True
    membrane_decay_min: float = 0.9
    membrane_decay_max: float = 0.999

    def __post_init__(self) -> None:
        if self.population_count <= 0:
            raise ValueError('population_count must be positive')
        if self.neurons_per_action <= 0:
            raise ValueError('neurons_per_action must be positive')
        if self.substeps_per_control <= 0:
            raise ValueError('substeps_per_control must be positive')
        if self.refractory_steps <= 0:
            raise ValueError('refractory_steps must be positive')
        if self.surrogate_gradient_scale <= 0.0:
            raise ValueError('surrogate_gradient_scale must be positive')
        if self.logit_gain <= 0.0:
            raise ValueError('logit_gain must be positive')
        if self.membrane_logit_gain < 0.0:
            raise ValueError('membrane_logit_gain must be non-negative')
        if self.numerical_quantum < 0.0:
            raise ValueError('numerical_quantum must be non-negative')
        if self.input_prefix_features < 0:
            raise ValueError('input_prefix_features must be non-negative')
        if not 0.0 <= self.membrane_decay_min < self.membrane_decay_max < 1.0:
            raise ValueError('membrane decay bounds must satisfy 0 <= min < max < 1')

    @property
    def num_actions(self) -> int:
        return self.population_count

    @property
    def num_neurons(self) -> int:
        return self.num_actions * self.neurons_per_action

def initialize_glif_motor(input_dim: int, config: GlifMotorConfig, *, seed: int=0) -> GlifMotorParams:
    """Initialize a recurrent GLIF3 population with one group per action."""
    if int(input_dim) <= 0:
        raise ValueError('input_dim must be positive')
    rng = np.random.default_rng(int(seed))
    num_neurons = int(config.num_neurons)
    input_weights = rng.normal(0.0, 0.35 / np.sqrt(float(input_dim)), size=(int(input_dim), num_neurons)).astype(np.float32)
    recurrent_weights = rng.normal(0.0, 0.08 / np.sqrt(float(num_neurons)), size=(num_neurons, num_neurons)).astype(np.float32)
    np.fill_diagonal(recurrent_weights, 0.0)
    threshold_raw = np.full((num_neurons,), np.log(np.expm1(0.5)), dtype=np.float32)
    return GlifMotorParams(input_weights=jnp.asarray(input_weights), recurrent_weights=jnp.asarray(recurrent_weights), bias_current=jnp.full((num_neurons,), 1.05, dtype=jnp.float32), membrane_decay_logits=jnp.zeros((num_neurons,), dtype=jnp.float32), threshold_raw=jnp.asarray(threshold_raw), asc_decay_logits=jnp.full((2, num_neurons), 2.0, dtype=jnp.float32), asc_amplitudes=jnp.asarray(np.broadcast_to(np.asarray((-0.18, -0.04), dtype=np.float32)[:, None], (2, num_neurons)).copy()))

def initial_glif_motor_state(config: GlifMotorConfig, batch_size: int) -> GlifMotorState:
    if int(batch_size) <= 0:
        raise ValueError('batch_size must be positive')
    shape = (int(batch_size), int(config.num_neurons))
    return GlifMotorState(membrane=jnp.zeros(shape, dtype=jnp.float32), refractory_count=jnp.zeros(shape, dtype=jnp.float32), asc=jnp.zeros((2, *shape), dtype=jnp.float32), spikes=jnp.zeros(shape, dtype=jnp.float32))

def _constrained_dynamics(params: GlifMotorParams, config: GlifMotorConfig):
    if float(config.membrane_decay_min) == 0.9 and float(config.membrane_decay_max) == 0.999:
        membrane_decay = 0.9 + 0.099 * jax.nn.sigmoid(params.membrane_decay_logits)
    else:
        membrane_decay = float(config.membrane_decay_min) + (float(config.membrane_decay_max) - float(config.membrane_decay_min)) * jax.nn.sigmoid(params.membrane_decay_logits)
    threshold = 0.5 + jax.nn.softplus(params.threshold_raw)
    asc_decay = 0.9 + 0.099 * jax.nn.sigmoid(params.asc_decay_logits)
    return (membrane_decay, threshold, asc_decay)

def glif_motor_step(params: GlifMotorParams, state: GlifMotorState, inputs: jnp.ndarray, config: GlifMotorConfig) -> tuple[jnp.ndarray, GlifMotorState, jnp.ndarray]:
    """Advance all motor GLIF3 neurons for one control interval."""
    inputs = jnp.asarray(inputs, dtype=jnp.float32)

    def quantize(values: jnp.ndarray) -> jnp.ndarray:
        if float(config.numerical_quantum) == 0.0:
            return values
        quantum = jnp.asarray(float(config.numerical_quantum), dtype=values.dtype)
        rounded = jnp.round(values / quantum) * quantum
        return values + jax.lax.stop_gradient(rounded - values)
    prefix = int(config.input_prefix_features)
    if prefix:
        if prefix >= int(inputs.shape[-1]) - 1:
            raise ValueError('input prefix must leave residual features and a bias input')
        base_inputs = jnp.concatenate((inputs[:, :prefix], inputs[:, -1:]), axis=1)
        base_weights = jnp.concatenate((params.input_weights[:prefix], params.input_weights[-1:]), axis=0)
        external_current = jnp.einsum('bf,fn->bn', base_inputs, base_weights)
        residual_current = jnp.einsum('bf,fn->bn', inputs[:, prefix:-1], params.input_weights[prefix:-1])
        external_current = external_current + residual_current
    else:
        external_current = jnp.einsum('bf,fn->bn', inputs, params.input_weights)
    external_current = quantize(external_current + params.bias_current[None, :])
    membrane_decay, threshold, asc_decay = _constrained_dynamics(params, config)

    def substep(carry, _):
        recurrent_current = jnp.einsum('bi,ij->bj', carry.spikes, params.recurrent_weights) if config.recurrent_enabled else jnp.zeros_like(external_current)
        adaptation_current = jnp.sum(carry.asc, axis=0)
        total_current = external_current + recurrent_current + adaptation_current
        in_refractory = jax.lax.stop_gradient(carry.refractory_count > 0.0)
        refractory_count = jnp.maximum(carry.refractory_count - 1.0, 0.0)
        membrane_candidate = membrane_decay[None, :] * carry.membrane + (1.0 - membrane_decay[None, :]) * total_current
        membrane_candidate = quantize(membrane_candidate)
        membrane_candidate = jnp.where(in_refractory, 0.0, membrane_candidate)
        normalized = (membrane_candidate - threshold[None, :]) / threshold[None, :]
        surrogate = spike_surrogate(normalized)
        hard_spikes = jax.lax.stop_gradient(surrogate)
        spikes = hard_spikes + float(config.surrogate_gradient_scale) * (surrogate - hard_spikes)
        spikes = spikes * (~in_refractory).astype(jnp.float32)
        membrane = membrane_candidate * (1.0 - spikes)
        asc = asc_decay[:, None, :] * carry.asc
        asc = asc + spikes[None, :, :] * params.asc_amplitudes[:, None, :]
        refractory_count = refractory_count + spikes * (float(config.refractory_steps) - refractory_count)
        next_state = GlifMotorState(membrane=membrane, refractory_count=refractory_count, asc=asc, spikes=spikes)
        return (next_state, (spikes, membrane / threshold[None, :]))
    final_state, (spike_history, membrane_history) = jax.lax.scan(substep, state, xs=None, length=int(config.substeps_per_control))
    spike_counts = jnp.sum(spike_history, axis=0)
    population_counts = spike_counts.reshape(inputs.shape[0], config.num_actions, config.neurons_per_action)
    population_membrane = jnp.mean(membrane_history, axis=0).reshape(inputs.shape[0], config.num_actions, config.neurons_per_action)
    logits = float(config.logit_gain) * jnp.mean(population_counts, axis=-1) + float(config.membrane_logit_gain) * jnp.mean(population_membrane, axis=-1)
    mean_rate_hz = 1000.0 * jnp.mean(spike_counts) / float(config.substeps_per_control)
    return (logits, final_state, mean_rate_hz)
