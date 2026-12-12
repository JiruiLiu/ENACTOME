"""Threshold events with a surrogate derivative for GLIF3 training."""
import jax
import jax.numpy as jnp
from .glif_motor import GlifMotorConfig, GlifMotorParams, GlifMotorState, _constrained_dynamics

@jax.custom_vjp
def spike_surrogate(x):
    return (x >= 0).astype(x.dtype)

def spike_fwd(x):
    return (x >= 0).astype(x.dtype), x

def spike_bwd(x, cotangent):
    return (cotangent / jnp.square(1 + 10 * jnp.abs(x)),)

spike_surrogate.defvjp(spike_fwd, spike_bwd)

def glif_motor_step(
    params: GlifMotorParams,
    state: GlifMotorState,
    inputs: jnp.ndarray,
    config: GlifMotorConfig,
) -> tuple[jnp.ndarray, GlifMotorState, jnp.ndarray]:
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
            raise ValueError("input prefix must leave residual features and a bias input")
        base_inputs = jnp.concatenate((inputs[:, :prefix], inputs[:, -1:]), axis=1)
        base_weights = jnp.concatenate(
            (params.input_weights[:prefix], params.input_weights[-1:]),
            axis=0,
        )
        external_current = jnp.einsum("bf,fn->bn", base_inputs, base_weights)
        residual_current = jnp.einsum(
            "bf,fn->bn",
            inputs[:, prefix:-1],
            params.input_weights[prefix:-1],
        )
        external_current = external_current + residual_current
    else:
        external_current = jnp.einsum("bf,fn->bn", inputs, params.input_weights)
    external_current = quantize(external_current + params.bias_current[None, :])
    membrane_decay, threshold, asc_decay = _constrained_dynamics(params, config)

    def substep(carry, _):
        recurrent_current = (
            jnp.einsum(
                "bi,ij->bj",
                carry.spikes,
                params.recurrent_weights,
            )
            if config.recurrent_enabled
            else jnp.zeros_like(external_current)
        )
        adaptation_current = jnp.sum(carry.asc, axis=0)
        total_current = external_current + recurrent_current + adaptation_current
        in_refractory = jax.lax.stop_gradient(carry.refractory_count > 0.0)
        refractory_count = jnp.maximum(carry.refractory_count - 1.0, 0.0)
        membrane_candidate = (
            membrane_decay[None, :] * carry.membrane
            + (1.0 - membrane_decay[None, :]) * total_current
        )
        membrane_candidate = quantize(membrane_candidate)
        membrane_candidate = jnp.where(in_refractory, 0.0, membrane_candidate)
        normalized = (membrane_candidate - threshold[None, :]) / threshold[None, :]
        surrogate = spike_surrogate(normalized)
        hard_spikes = jax.lax.stop_gradient(surrogate)
        spikes = hard_spikes + float(config.surrogate_gradient_scale) * (
            surrogate - hard_spikes
        )
        spikes = spikes * (~in_refractory).astype(jnp.float32)
        membrane = membrane_candidate * (1.0 - spikes)
        asc = asc_decay[:, None, :] * carry.asc
        asc = asc + spikes[None, :, :] * params.asc_amplitudes[:, None, :]
        refractory_count = refractory_count + spikes * (
            float(config.refractory_steps) - refractory_count
        )
        next_state = GlifMotorState(
            membrane=membrane,
            refractory_count=refractory_count,
            asc=asc,
            spikes=spikes,
        )
        return next_state, (spikes, membrane / threshold[None, :])

    final_state, (spike_history, membrane_history) = jax.lax.scan(
        substep,
        state,
        xs=None,
        length=int(config.substeps_per_control),
    )
    spike_counts = jnp.sum(spike_history, axis=0)
    population_counts = spike_counts.reshape(
        inputs.shape[0],
        config.num_actions,
        config.neurons_per_action,
    )
    population_membrane = jnp.mean(membrane_history, axis=0).reshape(
        inputs.shape[0],
        config.num_actions,
        config.neurons_per_action,
    )
    logits = (
        float(config.logit_gain) * jnp.mean(population_counts, axis=-1)
        + float(config.membrane_logit_gain) * jnp.mean(population_membrane, axis=-1)
    )
    mean_rate_hz = 1000.0 * jnp.mean(spike_counts) / float(config.substeps_per_control)
    return logits, final_state, mean_rate_hz

