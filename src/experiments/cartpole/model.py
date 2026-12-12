"""Differentiable disturbed CartPole with eight GLIF3 neurons and the shared spike
surrogate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import sys
from typing import Any, NamedTuple


def _configure_runtime_before_jax() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", type=str, default=None)
    args, _ = parser.parse_known_args(sys.argv[1:])
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


_configure_runtime_before_jax()

ROOT = Path(__file__).resolve().parent

import jax
import jax.numpy as jnp
import numpy as np

from enactome.core import spike_surrogate


CONDITIONS = ("frozen", "readout", "stop_gradient", "no_recurrence", "full")


@dataclass(frozen=True)
class ExperimentConfig:
    physics_integrator: str = "explicit_euler"
    readout_uses_current_control_bin: bool = True
    # Episode and optimizer settings.
    episode_steps: int = 128
    control_dt_s: float = 0.020
    neural_dt_ms: float = 1.0
    neural_steps_per_control: int = 20
    bptt_truncate_steps: int = 16
    actuation_delay_control_steps: int = 1
    train_episodes: int = 64
    validation_episodes: int = 32
    test_episodes: int = 128
    optimization_steps: int = 600
    validation_interval: int = 10
    learning_rate: float = 0.002
    # Condition-specific learning-rate multipliers for surrogate training.
    full_learning_rate_multiplier: float = 15.0
    no_recurrence_learning_rate_multiplier: float = 15.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1.0e-8
    gradient_clip_norm: float = 10.0

    # Controller.
    num_neurons: int = 8
    force_limit_n: float = 10.0
    refractory_steps: int = 2
    # Scale surrogate gradients to stabilize 16-decision BPTT.
    surrogate_gradient_scale: float = 0.03
    membrane_tau_ms: float = 10.0
    asc_tau_fast_ms: float = 10.0
    asc_tau_slow_ms: float = 100.0
    asc_amplitude_fast: float = -0.16
    asc_amplitude_slow: float = -0.025
    bias_current_low: float = 1.00
    bias_current_high: float = 1.13
    input_weight_scale: float = 0.16
    recurrent_weight_scale: float = 0.08
    readout_weight_scale: float = 0.02

    # Standard nonlinear CartPole physical parameters.
    gravity: float = 9.8
    cart_mass_kg: float = 1.0
    pole_mass_kg: float = 0.1
    half_pole_length_m: float = 0.5
    pole_angle_limit_rad: float = math.radians(12.0)
    cart_position_limit_m: float = 2.4

    # Disturbance protocol.
    pulse_duration_steps: int = 4
    nominal_pulse_force_n: float = 3.0
    # Force application distance as a fraction of the pole centre-of-mass lever arm.
    disturbance_lever_fraction: float = 0.0
    disturbance_dynamics_gain: float = 1.0
    # Separate pulses and leave a 40-step recovery interval after each.
    first_pulse_start_min: int = 8
    first_pulse_start_max: int = 12
    second_pulse_start_min: int = 72
    second_pulse_start_max: int = 76

    # State-control training objective. Task cost excludes firing regularizer.
    cart_position_cost: float = 0.01
    cart_velocity_cost: float = 0.01
    # Angle contribution to the state-control objective.
    pole_angle_cost: float = 12.0
    pole_angular_velocity_cost: float = 0.10
    control_cost: float = 1.0e-4
    terminal_cost_multiplier: float = 1.0
    failure_cost_per_step: float = 35.0
    stability_barrier_cost: float = 0.02
    firing_rate_regularizer: float = 0.1
    firing_rate_target_hz: float = 40.0

    # Evaluation definitions.
    recovery_pre_steps: int = 5
    recovery_peak_window_steps: int = 20
    recovery_hold_steps: int = 5
    recovery_fraction_of_peak: float = 0.25
    aligned_horizon_steps: int = 40

    def __post_init__(self) -> None:
        if self.physics_integrator != "explicit_euler":
            raise ValueError("only the Gym-compatible explicit_euler integrator is supported")
        if not self.readout_uses_current_control_bin:
            raise ValueError("Section 3.9 reproduction uses the current 20-ms rate bin")
        if self.num_neurons != 8:
            raise ValueError("Section 3.9 uses exactly eight GLIF3 neurons")
        if self.neural_steps_per_control * self.neural_dt_ms != self.control_dt_s * 1000.0:
            raise ValueError("neural and control time steps must cover the same interval")
        if self.episode_steps % self.bptt_truncate_steps != 0:
            raise ValueError("episode_steps must be divisible by bptt_truncate_steps")
        if self.actuation_delay_control_steps < 1:
            raise ValueError("actuation_delay_control_steps must be positive")

    @property
    def nominal_impulse_ns(self) -> float:
        return (
            self.nominal_pulse_force_n
            * self.pulse_duration_steps
            * self.control_dt_s
        )

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "ExperimentConfig":
        payload = json.loads(path.read_text())
        valid = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in valid})


class ControllerParams(NamedTuple):
    input_weights: jnp.ndarray
    recurrent_weights: jnp.ndarray
    readout_weights: jnp.ndarray
    readout_bias: jnp.ndarray


class ControllerState(NamedTuple):
    membrane: jnp.ndarray
    refractory_count: jnp.ndarray
    asc: jnp.ndarray
    spikes: jnp.ndarray
    external_current_buffer: jnp.ndarray
    rate_trace_hz: jnp.ndarray


class RolloutCarry(NamedTuple):
    physical_state: jnp.ndarray
    controller_state: ControllerState
    alive: jnp.ndarray
    force_buffer: jnp.ndarray


class RolloutOutput(NamedTuple):
    task_cost: jnp.ndarray
    objective: jnp.ndarray
    states: jnp.ndarray
    forces: jnp.ndarray
    mean_rates_hz: jnp.ndarray
    spike_counts: jnp.ndarray


class AdamState(NamedTuple):
    step: jnp.ndarray
    first_moment: ControllerParams
    second_moment: ControllerParams


def initialize_controller(seed: int, config: ExperimentConfig) -> ControllerParams:
    rng = np.random.default_rng(int(seed))
    # Balanced push-pull weights provide a weak initial stabilizing drive.
    push_pull = np.asarray((-1.0, 1.0) * (config.num_neurons // 2), dtype=np.float32)
    weak_feedback = np.asarray((-0.05, -0.08, 0.60, 0.25, 0.0), dtype=np.float32)
    input_weights = (
        config.input_weight_scale
        * 0.22
        * weak_feedback[:, None]
        * push_pull[None, :]
        + rng.normal(0.0, 0.0021, size=(5, config.num_neurons))
    ).astype(np.float32)
    recurrent_weights = rng.normal(
        0.0,
        config.recurrent_weight_scale / math.sqrt(config.num_neurons),
        size=(config.num_neurons, config.num_neurons),
    ).astype(np.float32)
    np.fill_diagonal(recurrent_weights, 0.0)
    readout_weights = (
        0.5 * config.readout_weight_scale * push_pull
        + rng.normal(0.0, 0.001, size=(config.num_neurons,))
    ).astype(np.float32)
    return ControllerParams(
        input_weights=jnp.asarray(input_weights),
        recurrent_weights=jnp.asarray(recurrent_weights),
        readout_weights=jnp.asarray(readout_weights),
        readout_bias=jnp.asarray(0.0, dtype=jnp.float32),
    )


def initial_controller_state(batch_size: int, config: ExperimentConfig) -> ControllerState:
    shape = (int(batch_size), config.num_neurons)
    return ControllerState(
        membrane=jnp.zeros(shape, dtype=jnp.float32),
        refractory_count=jnp.zeros(shape, dtype=jnp.float32),
        asc=jnp.zeros((int(batch_size), config.num_neurons, 2), dtype=jnp.float32),
        spikes=jnp.zeros(shape, dtype=jnp.float32),
        external_current_buffer=jnp.zeros(shape, dtype=jnp.float32),
        rate_trace_hz=jnp.zeros(shape, dtype=jnp.float32),
    )


def generate_episode_fixture(
    seed: int,
    episode_count: int,
    config: ExperimentConfig,
    *,
    impulse_ns: float | None = None,
) -> dict[str, np.ndarray]:
    """Create deterministic initial states and two alternating-sign pulses."""
    rng = np.random.default_rng(int(seed))
    count = int(episode_count)
    initial_states = np.column_stack(
        (
            rng.uniform(-0.05, 0.05, size=count),
            rng.uniform(-0.05, 0.05, size=count),
            rng.uniform(-math.radians(2.0), math.radians(2.0), size=count),
            rng.uniform(-0.05, 0.05, size=count),
        )
    ).astype(np.float32)
    first_onsets = rng.integers(
        config.first_pulse_start_min,
        config.first_pulse_start_max + 1,
        size=count,
        dtype=np.int32,
    )
    second_onsets = rng.integers(
        config.second_pulse_start_min,
        config.second_pulse_start_max + 1,
        size=count,
        dtype=np.int32,
    )
    initial_sign = rng.choice(np.asarray((-1.0, 1.0), dtype=np.float32), size=count)
    impulse = config.nominal_impulse_ns if impulse_ns is None else float(impulse_ns)
    pulse_force = impulse / (config.pulse_duration_steps * config.control_dt_s)
    disturbances = np.zeros((count, config.episode_steps), dtype=np.float32)
    for episode in range(count):
        first = int(first_onsets[episode])
        second = int(second_onsets[episode])
        disturbances[
            episode, first : first + config.pulse_duration_steps
        ] = initial_sign[episode] * np.float32(pulse_force)
        disturbances[
            episode, second : second + config.pulse_duration_steps
        ] = -initial_sign[episode] * np.float32(pulse_force)
    return {
        "initial_states": initial_states,
        "disturbances": disturbances,
        "pulse_onsets": np.stack((first_onsets, second_onsets), axis=1),
        "initial_sign": initial_sign.astype(np.float32),
        "impulse_ns": np.asarray(impulse, dtype=np.float32),
    }


def save_fixture(path: Path, fixture: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **fixture)


def controller_step(
    params: ControllerParams,
    state: ControllerState,
    physical_state: jnp.ndarray,
    config: ExperimentConfig,
    *,
    surrogate_enabled: bool,
    recurrence_enabled: bool,
) -> tuple[jnp.ndarray, ControllerState, jnp.ndarray, jnp.ndarray]:
    """Advance 20 binary-spike GLIF3 steps and emit one bounded force."""
    state_scale = jnp.asarray(
        (
            config.cart_position_limit_m,
            2.0,
            config.pole_angle_limit_rad,
            2.0,
        ),
        dtype=jnp.float32,
    )
    normalized_state = physical_state / state_scale[None, :]
    inputs = jnp.concatenate(
        (normalized_state, jnp.ones((physical_state.shape[0], 1), dtype=jnp.float32)),
        axis=1,
    )
    external_current = jnp.einsum("bf,fn->bn", inputs, params.input_weights)
    neuron_bias = jnp.linspace(
        config.bias_current_low,
        config.bias_current_high,
        config.num_neurons,
        dtype=jnp.float32,
    )[None, :]
    external_current = external_current + neuron_bias

    membrane_decay = jnp.asarray(
        math.exp(-config.neural_dt_ms / config.membrane_tau_ms), dtype=jnp.float32
    )
    asc_decay = jnp.asarray(
        (
            math.exp(-config.neural_dt_ms / config.asc_tau_fast_ms),
            math.exp(-config.neural_dt_ms / config.asc_tau_slow_ms),
        ),
        dtype=jnp.float32,
    )
    asc_amplitudes = jnp.asarray(
        (config.asc_amplitude_fast, config.asc_amplitude_slow), dtype=jnp.float32
    )
    rate_decay = jnp.asarray(math.exp(-config.neural_dt_ms / 20.0), dtype=jnp.float32)

    def neural_substep(carry: ControllerState, _):
        recurrent_current = jnp.einsum(
            "bi,ij->bj", carry.spikes, params.recurrent_weights
        )
        if not recurrence_enabled:
            recurrent_current = jnp.zeros_like(recurrent_current)
        total_current = (
            carry.external_current_buffer
            + recurrent_current
            + jnp.sum(carry.asc, axis=-1)
        )
        in_refractory = jax.lax.stop_gradient(carry.refractory_count > 0.0)
        refractory_count = jnp.maximum(carry.refractory_count - 1.0, 0.0)
        membrane_candidate = (
            membrane_decay * carry.membrane + (1.0 - membrane_decay) * total_current
        )
        membrane_candidate = jnp.where(in_refractory, 0.0, membrane_candidate)
        surrogate = spike_surrogate(membrane_candidate - 1.0)
        hard_spikes = jax.lax.stop_gradient(surrogate)
        if surrogate_enabled:
            spikes = hard_spikes + config.surrogate_gradient_scale * (
                surrogate - hard_spikes
            )
        else:
            spikes = hard_spikes
        spikes = spikes * (~in_refractory).astype(jnp.float32)
        membrane = membrane_candidate + spikes * (0.0 - membrane_candidate)
        asc = carry.asc * asc_decay[None, None, :]
        asc = asc + spikes[:, :, None] * asc_amplitudes[None, None, :]
        refractory_count = refractory_count + spikes * (
            float(config.refractory_steps) - refractory_count
        )
        rate_trace_hz = (
            rate_decay * carry.rate_trace_hz
            + (1.0 - rate_decay) * spikes * (1000.0 / config.neural_dt_ms)
        )
        next_state = ControllerState(
            membrane=membrane,
            refractory_count=refractory_count,
            asc=asc,
            spikes=spikes,
            # Apply observation-derived current on the following neural step.
            external_current_buffer=external_current,
            rate_trace_hz=rate_trace_hz,
        )
        return next_state, spikes

    final_state, spike_history = jax.lax.scan(
        neural_substep,
        state,
        xs=None,
        length=config.neural_steps_per_control,
    )
    spike_counts = jnp.sum(spike_history, axis=0)
    rates_hz = 1000.0 * spike_counts / (
        config.neural_steps_per_control * config.neural_dt_ms
    )
    # Read out the spike rate within the current 20-ms control bin.
    raw_force = jnp.einsum("bn,n->b", rates_hz / 100.0, params.readout_weights)
    raw_force = raw_force + params.readout_bias
    force = config.force_limit_n * jnp.tanh(raw_force)
    return force, final_state, jnp.mean(rates_hz, axis=1), spike_counts


def cartpole_step(
    state: jnp.ndarray,
    control_force: jnp.ndarray,
    disturbance_force: jnp.ndarray,
    config: ExperimentConfig,
) -> jnp.ndarray:
    """One differentiable Euler step of the standard nonlinear CartPole."""
    x, x_dot, theta, theta_dot = jnp.moveaxis(state, -1, 0)
    effective_disturbance = config.disturbance_dynamics_gain * disturbance_force
    force = control_force + effective_disturbance
    sin_theta = jnp.sin(theta)
    cos_theta = jnp.cos(theta)
    total_mass = config.cart_mass_kg + config.pole_mass_kg
    polemass_length = config.pole_mass_kg * config.half_pole_length_m
    temp = (
        force + polemass_length * theta_dot * theta_dot * sin_theta
    ) / total_mass
    theta_acc = (
        config.gravity * sin_theta
        + config.disturbance_lever_fraction
        * (effective_disturbance / config.pole_mass_kg)
        * cos_theta
        - cos_theta * temp
    ) / (
        config.half_pole_length_m
        * (4.0 / 3.0 - config.pole_mass_kg * cos_theta * cos_theta / total_mass)
    )
    x_acc = temp - polemass_length * theta_acc * cos_theta / total_mass
    dt = config.control_dt_s
    # Match the default Gym CartPole explicit-Euler update ordering.
    next_x = x + dt * x_dot
    next_theta = theta + dt * theta_dot
    next_x_dot = x_dot + dt * x_acc
    next_theta_dot = theta_dot + dt * theta_acc
    return jnp.stack((next_x, next_x_dot, next_theta, next_theta_dot), axis=-1)


def _per_step_task_cost(
    state: jnp.ndarray,
    force: jnp.ndarray,
    config: ExperimentConfig,
) -> jnp.ndarray:
    x, x_dot, theta, theta_dot = jnp.moveaxis(state, -1, 0)
    return (
        config.cart_position_cost * x * x
        + config.cart_velocity_cost * x_dot * x_dot
        + config.pole_angle_cost * theta * theta
        + config.pole_angular_velocity_cost * theta_dot * theta_dot
        + config.control_cost * force * force
    )


def make_rollout_fn(config: ExperimentConfig, condition: str):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    surrogate_enabled = condition in {"full", "no_recurrence"}
    recurrence_enabled = condition != "no_recurrence"

    def rollout(
        params: ControllerParams,
        initial_states: jnp.ndarray,
        disturbances: jnp.ndarray,
    ) -> RolloutOutput:
        batch_size = int(initial_states.shape[0])
        initial = RolloutCarry(
            physical_state=initial_states,
            controller_state=initial_controller_state(batch_size, config),
            alive=jnp.ones((batch_size,), dtype=bool),
            force_buffer=jnp.zeros(
                (batch_size, config.actuation_delay_control_steps), dtype=jnp.float32
            ),
        )
        time_indices = jnp.arange(config.episode_steps, dtype=jnp.int32)

        def control_step(carry: RolloutCarry, values):
            disturbance, time_index = values
            proposed_force, controller_state, mean_rate_hz, spike_counts = controller_step(
                params,
                carry.controller_state,
                carry.physical_state,
                config,
                surrogate_enabled=surrogate_enabled,
                recurrence_enabled=recurrence_enabled,
            )
            force = carry.force_buffer[:, 0]
            physical_state = cartpole_step(
                carry.physical_state, force, disturbance, config
            )
            within_bounds = (
                (jnp.abs(physical_state[:, 2]) <= config.pole_angle_limit_rad)
                & (jnp.abs(physical_state[:, 0]) <= config.cart_position_limit_m)
            )
            alive = jax.lax.stop_gradient(carry.alive & within_bounds)
            ordinary_cost = _per_step_task_cost(physical_state, force, config)
            angle_ratio = physical_state[:, 2] / config.pole_angle_limit_rad
            position_ratio = physical_state[:, 0] / config.cart_position_limit_m
            barrier = config.stability_barrier_cost * (
                jnp.power(angle_ratio, 8) + jnp.power(position_ratio, 8)
            )
            ordinary_cost = ordinary_cost + barrier
            step_cost = jnp.where(
                alive,
                ordinary_cost,
                jnp.asarray(config.failure_cost_per_step, dtype=jnp.float32),
            )
            # Preserve failed trajectories while blocking gradients through post-failure dynamics.
            physical_state_for_gradient = jnp.where(
                alive[:, None], physical_state, jax.lax.stop_gradient(physical_state)
            )
            controller_state_for_gradient = jax.tree_util.tree_map(
                lambda value: jnp.where(
                    alive[:, None], value, jax.lax.stop_gradient(value)
                )
                if value.ndim == 2
                else jnp.where(
                    alive[:, None, None], value, jax.lax.stop_gradient(value)
                ),
                controller_state,
            )
            next_carry = RolloutCarry(
                physical_state_for_gradient,
                controller_state_for_gradient,
                alive,
                jnp.concatenate(
                    (carry.force_buffer[:, 1:], proposed_force[:, None]), axis=1
                ),
            )
            detach = ((time_index + 1) % config.bptt_truncate_steps) == 0
            next_carry = jax.lax.cond(
                detach,
                lambda value: jax.tree_util.tree_map(jax.lax.stop_gradient, value),
                lambda value: value,
                next_carry,
            )
            return next_carry, (
                physical_state,
                force,
                mean_rate_hz,
                spike_counts,
                step_cost,
            )

        _, outputs = jax.lax.scan(
            control_step,
            initial,
            (jnp.swapaxes(disturbances, 0, 1), time_indices),
        )
        states_t, forces_t, rates_t, spike_counts_t, step_costs_t = outputs
        states = jnp.swapaxes(states_t, 0, 1)
        forces = jnp.swapaxes(forces_t, 0, 1)
        mean_rates_hz = jnp.swapaxes(rates_t, 0, 1)
        spike_counts = jnp.swapaxes(spike_counts_t, 0, 1)
        task_cost_per_episode = jnp.sum(jnp.swapaxes(step_costs_t, 0, 1), axis=1)
        terminal_cost = _per_step_task_cost(states[:, -1], forces[:, -1], config)
        task_cost_per_episode = task_cost_per_episode + (
            config.terminal_cost_multiplier - 1.0
        ) * terminal_cost
        firing_loss = jnp.mean(
            jnp.square((mean_rates_hz - config.firing_rate_target_hz) / 100.0)
        )
        task_cost = jnp.mean(task_cost_per_episode)
        objective = task_cost + config.firing_rate_regularizer * firing_loss
        return RolloutOutput(
            task_cost=task_cost,
            objective=objective,
            states=states,
            forces=forces,
            mean_rates_hz=mean_rates_hz,
            spike_counts=spike_counts,
        )

    return rollout


def trainable_mask(params: ControllerParams, condition: str) -> ControllerParams:
    if condition == "frozen":
        return jax.tree_util.tree_map(jnp.zeros_like, params)
    if condition in {"readout", "stop_gradient"}:
        return ControllerParams(
            input_weights=jnp.zeros_like(params.input_weights),
            recurrent_weights=jnp.zeros_like(params.recurrent_weights),
            readout_weights=jnp.ones_like(params.readout_weights),
            readout_bias=jnp.ones_like(params.readout_bias),
        )
    if condition == "no_recurrence":
        return ControllerParams(
            input_weights=jnp.ones_like(params.input_weights),
            recurrent_weights=jnp.zeros_like(params.recurrent_weights),
            readout_weights=jnp.ones_like(params.readout_weights),
            readout_bias=jnp.ones_like(params.readout_bias),
        )
    return jax.tree_util.tree_map(jnp.ones_like, params)


def zeros_like_params(params: ControllerParams) -> ControllerParams:
    return jax.tree_util.tree_map(jnp.zeros_like, params)


def initial_adam_state(params: ControllerParams) -> AdamState:
    zeros = zeros_like_params(params)
    return AdamState(jnp.asarray(0, dtype=jnp.int32), zeros, zeros)


def global_norm(tree: Any) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves))


def adam_update(
    params: ControllerParams,
    gradients: ControllerParams,
    state: AdamState,
    mask: ControllerParams,
    config: ExperimentConfig,
) -> tuple[ControllerParams, AdamState, jnp.ndarray, jnp.ndarray]:
    gradients = jax.tree_util.tree_map(lambda grad, keep: grad * keep, gradients, mask)
    raw_norm = global_norm(gradients)
    clip_scale = jnp.minimum(
        1.0, config.gradient_clip_norm / jnp.maximum(raw_norm, 1.0e-12)
    )
    gradients = jax.tree_util.tree_map(lambda grad: grad * clip_scale, gradients)
    step = state.step + 1
    first = jax.tree_util.tree_map(
        lambda old, grad: config.adam_beta1 * old + (1.0 - config.adam_beta1) * grad,
        state.first_moment,
        gradients,
    )
    second = jax.tree_util.tree_map(
        lambda old, grad: config.adam_beta2 * old + (1.0 - config.adam_beta2) * grad * grad,
        state.second_moment,
        gradients,
    )
    first_correction = 1.0 - config.adam_beta1 ** step.astype(jnp.float32)
    second_correction = 1.0 - config.adam_beta2 ** step.astype(jnp.float32)
    updates = jax.tree_util.tree_map(
        lambda m, v: config.learning_rate
        * (m / first_correction)
        / (jnp.sqrt(v / second_correction) + config.adam_epsilon),
        first,
        second,
    )
    next_params = jax.tree_util.tree_map(
        lambda value, update, keep: value - update * keep,
        params,
        updates,
        mask,
    )
    if condition_uses_recurrence(mask):
        next_params = next_params._replace(
            recurrent_weights=next_params.recurrent_weights
            * (1.0 - jnp.eye(config.num_neurons, dtype=jnp.float32))
        )
    return next_params, AdamState(step, first, second), raw_norm, raw_norm * clip_scale


def condition_uses_recurrence(mask: ControllerParams) -> bool:
    # Clamp the recurrent diagonal using the static traced shape.
    del mask
    return True


def params_to_numpy(params: ControllerParams) -> dict[str, np.ndarray]:
    return {name: np.asarray(value) for name, value in params._asdict().items()}


def params_from_mapping(mapping: dict[str, Any]) -> ControllerParams:
    return ControllerParams(
        input_weights=jnp.asarray(mapping["input_weights"], dtype=jnp.float32),
        recurrent_weights=jnp.asarray(mapping["recurrent_weights"], dtype=jnp.float32),
        readout_weights=jnp.asarray(mapping["readout_weights"], dtype=jnp.float32),
        readout_bias=jnp.asarray(mapping["readout_bias"], dtype=jnp.float32),
    )


def save_checkpoint(
    path: Path,
    params: ControllerParams,
    *,
    initial_params: ControllerParams,
    condition: str,
    seed: int,
    selected_step: int,
    validation_cost: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = params_to_numpy(params)
    payload.update(
        {
            "initial_input_weights": np.asarray(initial_params.input_weights),
            "initial_recurrent_weights": np.asarray(initial_params.recurrent_weights),
            "initial_readout_weights": np.asarray(initial_params.readout_weights),
            "initial_readout_bias": np.asarray(initial_params.readout_bias),
            "condition": np.asarray(condition),
            "seed": np.asarray(seed, dtype=np.int32),
            "selected_step": np.asarray(selected_step, dtype=np.int32),
            "validation_cost": np.asarray(validation_cost, dtype=np.float64),
        }
    )
    np.savez_compressed(path, **payload)


def load_checkpoint(path: Path) -> tuple[ControllerParams, ControllerParams, dict[str, Any]]:
    with np.load(path) as data:
        params = params_from_mapping({name: data[name] for name in ControllerParams._fields})
        initial = ControllerParams(
            input_weights=jnp.asarray(data["initial_input_weights"]),
            recurrent_weights=jnp.asarray(data["initial_recurrent_weights"]),
            readout_weights=jnp.asarray(data["initial_readout_weights"]),
            readout_bias=jnp.asarray(data["initial_readout_bias"]),
        )
        metadata = {
            "condition": str(data["condition"].item()),
            "seed": int(data["seed"]),
            "selected_step": int(data["selected_step"]),
            "validation_cost": float(data["validation_cost"]),
        }
    return params, initial, metadata


def rollout_to_numpy(output: RolloutOutput) -> dict[str, np.ndarray | float]:
    return {
        "task_cost": float(output.task_cost),
        "objective": float(output.objective),
        "states": np.asarray(output.states),
        "forces": np.asarray(output.forces),
        "mean_rates_hz": np.asarray(output.mean_rates_hz),
        "spike_counts": np.asarray(output.spike_counts),
    }


def episode_costs(
    states: np.ndarray,
    forces: np.ndarray,
    config: ExperimentConfig,
) -> np.ndarray:
    x = states[..., 0]
    x_dot = states[..., 1]
    theta = states[..., 2]
    theta_dot = states[..., 3]
    step_costs = (
        config.cart_position_cost * x * x
        + config.cart_velocity_cost * x_dot * x_dot
        + config.pole_angle_cost * theta * theta
        + config.pole_angular_velocity_cost * theta_dot * theta_dot
        + config.control_cost * forces * forces
    )
    step_costs = step_costs + config.stability_barrier_cost * (
        np.power(states[..., 2] / config.pole_angle_limit_rad, 8)
        + np.power(states[..., 0] / config.cart_position_limit_m, 8)
    )
    within_bounds = (
        (np.abs(states[..., 2]) <= config.pole_angle_limit_rad)
        & (np.abs(states[..., 0]) <= config.cart_position_limit_m)
    )
    alive = np.logical_and.accumulate(within_bounds, axis=1)
    step_costs = np.where(alive, step_costs, config.failure_cost_per_step)
    result = np.sum(step_costs, axis=1)
    if config.terminal_cost_multiplier != 1.0:
        result = result + (config.terminal_cost_multiplier - 1.0) * step_costs[:, -1]
    return result.astype(np.float64)


def stable_episode_mask(states: np.ndarray, config: ExperimentConfig) -> np.ndarray:
    return (
        np.all(np.abs(states[..., 2]) <= config.pole_angle_limit_rad, axis=1)
        & np.all(np.abs(states[..., 0]) <= config.cart_position_limit_m, axis=1)
    )


def aligned_absolute_angle(
    states: np.ndarray,
    pulse_onsets: np.ndarray,
    config: ExperimentConfig,
) -> np.ndarray:
    absolute_angle = np.abs(states[..., 2])
    traces: list[np.ndarray] = []
    horizon = config.aligned_horizon_steps
    for episode in range(states.shape[0]):
        for onset in pulse_onsets[episode]:
            start = int(onset)
            stop = start + horizon
            if stop <= absolute_angle.shape[1]:
                traces.append(absolute_angle[episode, start:stop])
    if not traces:
        raise ValueError("no complete perturbation-aligned traces")
    return np.mean(np.stack(traces, axis=0), axis=0).astype(np.float64)


def recovery_metrics(
    states: np.ndarray,
    pulse_onsets: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, Any]:
    absolute_angle = np.abs(states[..., 2])
    stable = stable_episode_mask(states, config)
    recovered: list[bool] = []
    recovery_steps: list[int] = []
    for episode in range(states.shape[0]):
        for perturbation_index, onset_value in enumerate(pulse_onsets[episode]):
            onset = int(onset_value)
            pre_start = max(0, onset - config.recovery_pre_steps)
            pre_mean = float(np.mean(absolute_angle[episode, pre_start:onset]))
            if perturbation_index + 1 < pulse_onsets.shape[1]:
                stop = int(pulse_onsets[episode, perturbation_index + 1])
            else:
                stop = absolute_angle.shape[1]
            post = absolute_angle[episode, onset:stop]
            if post.size < config.recovery_hold_steps:
                recovered.append(False)
                continue
            peak_window = min(config.recovery_peak_window_steps, int(post.size))
            peak_index = int(np.argmax(post[:peak_window]))
            peak = float(post[peak_index])
            threshold = pre_mean + config.recovery_fraction_of_peak * max(
                0.0, peak - pre_mean
            )
            found: int | None = None
            first_candidate = peak_index
            last_candidate = post.size - config.recovery_hold_steps
            for candidate in range(first_candidate, last_candidate + 1):
                window = post[candidate : candidate + config.recovery_hold_steps]
                if np.all(window <= threshold):
                    found = candidate
                    break
            did_recover = bool(stable[episode]) and found is not None
            recovered.append(did_recover)
            if did_recover and found is not None:
                recovery_steps.append(int(found))
    recovered_array = np.asarray(recovered, dtype=bool)
    return {
        "recovery_fraction": float(np.mean(recovered_array)) if recovered else 0.0,
        "recovered_count": int(np.sum(recovered_array)),
        "perturbation_count": int(len(recovered)),
        "recovery_steps": np.asarray(recovery_steps, dtype=np.int32),
        "median_recovery_steps": (
            float(np.median(recovery_steps)) if recovery_steps else float("nan")
        ),
    }


def parameter_change_norms(
    params: ControllerParams,
    initial_params: ControllerParams,
) -> dict[str, float]:
    return {
        "input": float(np.linalg.norm(np.asarray(params.input_weights - initial_params.input_weights))),
        "recurrent": float(
            np.linalg.norm(np.asarray(params.recurrent_weights - initial_params.recurrent_weights))
        ),
        "readout": float(
            np.linalg.norm(np.asarray(params.readout_weights - initial_params.readout_weights))
        ),
        "readout_bias": float(np.abs(np.asarray(params.readout_bias - initial_params.readout_bias))),
    }


def summarize_nominal_rollout(
    output: dict[str, Any],
    fixture: dict[str, np.ndarray],
    params: ControllerParams,
    initial_params: ControllerParams,
    config: ExperimentConfig,
) -> dict[str, Any]:
    states = np.asarray(output["states"])
    forces = np.asarray(output["forces"])
    costs = episode_costs(states, forces, config)
    stable = stable_episode_mask(states, config)
    aligned = aligned_absolute_angle(states, fixture["pulse_onsets"], config)
    recovery = recovery_metrics(states, fixture["pulse_onsets"], config)
    peak_angles = []
    for episode in range(states.shape[0]):
        for onset_value in fixture["pulse_onsets"][episode]:
            onset = int(onset_value)
            stop = min(states.shape[1], onset + config.aligned_horizon_steps)
            peak_angles.append(float(np.max(np.abs(states[episode, onset:stop, 2]))))
    result: dict[str, Any] = {
        "mean_task_cost": float(np.mean(costs)),
        "median_episode_cost": float(np.median(costs)),
        "stable_fraction": float(np.mean(stable)),
        "angle_error_auc_rad_s": float(np.sum(aligned) * config.control_dt_s),
        "peak_post_perturbation_angle_rad": float(np.mean(peak_angles)),
        "mean_firing_rate_hz": float(np.mean(output["mean_rates_hz"])),
        "parameter_change_norms": parameter_change_norms(params, initial_params),
    }
    result.update({key: value for key, value in recovery.items() if key != "recovery_steps"})
    return result
