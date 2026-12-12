"""Train one seed and condition of the disturbed-CartPole experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from enactome.experiments.cartpole.model import (
    CONDITIONS,
    ExperimentConfig,
    adam_update,
    generate_episode_fixture,
    initial_adam_state,
    initialize_controller,
    make_rollout_fn,
    params_to_numpy,
    save_checkpoint,
    save_fixture,
    trainable_mask,
)

import jax
import jax.numpy as jnp
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None, help="Optional smoke-test override")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--surrogate-gradient-scale", type=float, default=None)
    parser.add_argument("--half-pole-length-m", type=float, default=None)
    parser.add_argument("--failure-cost-per-step", type=float, default=None)
    parser.add_argument("--firing-rate-regularizer", type=float, default=None)
    parser.add_argument("--pole-angle-cost", type=float, default=None)
    parser.add_argument("--pole-angular-velocity-cost", type=float, default=None)
    parser.add_argument("--actuation-delay-control-steps", type=int, default=None)
    parser.add_argument("--disturbance-lever-fraction", type=float, default=None)
    parser.add_argument("--disturbance-dynamics-gain", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    if any(
        value is not None
        for value in (
            args.steps,
            args.learning_rate,
            args.surrogate_gradient_scale,
            args.half_pole_length_m,
            args.failure_cost_per_step,
            args.firing_rate_regularizer,
            args.pole_angle_cost,
            args.pole_angular_velocity_cost,
            args.actuation_delay_control_steps,
            args.disturbance_lever_fraction,
            args.disturbance_dynamics_gain,
        )
    ):
        values = config.__dict__.copy()
        if args.steps is not None:
            values["optimization_steps"] = int(args.steps)
        if args.learning_rate is not None:
            values["learning_rate"] = float(args.learning_rate)
        if args.surrogate_gradient_scale is not None:
            values["surrogate_gradient_scale"] = float(args.surrogate_gradient_scale)
        if args.half_pole_length_m is not None:
            values["half_pole_length_m"] = float(args.half_pole_length_m)
        if args.failure_cost_per_step is not None:
            values["failure_cost_per_step"] = float(args.failure_cost_per_step)
        if args.firing_rate_regularizer is not None:
            values["firing_rate_regularizer"] = float(args.firing_rate_regularizer)
        if args.pole_angle_cost is not None:
            values["pole_angle_cost"] = float(args.pole_angle_cost)
        if args.pole_angular_velocity_cost is not None:
            values["pole_angular_velocity_cost"] = float(args.pole_angular_velocity_cost)
        if args.actuation_delay_control_steps is not None:
            values["actuation_delay_control_steps"] = int(args.actuation_delay_control_steps)
        if args.disturbance_lever_fraction is not None:
            values["disturbance_lever_fraction"] = float(args.disturbance_lever_fraction)
        if args.disturbance_dynamics_gain is not None:
            values["disturbance_dynamics_gain"] = float(args.disturbance_dynamics_gain)
        config = ExperimentConfig(**values)
    # Explicit learning-rate overrides take precedence over condition multipliers.
    if args.learning_rate is None and args.condition in {"full", "no_recurrence"}:
        values = config.__dict__.copy()
        multiplier = (
            config.full_learning_rate_multiplier
            if args.condition == "full"
            else config.no_recurrence_learning_rate_multiplier
        )
        values["learning_rate"] = float(config.learning_rate * multiplier)
        config = ExperimentConfig(**values)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config.to_json(output_dir / "config.json")

    train_fixture = generate_episode_fixture(10_000 + args.seed, config.train_episodes, config)
    validation_fixture = generate_episode_fixture(
        20_000 + args.seed, config.validation_episodes, config
    )
    save_fixture(output_dir / "train_fixture.npz", train_fixture)
    save_fixture(output_dir / "validation_fixture.npz", validation_fixture)

    initial_params = initialize_controller(args.seed, config)
    params = initial_params
    condition = args.condition
    rollout = make_rollout_fn(config, condition)
    train_initial = jnp.asarray(train_fixture["initial_states"])
    train_disturbances = jnp.asarray(train_fixture["disturbances"])
    validation_initial = jnp.asarray(validation_fixture["initial_states"])
    validation_disturbances = jnp.asarray(validation_fixture["disturbances"])

    def objective(current_params):
        output = rollout(current_params, train_initial, train_disturbances)
        return output.objective, (output.task_cost, jnp.mean(output.mean_rates_hz))

    value_and_grad = jax.jit(jax.value_and_grad(objective, has_aux=True))
    validation_rollout = jax.jit(rollout)
    mask = trainable_mask(params, condition)
    optimizer = initial_adam_state(params)

    @jax.jit
    def update(current_params, current_optimizer):
        (loss, (task_cost, mean_rate)), gradients = value_and_grad(current_params)
        next_params, next_optimizer, raw_norm, clipped_norm = adam_update(
            current_params, gradients, current_optimizer, mask, config
        )
        return (
            next_params,
            next_optimizer,
            loss,
            task_cost,
            mean_rate,
            raw_norm,
            clipped_norm,
        )

    start = time.time()
    initial_validation = validation_rollout(
        params, validation_initial, validation_disturbances
    )
    jax.block_until_ready(initial_validation.task_cost)
    best_params = params
    best_validation = float(initial_validation.task_cost)
    best_step = 0
    history: list[dict[str, float | int]] = [
        {
            "step": 0,
            "train_objective": float("nan"),
            "train_task_cost": float("nan"),
            "validation_task_cost": best_validation,
            "running_best_validation_task_cost": best_validation,
            "mean_firing_rate_hz": float(initial_validation.mean_rates_hz.mean()),
            "raw_gradient_norm": float("nan"),
            "clipped_gradient_norm": float("nan"),
            "elapsed_s": time.time() - start,
        }
    ]
    if condition == "frozen":
        total_steps = 0
    else:
        total_steps = config.optimization_steps

    for step in range(1, total_steps + 1):
        (
            params,
            optimizer,
            loss,
            train_task_cost,
            train_rate,
            raw_norm,
            clipped_norm,
        ) = update(params, optimizer)
        should_validate = step == 1 or step % config.validation_interval == 0 or step == total_steps
        if not should_validate:
            continue
        validation = validation_rollout(params, validation_initial, validation_disturbances)
        jax.block_until_ready(validation.task_cost)
        validation_cost = float(validation.task_cost)
        if np.isfinite(validation_cost) and validation_cost < best_validation:
            best_validation = validation_cost
            best_params = jax.tree_util.tree_map(lambda value: jnp.array(value), params)
            best_step = step
        row = {
            "step": step,
            "train_objective": float(loss),
            "train_task_cost": float(train_task_cost),
            "validation_task_cost": validation_cost,
            "running_best_validation_task_cost": best_validation,
            "mean_firing_rate_hz": float(train_rate),
            "raw_gradient_norm": float(raw_norm),
            "clipped_gradient_norm": float(clipped_norm),
            "elapsed_s": time.time() - start,
        }
        history.append(row)
        print(
            f"condition={condition} seed={args.seed} step={step:4d} "
            f"train={float(train_task_cost):.6g} val={validation_cost:.6g} "
            f"best={best_validation:.6g}@{best_step} rate={float(train_rate):.3f}Hz "
            f"grad={float(raw_norm):.4g}",
            flush=True,
        )

    save_checkpoint(
        output_dir / "checkpoint_best.npz",
        best_params,
        initial_params=initial_params,
        condition=condition,
        seed=args.seed,
        selected_step=best_step,
        validation_cost=best_validation,
    )
    save_checkpoint(
        output_dir / "checkpoint_final.npz",
        params,
        initial_params=initial_params,
        condition=condition,
        seed=args.seed,
        selected_step=total_steps,
        validation_cost=float(history[-1]["validation_task_cost"]),
    )
    with (output_dir / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    metadata = {
        "condition": condition,
        "seed": args.seed,
        "selected_step": best_step,
        "best_validation_task_cost": best_validation,
        "initial_validation_task_cost": float(initial_validation.task_cost),
        "elapsed_s": time.time() - start,
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "parameter_shapes": {
            name: list(value.shape) for name, value in params_to_numpy(best_params).items()
        },
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
