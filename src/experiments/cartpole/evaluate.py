"""Evaluate one selected checkpoint on held-out episodes and impulse sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from enactome.experiments.cartpole.model import (
    ExperimentConfig,
    aligned_absolute_angle,
    episode_costs,
    generate_episode_fixture,
    load_checkpoint,
    make_rollout_fn,
    recovery_metrics,
    rollout_to_numpy,
    save_fixture,
    stable_episode_mask,
    summarize_nominal_rollout,
)

import jax
import jax.numpy as jnp
import numpy as np


IMPULSES_NS = (0.0, 0.12, 0.24, 0.36, 0.48)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config = ExperimentConfig.from_json(run_dir / "config.json")
    params, initial_params, checkpoint_metadata = load_checkpoint(
        run_dir / "checkpoint_best.npz"
    )
    condition = checkpoint_metadata["condition"]
    seed = int(checkpoint_metadata["seed"])
    rollout = jax.jit(make_rollout_fn(config, condition))
    test_seed = 30_000 + seed
    metrics_by_impulse: dict[str, dict] = {}
    nominal_payload: dict[str, np.ndarray] | None = None
    start = time.time()

    for impulse in IMPULSES_NS:
        fixture = generate_episode_fixture(
            test_seed, config.test_episodes, config, impulse_ns=impulse
        )
        output = rollout(
            params,
            jnp.asarray(fixture["initial_states"]),
            jnp.asarray(fixture["disturbances"]),
        )
        jax.block_until_ready(output.task_cost)
        numpy_output = rollout_to_numpy(output)
        summary = summarize_nominal_rollout(
            numpy_output, fixture, params, initial_params, config
        )
        metrics_by_impulse[f"{impulse:.2f}"] = summary
        if np.isclose(impulse, config.nominal_impulse_ns):
            states = np.asarray(numpy_output["states"])
            forces = np.asarray(numpy_output["forces"])
            recovery = recovery_metrics(states, fixture["pulse_onsets"], config)
            nominal_payload = {
                "states": states.astype(np.float32),
                "forces": forces.astype(np.float32),
                "mean_rates_hz": np.asarray(numpy_output["mean_rates_hz"], dtype=np.float32),
                "spike_counts": np.asarray(numpy_output["spike_counts"], dtype=np.float32),
                "pulse_onsets": fixture["pulse_onsets"].astype(np.int32),
                "initial_states": fixture["initial_states"].astype(np.float32),
                "disturbances": fixture["disturbances"].astype(np.float32),
                "episode_costs": episode_costs(states, forces, config),
                "stable_episode_mask": stable_episode_mask(states, config),
                "aligned_absolute_angle": aligned_absolute_angle(
                    states, fixture["pulse_onsets"], config
                ),
                "recovery_steps": np.asarray(recovery["recovery_steps"], dtype=np.int32),
            }
            save_fixture(run_dir / "test_fixture_nominal.npz", fixture)

    if nominal_payload is None:
        raise RuntimeError("nominal impulse missing from evaluation sweep")
    np.savez_compressed(run_dir / "evaluation_nominal.npz", **nominal_payload)
    payload = {
        "condition": condition,
        "seed": seed,
        "test_seed": test_seed,
        "selected_step": checkpoint_metadata["selected_step"],
        "selected_validation_cost": checkpoint_metadata["validation_cost"],
        "nominal_impulse_ns": config.nominal_impulse_ns,
        "impulses_ns": list(IMPULSES_NS),
        "metrics_by_impulse": metrics_by_impulse,
        "elapsed_s": time.time() - start,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    (run_dir / "evaluation_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    print(json.dumps(payload, sort_keys=True, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
