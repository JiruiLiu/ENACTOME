"""Aggregate five-seed disturbed-CartPole metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np



DISPLAY_ORDER = ("frozen", "readout", "stop_gradient", "no_recurrence", "full")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    return parser.parse_args()


def interval(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"median": float("nan"), "q25": float("nan"), "q75": float("nan"), "values": values}
    return {
        "median": float(np.median(finite)),
        "q25": float(np.percentile(finite, 25)),
        "q75": float(np.percentile(finite, 75)),
        "values": [float(value) for value in values],
    }


def load_metrics(root: Path, condition: str, seed: int) -> dict[str, Any]:
    path = root / "runs" / condition / f"seed_{seed}" / "evaluation_metrics.json"
    return json.loads(path.read_text())


def load_training_metadata(root: Path, condition: str, seed: int) -> dict[str, Any]:
    path = root / "runs" / condition / f"seed_{seed}" / "training_metadata.json"
    return json.loads(path.read_text())


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    nominal_key = "0.24"
    summary: dict[str, Any] = {"seeds": seeds, "conditions": {}}
    raw: dict[str, list[dict[str, Any]]] = {}
    for condition in DISPLAY_ORDER:
        records = [load_metrics(root, condition, seed) for seed in seeds]
        training_records = [
            load_training_metadata(root, condition, seed) for seed in seeds
        ]
        raw[condition] = records
        nominal = [record["metrics_by_impulse"][nominal_key] for record in records]
        condition_summary: dict[str, Any] = {
            "test_task_cost": interval([item["mean_task_cost"] for item in nominal]),
            "stable_fraction": interval([item["stable_fraction"] for item in nominal]),
            "angle_error_auc_rad_s": interval(
                [item["angle_error_auc_rad_s"] for item in nominal]
            ),
            "peak_post_perturbation_angle_rad": interval(
                [item["peak_post_perturbation_angle_rad"] for item in nominal]
            ),
            "recovery_fraction": interval([item["recovery_fraction"] for item in nominal]),
            "median_recovery_steps": interval(
                [item["median_recovery_steps"] for item in nominal]
            ),
            "parameter_change_norms": {
                name: interval(
                    [item["parameter_change_norms"][name] for item in nominal]
                )
                for name in ("input", "recurrent", "readout", "readout_bias")
            },
            "robustness": {},
            "selected_steps": interval(
                [float(record["selected_step"]) for record in records]
            ),
            "initial_validation_task_cost": interval(
                [record["initial_validation_task_cost"] for record in training_records]
            ),
            "selected_validation_task_cost": interval(
                [record["selected_validation_cost"] for record in records]
            ),
        }
        for impulse in records[0]["metrics_by_impulse"]:
            condition_summary["robustness"][impulse] = interval(
                [record["metrics_by_impulse"][impulse]["stable_fraction"] for record in records]
            )
        summary["conditions"][condition] = condition_summary

    full_cost = np.asarray(
        summary["conditions"]["full"]["test_task_cost"]["values"], dtype=np.float64
    )
    stop_cost = np.asarray(
        summary["conditions"]["stop_gradient"]["test_task_cost"]["values"], dtype=np.float64
    )
    full_auc = np.asarray(
        summary["conditions"]["full"]["angle_error_auc_rad_s"]["values"], dtype=np.float64
    )
    stop_auc = np.asarray(
        summary["conditions"]["stop_gradient"]["angle_error_auc_rad_s"]["values"], dtype=np.float64
    )
    summary["paired_reductions"] = {
        "task_cost_percent": interval(list(100.0 * (stop_cost - full_cost) / stop_cost)),
        "angle_auc_percent": interval(list(100.0 * (stop_auc - full_auc) / stop_auc)),
    }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )

    target = {
        "full_cost": 0.372,
        "stop_cost": 825.95,
        "frozen_cost": 2949.63,
        "full_auc": 0.0465,
        "stop_auc": 0.3953,
        "full_peak": 0.0945,
        "full_recovery": 1.0,
        "stop_recovery": 0.0078,
        "no_recurrence_cost": 0.383,
        "full_stability": 1.0,
        "stop_stability": 0.0078,
        "full_recovery_steps": 26.0,
        "no_recurrence_stability": 1.0,
        "no_recurrence_auc": 0.0447,
        "paired_cost_reduction": 99.954,
        "paired_auc_reduction": 88.05,
        "initial_validation_cost": 2964.14,
        "selected_validation_cost": 0.348,
        "input_change_norm": 0.301,
        "recurrent_change_norm": 0.380,
        "readout_change_norm": 0.834,
    }
    c = summary["conditions"]
    lines = [
        "# GLIF3 disturbed-CartPole reproduction results",
        "",
        f"Five training seeds: {seeds}. Each test point uses 128 held-out episodes.",
        "",
        "| Metric | Manuscript | Reproduction median [IQR] |",
        "|---|---:|---:|",
    ]
    rows = [
        ("Full test task cost", target["full_cost"], c["full"]["test_task_cost"]),
        ("Stop-gradient test task cost", target["stop_cost"], c["stop_gradient"]["test_task_cost"]),
        ("Frozen test task cost", target["frozen_cost"], c["frozen"]["test_task_cost"]),
        ("Full angle AUC (rad s)", target["full_auc"], c["full"]["angle_error_auc_rad_s"]),
        ("Stop-gradient angle AUC (rad s)", target["stop_auc"], c["stop_gradient"]["angle_error_auc_rad_s"]),
        ("Full peak angle (rad)", target["full_peak"], c["full"]["peak_post_perturbation_angle_rad"]),
        ("Full recovery fraction", target["full_recovery"], c["full"]["recovery_fraction"]),
        ("Full median recovery time (steps)", target["full_recovery_steps"], c["full"]["median_recovery_steps"]),
        ("Stop-gradient recovery fraction", target["stop_recovery"], c["stop_gradient"]["recovery_fraction"]),
        ("Full nominal stable fraction", target["full_stability"], c["full"]["stable_fraction"]),
        ("Stop-gradient nominal stable fraction", target["stop_stability"], c["stop_gradient"]["stable_fraction"]),
        ("No-recurrence test task cost", target["no_recurrence_cost"], c["no_recurrence"]["test_task_cost"]),
        ("No-recurrence angle AUC (rad s)", target["no_recurrence_auc"], c["no_recurrence"]["angle_error_auc_rad_s"]),
        ("No-recurrence nominal stable fraction", target["no_recurrence_stability"], c["no_recurrence"]["stable_fraction"]),
        ("Full initial validation task cost", target["initial_validation_cost"], c["full"]["initial_validation_task_cost"]),
        ("Full selected validation task cost", target["selected_validation_cost"], c["full"]["selected_validation_task_cost"]),
        ("Paired task-cost reduction (%)", target["paired_cost_reduction"], summary["paired_reductions"]["task_cost_percent"]),
        ("Paired angle-AUC reduction (%)", target["paired_auc_reduction"], summary["paired_reductions"]["angle_auc_percent"]),
        ("Full input-weight change norm", target["input_change_norm"], c["full"]["parameter_change_norms"]["input"]),
        ("Full recurrent-weight change norm", target["recurrent_change_norm"], c["full"]["parameter_change_norms"]["recurrent"]),
        ("Full readout-weight change norm", target["readout_change_norm"], c["full"]["parameter_change_norms"]["readout"]),
    ]
    for label, expected, observed in rows:
        lines.append(
            f"| {label} | {expected:.6g} | {observed['median']:.6g} "
            f"[{observed['q25']:.6g}, {observed['q75']:.6g}] |"
        )
    lines.extend(
        [
            "",
            "Readout-only and stop-gradient conditions use the same forward trajectory and trainable readout.",
            "",
            "## Robustness (median stable fraction)",
            "",
            "| Impulse (N s) | Frozen | Readout | Stop-grad | No recurrence | Full |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for impulse in ("0.00", "0.12", "0.24", "0.36", "0.48"):
        values = [c[name]["robustness"][impulse]["median"] for name in DISPLAY_ORDER]
        lines.append(
            f"| {float(impulse):.2f} | " + " | ".join(f"{100.0 * value:.1f}%" for value in values) + " |"
        )
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, sort_keys=True, allow_nan=True))


if __name__ == "__main__":
    main()
