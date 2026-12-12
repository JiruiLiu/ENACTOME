"""Run all seeds, evaluate, and summarize numerical results."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from enactome.experiments.cartpole.model import CONDITIONS, ExperimentConfig


from enactome.paths import PACKAGE_ROOT, OUTPUTS
HERE = PACKAGE_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "cartpole")
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--conditions", type=str, default=",".join(CONDITIONS))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def run_directory(root: Path, condition: str, seed: int) -> Path:
    return root / "runs" / condition / f"seed_{seed}"


def launch_jobs(jobs: list[dict], gpus: list[str], phase: str) -> None:
    pending = deque(jobs)
    available = deque(gpus)
    running: dict[int, dict] = {}
    failures: list[str] = []
    while pending or running:
        while pending and available:
            job = pending.popleft()
            gpu = available.popleft()
            log_path = Path(job["log"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("w")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            env["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(
                job["command"],
                cwd=HERE,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            running[process.pid] = {
                "process": process,
                "gpu": gpu,
                "handle": handle,
                "name": job["name"],
                "log": str(log_path),
                "start": time.time(),
            }
            print(f"[{phase}] start {job['name']} on GPU {gpu}", flush=True)
        time.sleep(0.5)
        for pid, item in list(running.items()):
            return_code = item["process"].poll()
            if return_code is None:
                continue
            item["handle"].close()
            available.append(item["gpu"])
            elapsed = time.time() - item["start"]
            print(
                f"[{phase}] done {item['name']} rc={return_code} elapsed={elapsed:.1f}s",
                flush=True,
            )
            if return_code != 0:
                failures.append(f"{item['name']} (see {item['log']})")
            del running[pid]
        if failures:
            for item in running.values():
                item["process"].terminate()
            raise RuntimeError(f"{phase} failures: {failures}")


def main() -> None:
    args = parse_args()
    root = args.output_root.resolve()
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    conditions = [value.strip() for value in args.conditions.split(",") if value.strip()]
    unknown = sorted(set(conditions) - set(CONDITIONS))
    if unknown:
        raise ValueError(f"unknown conditions: {unknown}")
    if not gpus:
        raise ValueError("at least one GPU is required")
    if args.force and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    config = ExperimentConfig()
    config.to_json(config_path)
    manifest = {
        "root": str(root),
        "gpus": gpus,
        "seeds": seeds,
        "conditions": conditions,
        "config": config.__dict__,
        "python": sys.executable,
        "started_at_unix_s": time.time(),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    if not args.skip_training:
        jobs = []
        for condition in conditions:
            for seed in seeds:
                directory = run_directory(root, condition, seed)
                if (directory / "checkpoint_best.npz").exists():
                    print(f"[train] skip existing {condition}/seed_{seed}", flush=True)
                    continue
                jobs.append(
                    {
                        "name": f"{condition}/seed_{seed}",
                        "log": directory / "train.log",
                        "command": [
                            sys.executable,
                            "-m", "enactome.experiments.cartpole.train",
                            "--condition",
                            condition,
                            "--seed",
                            str(seed),
                            "--output-dir",
                            str(directory),
                            "--config",
                            str(config_path),
                        ],
                    }
                )
        launch_jobs(jobs, gpus, "train")

    if not args.skip_evaluation:
        jobs = []
        for condition in conditions:
            for seed in seeds:
                directory = run_directory(root, condition, seed)
                if (directory / "evaluation_metrics.json").exists():
                    print(f"[eval] skip existing {condition}/seed_{seed}", flush=True)
                    continue
                jobs.append(
                    {
                        "name": f"{condition}/seed_{seed}",
                        "log": directory / "evaluate.log",
                        "command": [
                            sys.executable,
                            "-m", "enactome.experiments.cartpole.evaluate",
                            "--run-dir",
                            str(directory),
                        ],
                    }
                )
        launch_jobs(jobs, gpus, "eval")

    seed_arg = ",".join(str(seed) for seed in seeds)
    subprocess.check_call(
        [sys.executable, "-m", "enactome.experiments.cartpole.summarize", "--root", str(root), "--seeds", seed_arg],
        cwd=HERE,
    )
    manifest["completed_at_unix_s"] = time.time()
    manifest["elapsed_s"] = manifest["completed_at_unix_s"] - manifest["started_at_unix_s"]
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"reproduction complete: {root}", flush=True)


if __name__ == "__main__":
    main()
