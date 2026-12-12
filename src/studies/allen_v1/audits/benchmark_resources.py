"""Shared, framework-neutral helpers for the Allen V1 benchmark suite."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, TypeVar


T = TypeVar("T")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> Dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(resolved),
    }


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(q)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def distribution(values: Sequence[float]) -> Dict[str, Any]:
    samples = [float(value) for value in values]
    if not samples:
        return {"n": 0}
    return {
        "n": len(samples),
        "values_sec": samples,
        "min_sec": min(samples),
        "median_sec": statistics.median(samples),
        "mean_sec": statistics.fmean(samples),
        "p95_sec": percentile(samples, 0.95),
        "max_sec": max(samples),
    }


def system_metadata() -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pid": os.getpid(),
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).stdout.strip()
        if output:
            metadata["gpus"] = [line.strip() for line in output.splitlines() if line.strip()]
    except Exception:
        metadata["gpus"] = []
    return metadata


def package_versions(names: Iterable[str]) -> Dict[str, Optional[str]]:
    from importlib import metadata

    versions: Dict[str, Optional[str]] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _gpu_process_memory_mb(pid: int) -> Optional[float]:
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).stdout
    except Exception:
        return None
    total = 0.0
    found = False
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2:
            continue
        try:
            if int(fields[0]) == int(pid):
                total += float(fields[1])
                found = True
        except ValueError:
            continue
    return total if found else 0.0


@dataclass
class StageResult:
    name: str
    wall_sec: float
    rss_start_mb: Optional[float]
    rss_peak_mb: Optional[float]
    rss_delta_peak_mb: Optional[float]
    gpu_mem_start_mb: Optional[float]
    gpu_mem_peak_mb: Optional[float]
    gpu_mem_delta_peak_mb: Optional[float]
    samples: int

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class ResourceSampler:
    """Poll process RSS and per-process GPU allocation during one stage."""

    def __init__(self, interval_sec: float = 0.05, gpu_interval_sec: float = 0.5):
        self.interval_sec = max(0.01, float(interval_sec))
        self.gpu_interval_sec = max(self.interval_sec, float(gpu_interval_sec))
        self.pid = os.getpid()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._rss_values_mb: List[float] = []
        self._gpu_values_mb: List[float] = []
        self._last_gpu_sample = 0.0
        try:
            import psutil  # type: ignore

            self._process = psutil.Process(self.pid)
        except Exception:
            self._process = None

    def _sample_once(self, *, force_gpu: bool = False) -> None:
        if self._process is not None:
            try:
                self._rss_values_mb.append(float(self._process.memory_info().rss) / (1024.0**2))
            except Exception:
                pass
        now = time.monotonic()
        if force_gpu or (now - self._last_gpu_sample) >= self.gpu_interval_sec:
            gpu_mb = _gpu_process_memory_mb(self.pid)
            self._last_gpu_sample = now
            if gpu_mb is not None:
                self._gpu_values_mb.append(float(gpu_mb))

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            self._sample_once()

    def start(self) -> None:
        self._sample_once(force_gpu=True)
        self._thread = threading.Thread(target=self._run, name="allenv1-benchmark-monitor", daemon=True)
        self._thread.start()

    def stop(self, name: str, wall_sec: float) -> StageResult:
        self._sample_once(force_gpu=True)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, 2.0 * self.interval_sec))
        rss_start = self._rss_values_mb[0] if self._rss_values_mb else None
        rss_peak = max(self._rss_values_mb) if self._rss_values_mb else None
        gpu_start = self._gpu_values_mb[0] if self._gpu_values_mb else None
        gpu_peak = max(self._gpu_values_mb) if self._gpu_values_mb else None
        return StageResult(
            name=name,
            wall_sec=float(wall_sec),
            rss_start_mb=rss_start,
            rss_peak_mb=rss_peak,
            rss_delta_peak_mb=None if rss_start is None or rss_peak is None else rss_peak - rss_start,
            gpu_mem_start_mb=gpu_start,
            gpu_mem_peak_mb=gpu_peak,
            gpu_mem_delta_peak_mb=None if gpu_start is None or gpu_peak is None else gpu_peak - gpu_start,
            samples=max(len(self._rss_values_mb), len(self._gpu_values_mb)),
        )


def measure_stage(
    name: str,
    function: Callable[[], T],
    *,
    interval_sec: float = 0.05,
) -> tuple[T, Dict[str, Any]]:
    print(f"[benchmark] start {name}", flush=True)
    sampler = ResourceSampler(interval_sec=interval_sec)
    sampler.start()
    started = time.perf_counter()
    try:
        value = function()
    except BaseException:
        wall_sec = time.perf_counter() - started
        sampler.stop(name, wall_sec)
        print(f"[benchmark] failed {name} after {wall_sec:.6f} sec", flush=True)
        raise
    wall_sec = time.perf_counter() - started
    result = sampler.stop(name, wall_sec).to_dict()
    print(f"[benchmark] done {name}: {wall_sec:.6f} sec", flush=True)
    return value, result


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_suffix(resolved.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, resolved)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")


