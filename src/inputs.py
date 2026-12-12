"""Spike input loading, event quantization, and window batching utilities."""

from __future__ import annotations

from enactome.precision import FLOAT_DTYPE

import concurrent.futures
import functools
import hashlib
import json
import os
import time
from zipfile import BadZipFile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

from enactome.core import (
    NetworkBundle,
    ScheduleStep,
    WindowBatch,
    auto_input_precompute_workers,
)

import jax.numpy as jnp
from enactome.sonata import file_meta, load_processed_cache, resolve_manifest_value


def resolve_spike_inputs(config_path: Path) -> Dict[str, Path]:
    config_file = Path(config_path).expanduser().resolve()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    manifest = dict(config.get("manifest", {}))
    out: Dict[str, Path] = {}
    for input_name, input_cfg in config.get("inputs", {}).items():
        if str(input_cfg.get("input_type", "")).lower() != "spikes":
            continue
        input_file = input_cfg.get("input_file")
        if not input_file:
            continue
        population = str(input_cfg.get("node_set") or input_name)
        if not input_cfg.get("node_set") and population.endswith("_spikes"):
            population = population[: -len("_spikes")]
        resolved = resolve_manifest_value(str(input_file), manifest, config_file.parent)
        path = Path(resolved).expanduser()
        out[population] = path if path.is_absolute() else (config_file.parent / path).resolve()
    return out


def resolve_spike_population_name(spike_file: Path, population: str) -> str:
    requested = str(population)
    with h5py.File(spike_file, "r") as f:
        if "spikes" not in f:
            raise KeyError(f"{spike_file} does not contain a /spikes group.")
        available = list(f["spikes"].keys())
        if requested in f["spikes"]:
            return requested
        if len(available) == 1:
            return str(available[0])
    raise KeyError(
        f"{spike_file} does not contain /spikes/{requested}; available populations are {available}."
    )


def _spike_cache_prefix(spike_file: Path, cache_dir: Optional[Path]) -> Path:
    if cache_dir is None:
        return Path(spike_file)
    directory = Path(cache_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(Path(spike_file).resolve()).encode()).hexdigest()[:16]
    return directory / (digest + "_" + Path(spike_file).name)


def hdf5_node_index_cache_path(spike_file: Path, population: str, cache_dir: Optional[Path] = None) -> Path:
    safe_pop = str(population).replace("/", "_")
    prefix = _spike_cache_prefix(spike_file, cache_dir)
    return prefix.with_suffix(prefix.suffix + f".{safe_pop}.node_index.npz")


def hdf5_timestamps_cache_paths(spike_file: Path, population: str, cache_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    spike_file = _spike_cache_prefix(spike_file, cache_dir)
    safe_pop = str(population).replace("/", "_")
    data_path = spike_file.with_suffix(spike_file.suffix + f".{safe_pop}.timestamps.float64.npy")
    metadata_path = spike_file.with_suffix(spike_file.suffix + f".{safe_pop}.timestamps.float64.json")
    return data_path, metadata_path


def load_timestamps(
    spike_file: Path,
    population: str = "lgn",
    *,
    chunk_size: int = 5_000_000,
    cache_dir: Optional[Path] = None,
) -> np.ndarray:
    spike_file = Path(spike_file).expanduser().resolve()
    population = resolve_spike_population_name(spike_file, population)
    return _load_resolved_timestamps(spike_file, population, chunk_size=chunk_size, cache_dir=cache_dir)


def _load_resolved_timestamps(
    spike_file: Path, population: str, *, chunk_size: int = 5_000_000,
    cache_dir: Optional[Path] = None,
) -> np.ndarray:
    data_path, metadata_path = hdf5_timestamps_cache_paths(spike_file, population, cache_dir)
    stat = spike_file.stat()
    expected_meta = {
        "source_file": str(spike_file),
        "source_size": int(stat.st_size),
        "source_mtime_ns": int(stat.st_mtime_ns),
        "population": str(population),
        "dtype": "float64",
    }
    if data_path.exists() and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata == expected_meta:
                return np.load(data_path, mmap_mode="r")
        except (OSError, ValueError, EOFError, BadZipFile):
            pass

    tmp_data_path = data_path.with_suffix(data_path.suffix + f".{os.getpid()}.tmp")
    tmp_metadata_path = metadata_path.with_suffix(metadata_path.suffix + f".{os.getpid()}.tmp")
    t0 = time.perf_counter()
    with h5py.File(spike_file, "r") as f:
        timestamps = f[f"spikes/{population}/timestamps"]
        n_items = int(timestamps.shape[0])
        print(
            f"Building HDF5 timestamp mmap cache: population={population} "
            f"items={n_items} path={data_path.name}",
            flush=True,
        )
        mm = np.lib.format.open_memmap(
            tmp_data_path,
            mode="w+",
            dtype=np.float64,
            shape=(n_items,),
        )
        for offset in range(0, n_items, int(chunk_size)):
            end = min(n_items, offset + int(chunk_size))
            mm[offset:end] = np.asarray(timestamps[offset:end], dtype=np.float64)
        mm.flush()
        del mm
    tmp_metadata_path.write_text(json.dumps(expected_meta, indent=2, ensure_ascii=True), encoding="utf-8")
    os.replace(tmp_data_path, data_path)
    os.replace(tmp_metadata_path, metadata_path)
    size_gb = float(data_path.stat().st_size) / (1024.0 ** 3)
    print(
        f"Built HDF5 timestamp mmap cache: population={population} "
        f"items={n_items} file_gb={size_gb:.2f} sec={time.perf_counter() - t0:.1f} "
        f"path={data_path.name}",
        flush=True,
    )
    return np.load(data_path, mmap_mode="r")


def load_or_build_hdf5_node_index(
    spike_file: Path,
    population: str = "lgn",
    cache_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    spike_file = Path(spike_file).expanduser().resolve()
    population = resolve_spike_population_name(spike_file, population)
    return _load_resolved_node_index(spike_file, population, cache_dir)


def _load_resolved_node_index(
    spike_file: Path, population: str, cache_dir: Optional[Path],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache_path = hdf5_node_index_cache_path(spike_file, population, cache_dir)
    stat = spike_file.stat()
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as payload:
                if (
                    int(payload["file_size"][0]) == int(stat.st_size)
                    and int(payload["file_mtime_ns"][0]) == int(stat.st_mtime_ns)
                ):
                    return payload["node_ids"], payload["starts"], payload["ends"]
        except (OSError, ValueError, EOFError, KeyError, IndexError, TypeError, BadZipFile):
            pass

    node_values: List[int] = []
    starts: List[int] = []
    ends: List[int] = []
    with h5py.File(spike_file, "r") as f:
        node_ds = f[f"spikes/{population}/node_ids"]
        n_items = int(node_ds.shape[0])
        try:
            arr = np.asarray(node_ds[:], dtype=np.int64)
            if arr.size:
                changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1
                segment_starts = np.concatenate(
                    [np.asarray([0], dtype=np.int64), changes.astype(np.int64)]
                )
                segment_ends = np.concatenate(
                    [changes.astype(np.int64), np.asarray([arr.size], dtype=np.int64)]
                )
                node_values = arr[segment_starts].astype(np.int64, copy=False).tolist()
                starts = segment_starts.astype(np.int64, copy=False).tolist()
                ends = segment_ends.astype(np.int64, copy=False).tolist()
        except MemoryError:
            current_node = None
            current_start = 0
            current_end = 0
            chunk_size = 5_000_000
            for offset in range(0, n_items, chunk_size):
                arr = np.asarray(node_ds[offset : min(offset + chunk_size, n_items)], dtype=np.int64)
                if arr.size == 0:
                    continue
                changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1
                segment_starts = np.concatenate([np.asarray([0], dtype=np.int64), changes.astype(np.int64)])
                segment_ends = np.concatenate([changes.astype(np.int64), np.asarray([arr.size], dtype=np.int64)])
                for local_start, local_end in zip(segment_starts, segment_ends):
                    node_id = int(arr[int(local_start)])
                    abs_start = int(offset + int(local_start))
                    abs_end = int(offset + int(local_end))
                    if current_node is None:
                        current_node = node_id
                        current_start = abs_start
                        current_end = abs_end
                    elif node_id == current_node:
                        current_end = abs_end
                    else:
                        node_values.append(int(current_node))
                        starts.append(int(current_start))
                        ends.append(int(current_end))
                        current_node = node_id
                        current_start = abs_start
                        current_end = abs_end
            if current_node is not None:
                node_values.append(int(current_node))
                starts.append(int(current_start))
                ends.append(int(current_end))

    node_ids = np.asarray(node_values, dtype=np.int64)
    starts_arr = np.asarray(starts, dtype=np.int64)
    ends_arr = np.asarray(ends, dtype=np.int64)
    np.savez_compressed(
        cache_path,
        node_ids=node_ids,
        starts=starts_arr,
        ends=ends_arr,
        file_size=np.asarray([int(stat.st_size)], dtype=np.int64),
        file_mtime_ns=np.asarray([int(stat.st_mtime_ns)], dtype=np.int64),
    )
    return node_ids, starts_arr, ends_arr


def build_spike_cache(
    spike_file: Path,
    virtual_ids: Sequence[int],
    *,
    population: str,
    virtual_id_to_node_id: Dict[int, int],
    full_read_fraction: float = 0.25,
    coalesce_gap: int = 1024,
    index_cache_dir: Optional[Path] = None,
) -> Dict[int, np.ndarray]:
    spike_file = Path(spike_file).expanduser().resolve()
    population = resolve_spike_population_name(spike_file, population)
    node_ids, starts, ends = _load_resolved_node_index(spike_file, population, index_cache_dir)
    node_to_span = {int(node_id): (int(start), int(end)) for node_id, start, end in zip(node_ids, starts, ends)}
    cache: Dict[int, np.ndarray] = {
        int(virtual_id): np.empty((0,), dtype=np.float64)
        for virtual_id in virtual_ids
    }
    span_records: List[Tuple[int, int, int]] = []
    seen_virtual_ids = set()
    for virtual_id in virtual_ids:
        virtual_id = int(virtual_id)
        if virtual_id in seen_virtual_ids:
            continue
        seen_virtual_ids.add(virtual_id)
        node_id = virtual_id_to_node_id.get(virtual_id)
        if node_id is None:
            continue
        span = node_to_span.get(node_id)
        if span is None:
            continue
        start, end = span
        if int(end) > int(start):
            span_records.append((int(start), int(end), virtual_id))
    if not span_records:
        return cache

    span_records.sort(key=lambda row: (row[0], row[1]))
    total_needed = int(sum(end - start for start, end, _ in span_records))
    with h5py.File(spike_file, "r") as f:
        timestamps = f[f"spikes/{population}/timestamps"]
        dataset_len = int(timestamps.shape[0])
    if dataset_len > 0 and float(total_needed) >= float(full_read_fraction) * float(dataset_len):
        all_timestamps = _load_resolved_timestamps(spike_file, population, cache_dir=index_cache_dir)
        for start, end, virtual_id in span_records:
            cache[int(virtual_id)] = all_timestamps[start:end]
        return cache

    with h5py.File(spike_file, "r") as f:
        timestamps = f[f"spikes/{population}/timestamps"]
        group_start, group_end = span_records[0][0], span_records[0][1]
        group_records: List[Tuple[int, int, int]] = []

        def flush_group() -> None:
            if not group_records:
                return
            block = np.asarray(timestamps[group_start:group_end], dtype=np.float64)
            for start, end, virtual_id in group_records:
                cache[int(virtual_id)] = block[start - group_start : end - group_start]

        for start, end, virtual_id in span_records:
            if group_records and int(start) > int(group_end) + int(coalesce_gap):
                flush_group()
                group_records = []
                group_start, group_end = int(start), int(end)
            else:
                group_end = max(int(group_end), int(end))
            group_records.append((int(start), int(end), int(virtual_id)))
        flush_group()
    return cache


def load_events(
    spike_cache: Dict[int, np.ndarray],
    virtual_ids: Sequence[int],
    start_sec: float,
    duration_sec: float,
    column_lookup: Dict[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    start_ms = float(start_sec) * 1000.0
    end_ms = (float(start_sec) + float(duration_sec)) * 1000.0
    idx_chunks = []
    time_chunks = []
    for vid in virtual_ids:
        spike_times = spike_cache.get(int(vid))
        if spike_times is None or spike_times.size == 0:
            continue
        left = np.searchsorted(spike_times, start_ms, side="left")
        right = np.searchsorted(spike_times, end_ms, side="left")
        if right <= left:
            continue
        times = spike_times[left:right] - start_ms
        idx_chunks.append(np.full(times.shape[0], int(column_lookup[int(vid)]), dtype=np.int32))
        time_chunks.append(times)
    if not idx_chunks:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=FLOAT_DTYPE),
        )
    times = np.concatenate(time_chunks)
    return np.concatenate(idx_chunks), times, np.ones(times.shape[0], dtype=FLOAT_DTYPE)


def event_steps(times_ms: np.ndarray, dt_ms: float, total_steps: int) -> np.ndarray:
    times = np.asarray(times_ms, dtype=np.float64)
    if times.size == 0:
        return np.empty((0,), dtype=np.int32)
    steps = np.floor(times / dt_ms).astype(np.int64)
    time_trunc = steps.astype(np.float64) * dt_ms
    steps = np.where(time_trunc < times, steps + 1, steps)
    return np.clip(steps, 0, max(int(total_steps), 0)).astype(np.int32)


def event_rows(
    times_ms: np.ndarray,
    dt_ms: float,
    total_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert NEST/BMTK spike timestamps to internal virtual update rows."""
    times = np.asarray(times_ms, dtype=np.float64)
    if times.size == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=bool)
    stamp_steps = np.floor(times / dt_ms).astype(np.int64)
    time_trunc = stamp_steps.astype(np.float64) * dt_ms
    stamp_steps = np.where(time_trunc < times, stamp_steps + 1, stamp_steps)
    rows = stamp_steps - 1
    valid = (rows >= 0) & (rows <= max(int(total_steps), 0))
    return rows[valid].astype(np.int32), valid


def add_events_to_dense_input(
    dense: np.ndarray,
    indices: np.ndarray,
    times_ms: np.ndarray,
    weights: np.ndarray,
    *,
    total_steps: int,
    dt_ms: float,
) -> None:
    if weights.size == 0:
        return
    rows, valid = event_rows(times_ms, dt_ms=dt_ms, total_steps=total_steps)
    if rows.size == 0:
        return
    np.add.at(
        dense,
        (rows.astype(np.intp), np.asarray(indices, dtype=np.intp)[valid]),
        np.asarray(weights, dtype=FLOAT_DTYPE)[valid],
    )


def _concat_sparse_event_chunks(
    chunks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not chunks:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=FLOAT_DTYPE),
        )
    rows = np.concatenate([part[0] for part in chunks], axis=0)
    indices = np.concatenate([part[1] for part in chunks], axis=0)
    weights = np.concatenate([part[2] for part in chunks], axis=0)
    return rows, indices, weights


def build_window_events(
    spike_cache: Dict[int, np.ndarray],
    sparse_virtual_ids: Sequence[int],
    column_lookup: Dict[int, int],
    step: ScheduleStep,
    *,
    total_steps: int,
    dt_ms: float,
    background_spike_cache: Optional[Dict[int, np.ndarray]] = None,
    background_virtual_ids: Sequence[int] = (),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    interval_duration = float(step.duration_sec) + 0.08
    chunks: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    actual_count = 0

    def append_interval_events(
        indices: np.ndarray,
        times_ms: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        nonlocal actual_count
        if weights.size == 0:
            return
        rows, valid = event_rows(
            times_ms,
            dt_ms=dt_ms,
            total_steps=total_steps,
        )
        if rows.size == 0:
            return
        valid_weights = np.asarray(weights, dtype=FLOAT_DTYPE)[valid]
        actual_count += int(np.count_nonzero(valid_weights != 0.0))
        chunks.append(
            (
                rows.astype(np.int32, copy=False),
                np.asarray(indices, dtype=np.int32)[valid],
                valid_weights,
            )
        )

    indices, times_ms, weights = load_events(
        spike_cache,
        sparse_virtual_ids,
        start_sec=float(step.start_sec),
        duration_sec=interval_duration,
        column_lookup=column_lookup,
    )
    append_interval_events(indices, times_ms, weights)

    if background_spike_cache is not None and background_virtual_ids:
        bkg_indices, bkg_times_ms, bkg_weights = load_events(
            background_spike_cache,
            background_virtual_ids,
            start_sec=float(step.start_sec),
            duration_sec=interval_duration,
            column_lookup=column_lookup,
        )
        append_interval_events(bkg_indices, bkg_times_ms, bkg_weights)

    return (*_concat_sparse_event_chunks(chunks), int(actual_count))


@dataclass
class PrecomputedWindowInputs:
    format: str
    window_offsets: np.ndarray
    event_rows: np.ndarray
    event_indices: np.ndarray
    event_weights: np.ndarray
    total_steps: int
    num_virtual_sources: int
    max_events_per_step: int
    nonempty_rows: int
    precompute_workers: int
    compressed: bool
    index_by_tag: Dict[str, int]
    counts_by_tag: Dict[str, int]
    cache_key: str
    data_path: Path
    metadata_path: Path
    precompute_sec: float
    reused: bool


def unique_steps_from_groups(groups: Sequence[Sequence[ScheduleStep]]) -> List[ScheduleStep]:
    out: List[ScheduleStep] = []
    seen = set()
    for group in groups:
        for step in group:
            if step.tag in seen:
                continue
            seen.add(step.tag)
            out.append(step)
    return out


def _schedule_steps_digest(steps: Sequence[ScheduleStep]) -> str:
    encoded = json.dumps(
        [[step.tag, float(step.start_sec), float(step.duration_sec)] for step in steps],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def window_input_cache_payload(
    *,
    spike_file: Path,
    spike_input_files_by_population: Optional[Dict[str, Path]] = None,
    steps: Sequence[ScheduleStep],
    total_steps: int,
    num_virtual_sources: int,
    dt_ms: float,
    sparse_virtual_ids: Sequence[int],
    background_virtual_ids: Sequence[int],
    compressed: bool,
) -> Dict[str, Any]:
    stat = Path(spike_file).stat()
    spike_input_files_by_population = spike_input_files_by_population or {"lgn": Path(spike_file)}
    return {
        "version": 5,
        "format": "sparse_events_v1",
        "compressed": bool(compressed),
        "spike_file": str(Path(spike_file).expanduser().resolve()),
        "spike_file_size": int(stat.st_size),
        "spike_file_mtime_ns": int(stat.st_mtime_ns),
        "spike_files_by_population": {
            str(pop): file_meta(Path(path))
            for pop, path in sorted(spike_input_files_by_population.items())
        },
        "steps_sha1": _schedule_steps_digest(steps),
        "num_steps": int(len(steps)),
        "total_steps": int(total_steps),
        "num_virtual_sources": int(num_virtual_sources),
        "dt_ms": float(dt_ms),
        "sparse_virtual_ids_sha1": hashlib.sha1(
            np.asarray(sparse_virtual_ids, dtype=np.int64).tobytes()
        ).hexdigest(),
        "background_virtual_ids_sha1": hashlib.sha1(
            np.asarray(background_virtual_ids, dtype=np.int64).tobytes()
        ).hexdigest(),
    }


def window_input_cache_key(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def _load_window_cache(
    *,
    data_path: Path,
    metadata_path: Path,
    payload: Dict[str, Any],
    key: str,
    precompute_sec: float,
    reused: bool,
) -> PrecomputedWindowInputs:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("payload") != payload:
        raise ValueError("window-input cache payload mismatch")
    with np.load(data_path, allow_pickle=False) as arrays:
        return PrecomputedWindowInputs(
            format=str(metadata.get("format", "sparse_events_v1")),
            window_offsets=np.asarray(arrays["window_offsets"], dtype=np.int64),
            event_rows=np.asarray(arrays["event_rows"], dtype=np.int32),
            event_indices=np.asarray(arrays["event_indices"], dtype=np.int32),
            event_weights=np.asarray(arrays["event_weights"], dtype=FLOAT_DTYPE),
            total_steps=int(metadata["total_steps"]),
            num_virtual_sources=int(metadata["num_virtual_sources"]),
            max_events_per_step=int(metadata.get("max_events_per_step", 1)),
            nonempty_rows=int(metadata.get("nonempty_rows", 0)),
            precompute_workers=int(metadata.get("precompute_workers", 1)),
            compressed=bool(metadata.get("compressed", True)),
            index_by_tag={str(k): int(v) for k, v in metadata["index_by_tag"].items()},
            counts_by_tag={str(k): int(v) for k, v in metadata["counts_by_tag"].items()},
            cache_key=key,
            data_path=data_path,
            metadata_path=metadata_path,
            precompute_sec=float(precompute_sec),
            reused=bool(reused),
        )


def prepare_window_inputs(
    *,
    cache_dir: Path,
    spike_file: Path,
    spike_input_files_by_population: Optional[Dict[str, Path]] = None,
    spike_cache: Dict[int, np.ndarray],
    sparse_virtual_ids: Sequence[int],
    column_lookup: Dict[int, int],
    steps: Sequence[ScheduleStep],
    total_steps: int,
    num_virtual_sources: int,
    dt_ms: float,
    background_spike_cache: Optional[Dict[int, np.ndarray]],
    background_virtual_ids: Sequence[int],
    workers: int,
    compressed: bool,
) -> PrecomputedWindowInputs:
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = window_input_cache_payload(
        spike_file=spike_file,
        spike_input_files_by_population=spike_input_files_by_population,
        steps=steps,
        total_steps=total_steps,
        num_virtual_sources=num_virtual_sources,
        dt_ms=dt_ms,
        sparse_virtual_ids=sparse_virtual_ids,
        background_virtual_ids=background_virtual_ids,
        compressed=bool(compressed),
    )
    key = window_input_cache_key(payload)
    data_path = cache_dir / f"window_sparse_inputs_{key}.npz"
    metadata_path = cache_dir / f"window_sparse_inputs_{key}.json"
    t0 = time.perf_counter()
    if data_path.exists() and metadata_path.exists():
        try:
            return _load_window_cache(
                data_path=data_path,
                metadata_path=metadata_path,
                payload=payload,
                key=key,
                precompute_sec=time.perf_counter() - t0,
                reused=True,
            )
        except (OSError, ValueError, EOFError, KeyError, IndexError, TypeError, BadZipFile):
            for stale_path in (data_path, metadata_path):
                try:
                    stale_path.unlink(missing_ok=True)
                except OSError:
                    pass

    tmp_data_path = cache_dir / f"window_sparse_inputs_{key}.{os.getpid()}.tmp.npz"
    tmp_metadata_path = cache_dir / f"window_sparse_inputs_{key}.{os.getpid()}.tmp.json"
    index_by_tag: Dict[str, int] = {}
    counts_by_tag: Dict[str, int] = {}
    offsets = [0]
    row_chunks: List[np.ndarray] = []
    index_chunks: List[np.ndarray] = []
    weight_chunks: List[np.ndarray] = []
    max_events_per_step = 0
    nonempty_rows = 0
    worker_count = auto_input_precompute_workers(len(steps), int(workers))

    def build_one(item: Tuple[int, ScheduleStep]) -> Tuple[int, ScheduleStep, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
        idx, step = item
        rows, indices, weights, actual_count = build_window_events(
            spike_cache,
            sparse_virtual_ids,
            column_lookup,
            step,
            total_steps=total_steps,
            dt_ms=dt_ms,
            background_spike_cache=background_spike_cache,
            background_virtual_ids=background_virtual_ids,
        )
        if rows.size:
            counts = np.bincount(rows.astype(np.intp), minlength=int(total_steps) + 1)
            local_max = int(counts.max(initial=0))
            local_nonempty = int(np.count_nonzero(counts))
        else:
            local_max = 0
            local_nonempty = 0
        return idx, step, rows, indices, weights, int(actual_count), local_max, local_nonempty

    build_iter = enumerate(steps)
    if worker_count > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            built_rows = list(executor.map(build_one, build_iter))
    else:
        built_rows = [build_one(item) for item in build_iter]

    for idx, step, rows, indices, weights, actual_count, local_max, local_nonempty in sorted(
        built_rows,
        key=lambda item: item[0],
    ):
        row_chunks.append(rows)
        index_chunks.append(indices)
        weight_chunks.append(weights)
        offsets.append(int(offsets[-1]) + int(rows.size))
        index_by_tag[str(step.tag)] = int(idx)
        counts_by_tag[str(step.tag)] = int(actual_count)
        max_events_per_step = max(max_events_per_step, int(local_max))
        nonempty_rows += int(local_nonempty)
    event_rows, event_indices, event_weights = _concat_sparse_event_chunks(
        list(zip(row_chunks, index_chunks, weight_chunks))
    )
    window_offsets = np.asarray(offsets, dtype=np.int64)
    save_npz = np.savez_compressed if bool(compressed) else np.savez
    save_npz(
        tmp_data_path,
        window_offsets=window_offsets,
        event_rows=event_rows,
        event_indices=event_indices,
        event_weights=event_weights,
    )
    metadata = {
        "format": "sparse_events_v1",
        "compressed": bool(compressed),
        "payload": payload,
        "cache_key": key,
        "data_path": str(data_path),
        "index_by_tag": index_by_tag,
        "counts_by_tag": counts_by_tag,
        "total_steps": int(total_steps),
        "num_virtual_sources": int(num_virtual_sources),
        "num_events": int(event_rows.size),
        "max_events_per_step": int(max_events_per_step),
        "nonempty_rows": int(nonempty_rows),
        "precompute_workers": int(worker_count),
    }
    tmp_metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")
    os.replace(tmp_data_path, data_path)
    os.replace(tmp_metadata_path, metadata_path)
    built = _load_window_cache(
        data_path=data_path,
        metadata_path=metadata_path,
        payload=payload,
        key=key,
        precompute_sec=time.perf_counter() - t0,
        reused=False,
    )
    size_mb = float(data_path.stat().st_size) / (1024.0 * 1024.0)
    print(
        f"Built sparse window-input cache: windows={len(steps)} events={int(event_rows.size)} "
        f"max_events_per_step={int(max_events_per_step)} workers={int(worker_count)} "
        f"compressed={bool(compressed)} file_mb={size_mb:.1f} sec={built.precompute_sec:.1f} "
        f"path={data_path.name}"
    )
    return built


def compact_events_by_row(
    rows: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.asarray(rows, dtype=np.int32)
    indices = np.asarray(indices, dtype=np.int32)
    weights = np.asarray(weights, dtype=FLOAT_DTYPE)
    if rows.size == 0:
        return rows, indices, weights
    order = np.lexsort((indices, rows))
    rows = rows[order]
    indices = indices[order]
    weights = weights[order]
    starts = np.r_[0, np.nonzero((rows[1:] != rows[:-1]) | (indices[1:] != indices[:-1]))[0] + 1]
    summed = np.add.reduceat(weights, starts).astype(FLOAT_DTYPE, copy=False)
    out_rows = rows[starts]
    out_indices = indices[starts]
    active = summed > 0.0
    return out_rows[active], out_indices[active], summed[active]


def events_to_table(
    *,
    rows: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    total_steps: int,
    max_events_per_step: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    capacity = max(1, int(max_events_per_step))
    event_indices = np.full((int(total_steps) + 1, capacity), -1, dtype=np.int32)
    event_weights = np.zeros((int(total_steps) + 1, capacity), dtype=FLOAT_DTYPE)
    row_counts = np.zeros((int(total_steps) + 1,), dtype=np.int32)
    rows, indices, weights = compact_events_by_row(rows, indices, weights)
    if rows.size == 0:
        return event_indices, event_weights, row_counts, 0

    valid = (rows >= 0) & (rows <= int(total_steps)) & (indices >= 0)
    rows = rows[valid]
    indices = indices[valid]
    weights = weights[valid]
    if rows.size == 0:
        return event_indices, event_weights, row_counts, 0

    counts = np.bincount(rows.astype(np.intp), minlength=int(total_steps) + 1).astype(np.int32, copy=False)
    row_counts[:] = counts[: int(total_steps) + 1]
    overflow_rows = int(np.count_nonzero(row_counts > capacity))
    starts = np.r_[0, np.cumsum(counts[:-1], dtype=np.int64)]
    nonempty = np.nonzero(counts > 0)[0]
    for row in nonempty:
        count = int(counts[row])
        take = min(count, capacity)
        start = int(starts[row])
        end = start + take
        event_indices[int(row), :take] = indices[start:end]
        event_weights[int(row), :take] = weights[start:end]
    return event_indices, event_weights, row_counts, overflow_rows


def build_window_batch(
    chunks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    *,
    total_steps: int,
    max_events_per_step: int,
) -> Tuple[WindowBatch, List[int], Dict[str, Any]]:
    batch_size = int(len(chunks))
    capacity = max(1, int(max_events_per_step))
    event_indices = np.full(
        (batch_size, int(total_steps) + 1, capacity),
        -1,
        dtype=np.int32,
    )
    event_weights = np.zeros(
        (batch_size, int(total_steps) + 1, capacity),
        dtype=FLOAT_DTYPE,
    )
    row_counts = np.zeros((batch_size, int(total_steps) + 1), dtype=np.int32)
    counts: List[int] = []
    overflow_rows = 0
    max_observed = 0
    for batch_idx, (rows, indices, weights, actual_count) in enumerate(chunks):
        table_indices, table_weights, table_counts, table_overflow = events_to_table(
            rows=rows,
            indices=indices,
            weights=weights,
            total_steps=int(total_steps),
            max_events_per_step=capacity,
        )
        event_indices[batch_idx] = table_indices
        event_weights[batch_idx] = table_weights
        row_counts[batch_idx] = table_counts
        counts.append(int(actual_count))
        overflow_rows += int(table_overflow)
        if table_counts.size:
            max_observed = max(max_observed, int(table_counts.max()))
    batch = WindowBatch(
        event_indices=jnp.asarray(event_indices, dtype=jnp.int32),
        event_weights=jnp.asarray(event_weights, dtype=FLOAT_DTYPE),
        row_counts=jnp.asarray(row_counts, dtype=jnp.int32),
    )
    stats = {
        "input_max_events_per_step": int(capacity),
        "sparse_input_observed_max_events_per_step": int(max_observed),
        "sparse_input_row_overflow_count": int(overflow_rows),
    }
    return batch, counts, stats


def build_window_batch_precomputed(
    precomputed: PrecomputedWindowInputs,
    steps: Sequence[ScheduleStep],
    *,
    max_events_per_step: int,
) -> Tuple[WindowBatch, List[int], Dict[str, Any]]:
    chunks = []
    for step in steps:
        window_idx = int(precomputed.index_by_tag[str(step.tag)])
        start = int(precomputed.window_offsets[window_idx])
        end = int(precomputed.window_offsets[window_idx + 1])
        chunks.append(
            (
                precomputed.event_rows[start:end],
                precomputed.event_indices[start:end],
                precomputed.event_weights[start:end],
                int(precomputed.counts_by_tag[str(step.tag)]),
            )
        )
    return build_window_batch(
        chunks,
        total_steps=int(precomputed.total_steps),
        max_events_per_step=int(max_events_per_step),
    )


@functools.lru_cache(maxsize=None)
def resolve_virtual_maps(config_path: Path) -> Dict[str, Dict[int, int]]:
    """Map pure virtual internal IDs back to population-local SONATA node IDs."""
    from enactome.sonata import resolve_sonata_model_paths, read_virtual_internal_ids, read_sonata_nodes
    paths = resolve_sonata_model_paths(config_path)
    internal_ids = read_virtual_internal_ids(paths)
    return {
        pop: {int(internal): int(node_id) for internal, node_id in zip(
            internal_ids[pop], read_sonata_nodes(paths.node_files[pop], pop)[0]
        )}
        for pop in paths.virtual_populations
    }


def build_bundle(cache_file: Path, config_path: Path) -> NetworkBundle:
    processed, raw_bundle = load_processed_cache(cache_file)
    all_virtual_ids = [int(v) for v in processed.connectivity.virtual_id_list]
    all_virtual_id_to_col = {int(vid): idx for idx, vid in enumerate(all_virtual_ids)}
    virtual_population_ids = {
        population: sorted(mapping.keys())
        for population, mapping in resolve_virtual_maps(config_path).items()
    }
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    background_populations = config.get("enactome", {}).get("background_populations", [])
    background_virtual_id_set = {
        int(v) for pop in background_populations for v in virtual_population_ids.get(pop, [])
    }
    background_virtual_ids = [vid for vid in all_virtual_ids if int(vid) in background_virtual_id_set]
    sparse_virtual_ids = [vid for vid in all_virtual_ids if int(vid) not in background_virtual_id_set]
    background_virtual_col_indices = np.asarray(
        [all_virtual_id_to_col[int(vid)] for vid in background_virtual_ids],
        dtype=np.int32,
    )
    return NetworkBundle(
        processed_data=processed,
        selected_node_ids=np.asarray(raw_bundle["selected_node_ids"]),
        is_excitatory=np.asarray(raw_bundle["is_excitatory"], dtype=bool),
        excitatory_indices=np.asarray(raw_bundle["excitatory_indices"], dtype=np.int32),
        inhibitory_indices=np.asarray(raw_bundle["inhibitory_indices"], dtype=np.int32),
        layer_labels=np.asarray(raw_bundle["layer_labels"], dtype=object),
        sparse_virtual_ids=sparse_virtual_ids,
        background_virtual_ids=background_virtual_ids,
        background_virtual_col_indices=background_virtual_col_indices,
        all_virtual_ids=all_virtual_ids,
        all_virtual_id_to_col=all_virtual_id_to_col,
    )

