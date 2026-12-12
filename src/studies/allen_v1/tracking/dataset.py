"""Portable trajectory records for LGN preprocessing and V1 training."""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence
import numpy as np
from enactome.studies.allen_v1.tracking.environment import DotTrajectory, TrackingConfig, TrackingRollout

@dataclass(frozen=True)
class TrackingTrajectoryRecord:
    config: TrackingConfig
    trajectory: DotTrajectory
    expert_rollout: TrackingRollout
    lgn_spike_data: Dict[int, np.ndarray]
    lgn_runtime: Dict[str, object]

def _flatten_spike_data(spike_data: Mapping[int, Sequence[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    node_ids = np.asarray(sorted((int(node_id) for node_id in spike_data)), dtype=np.int64)
    offsets = np.zeros((node_ids.size + 1,), dtype=np.int64)
    chunks = []
    for idx, node_id in enumerate(node_ids):
        values = np.asarray(spike_data[int(node_id)], dtype=np.float64)
        chunks.append(values)
        offsets[idx + 1] = offsets[idx] + values.size
    timestamps = np.concatenate(chunks) if chunks else np.empty((0,), dtype=np.float64)
    return (node_ids, offsets, timestamps)

def _unflatten_spike_data(node_ids: np.ndarray, offsets: np.ndarray, timestamps: np.ndarray) -> Dict[int, np.ndarray]:
    return {int(node_id): np.asarray(timestamps[int(offsets[idx]):int(offsets[idx + 1])], dtype=np.float64) for idx, node_id in enumerate(np.asarray(node_ids, dtype=np.int64))}

def save_trajectory_record(path: Path, record: TrackingTrajectoryRecord) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    node_ids, offsets, timestamps = _flatten_spike_data(record.lgn_spike_data)
    metadata = {'schema_version': 1, 'config': asdict(record.config), 'seed': int(record.trajectory.seed), 'lgn_runtime': record.lgn_runtime}
    tmp_path = path.with_suffix(f".{path.suffix.lstrip('.')}.{path.name}.tmp.npz")
    np.savez_compressed(tmp_path, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)), positions_yx=np.asarray(record.trajectory.positions_yx, dtype=np.float32), velocities_yx=np.asarray(record.trajectory.velocities_yx, dtype=np.float32), expert_actions=np.asarray(record.expert_rollout.actions, dtype=np.int32), expert_cursor_positions_yx=np.asarray(record.expert_rollout.cursor_positions_yx, dtype=np.float32), target_positions_yx=np.asarray(record.expert_rollout.target_positions_yx, dtype=np.float32), expert_distances_px=np.asarray(record.expert_rollout.distances_px, dtype=np.float32), lgn_node_ids=node_ids, lgn_offsets=offsets, lgn_timestamps_ms=timestamps)
    tmp_path.replace(path)
    return path

def load_trajectory_record(path: Path, *, include_lgn: bool=True) -> TrackingTrajectoryRecord:
    """Load a record, optionally skipping the large serialized LGN spike trains."""
    path = Path(path).expanduser().resolve()
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload['metadata_json'].item()))
        config = TrackingConfig(**metadata['config'])
        trajectory = DotTrajectory(seed=int(metadata['seed']), positions_yx=np.asarray(payload['positions_yx'], dtype=np.float32), velocities_yx=np.asarray(payload['velocities_yx'], dtype=np.float32))
        rollout = TrackingRollout(actions=np.asarray(payload['expert_actions'], dtype=np.int32), cursor_positions_yx=np.asarray(payload['expert_cursor_positions_yx'], dtype=np.float32), target_positions_yx=np.asarray(payload['target_positions_yx'], dtype=np.float32), distances_px=np.asarray(payload['expert_distances_px'], dtype=np.float32))
        spike_data = _unflatten_spike_data(payload['lgn_node_ids'], payload['lgn_offsets'], payload['lgn_timestamps_ms']) if include_lgn else {}
    return TrackingTrajectoryRecord(config=config, trajectory=trajectory, expert_rollout=rollout, lgn_spike_data=spike_data, lgn_runtime=dict(metadata.get('lgn_runtime', {})))
