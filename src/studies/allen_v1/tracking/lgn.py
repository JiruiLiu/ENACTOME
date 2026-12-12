from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Dict
import h5py
import numpy as np
from enactome.core import NetworkBundle
from enactome.inputs import resolve_virtual_maps
from enactome.sonata import resolve_sonata_model_paths

@lru_cache(maxsize=None)
def _cached_virtual_maps(model_config_path: str) -> Dict[str, Dict[int, int]]:
    return resolve_virtual_maps(Path(model_config_path))

@lru_cache(maxsize=None)
def _resolved_model_config_path(model_config_path: str) -> str:
    return str(Path(model_config_path).expanduser().resolve())

def connected_lgn_node_indices(bundle: NetworkBundle, model_config_path: Path) -> np.ndarray:
    """Return HDF5 row indices for LGN nodes connected to the selected V1 network."""
    model_config_path = Path(model_config_path).expanduser().resolve()
    virtual_maps = _cached_virtual_maps(str(model_config_path))
    internal_to_node = virtual_maps.get('lgn', {})
    node_ids = [int(internal_to_node[int(virtual_id)]) for virtual_id in bundle.sparse_virtual_ids if int(virtual_id) in internal_to_node]
    paths = resolve_sonata_model_paths(model_config_path)
    with h5py.File(paths.node_files['lgn'], 'r') as handle:
        group = handle['nodes/lgn']
        stored_ids = np.asarray(group['node_id'], dtype=np.int64) if 'node_id' in group else np.arange(group['node_type_id'].shape[0], dtype=np.int64)
    row_by_id = {int(node_id): int(row) for row, node_id in enumerate(stored_ids)}
    missing = [node_id for node_id in node_ids if node_id not in row_by_id]
    if missing:
        raise KeyError(f'Connected LGN node IDs are absent from SONATA nodes: {missing[:8]}')
    return np.asarray([row_by_id[node_id] for node_id in node_ids], dtype=np.int64)

def lgn_node_to_column_lookup(bundle: NetworkBundle, model_config_path: Path) -> np.ndarray:
    """Build a dense generated-LGN node ID to virtual-input column lookup."""
    resolved = _resolved_model_config_path(str(model_config_path))
    internal_to_node = _cached_virtual_maps(resolved).get('lgn', {})
    mapped = [(int(node_id), int(bundle.all_virtual_id_to_col[internal_id])) for internal_id, node_id in internal_to_node.items() if int(internal_id) in bundle.all_virtual_id_to_col and int(node_id) >= 0]
    if not mapped:
        return np.empty((0,), dtype=np.int32)
    lookup = np.full((max((node_id for node_id, _ in mapped)) + 1,), -1, dtype=np.int32)
    node_ids, columns = zip(*mapped)
    lookup[np.asarray(node_ids, dtype=np.intp)] = np.asarray(columns, dtype=np.int32)
    return lookup
