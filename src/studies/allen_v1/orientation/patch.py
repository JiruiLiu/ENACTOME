"""Allen V1 spatial patch selection and conversion to shared simulator data."""
from __future__ import annotations
import json
import os
import pickle
from pathlib import Path
from typing import List, Tuple
import h5py
import numpy as np
from enactome.core import ProcessedPopulationData, ProcessedConnectivityData, ProcessedGLIF3NetworkData, ProcessedVirtualPopulationData
from enactome.sonata import (resolve_sonata_model_paths, load_node_type_table, file_meta, make_compact_lookup, load_neuron_params, preprocess_population_arrays, load_recurrent_edges, read_virtual_internal_ids, read_sonata_nodes, collect_virtual_edge_parts, build_virtual_triplets)

def read_v1_coords(model_config: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = resolve_sonata_model_paths(Path(model_config).expanduser().resolve())
    with h5py.File(paths.node_files["v1"], "r") as h5:
        group = h5["nodes/v1"]
        node_ids = np.asarray(group["node_id"][:], dtype=np.int64)
        node_type_ids = np.asarray(group["node_type_id"][:], dtype=np.int64)
        group_ids = np.asarray(group["node_group_id"][:], dtype=np.int64)
        group_index = np.asarray(group["node_group_index"][:], dtype=np.int64)
        coords = np.empty((node_ids.shape[0], 3), dtype=np.float32)
        for group_id in sorted({int(v) for v in group_ids.tolist()}):
            mask = group_ids == group_id
            idx = group_index[mask]
            sub = group[str(group_id)]
            coords[mask, 0] = np.asarray(sub["x"][idx], dtype=np.float32)
            coords[mask, 1] = np.asarray(sub["y"][idx], dtype=np.float32)
            coords[mask, 2] = np.asarray(sub["z"][idx], dtype=np.float32)
    order = np.argsort(node_ids)
    return node_ids[order], node_type_ids[order], coords[order]


def select_spatial_patch_positions(
    coords: np.ndarray,
    *,
    sample_size: int,
    center_x_um: float,
    center_z_um: float,
    patch_radius_um: float,
    seed: int,
) -> np.ndarray:
    total = int(coords.shape[0])
    if sample_size <= 0 or sample_size >= total:
        return np.arange(total, dtype=np.int64)
    xz = np.asarray(coords[:, [0, 2]], dtype=np.float64)
    center = np.asarray([float(center_x_um), float(center_z_um)], dtype=np.float64)
    d = np.sqrt(np.sum((xz - center[None, :]) ** 2, axis=1))
    if float(patch_radius_um) > 0.0:
        candidates = np.flatnonzero(d <= float(patch_radius_um))
        if candidates.size >= int(sample_size):
            order = np.argsort(d[candidates], kind="stable")[: int(sample_size)]
            return candidates[order].astype(np.int64, copy=False)
        nearest = np.argsort(d, kind="stable")[: int(sample_size)]
        return nearest.astype(np.int64, copy=False)
    nearest = np.argsort(d, kind="stable")[: int(sample_size)]
    # Keep tiny shell-level ties from being deterministic artifacts.
    if nearest.size > 1:
        rng = np.random.default_rng(int(seed))
        edge_count = max(8, min(nearest.size // 20, nearest.size))
        tail = nearest[-edge_count:].copy()
        rng.shuffle(tail)
        nearest[-edge_count:] = tail
    return nearest.astype(np.int64, copy=False)


def build_spatial_patch_processed_cache(
    *,
    model_config_path: Path,
    cache_dir: Path,
    network_sample_size: int,
    network_sample_seed: int,
    center_x_um: float,
    center_z_um: float,
    patch_radius_um: float,
    dt_ms: float,
    rebuild: bool,
) -> Path:
    model_paths = resolve_sonata_model_paths(Path(model_config_path).expanduser().resolve())
    node_ids, node_type_ids, coords = read_v1_coords(model_paths.config_path)
    selected_positions = select_spatial_patch_positions(
        coords,
        sample_size=int(network_sample_size),
        center_x_um=float(center_x_um),
        center_z_um=float(center_z_um),
        patch_radius_um=float(patch_radius_um),
        seed=int(network_sample_seed),
    )
    selected_positions = selected_positions[np.argsort(node_ids[selected_positions])]
    selected_node_ids = np.asarray(node_ids[selected_positions], dtype=np.int64)
    selected_node_type_ids = np.asarray(node_type_ids[selected_positions], dtype=np.int64)
    node_types = load_node_type_table(model_paths.node_type_files["v1"])
    metadata = node_types.reindex(selected_node_type_ids)
    required_metadata = ["ei", "layer", "dynamics_params"]
    missing_mask = metadata[required_metadata].isnull().any(axis=1)
    if missing_mask.any():
        missing = sorted(set(selected_node_type_ids[missing_mask]))
        raise ValueError(f"Missing node_type metadata for ids: {missing[:10]}")
    is_excitatory = metadata["ei"].astype(str).str.lower().to_numpy() == "e"
    layer_labels = metadata["layer"].astype(str).to_numpy()
    excitatory_indices = np.where(is_excitatory)[0].astype(np.int32)
    inhibitory_indices = np.where(~is_excitatory)[0].astype(np.int32)
    patch_coords = coords[selected_positions]
    edge_keys = {}
    for source in ("v1", "lgn", "bkg"):
        matches = [key for key, endpoints in model_paths.edge_endpoints.items() if endpoints == (source, "v1")]
        if len(matches) != 1:
            raise ValueError(f"Orientation patch requires one {source} -> v1 edge population; found {matches}")
        edge_keys[source] = matches[0]
    payload = {
        "cache_schema_version": 3,
        "script": "enactome.studies.allen_v1.orientation.patch",
        "builder": "pure_sonata_hdf5_spatial_patch",
        "model_config_path": str(model_paths.config_path),
        "selection_mode": "patch",
        "network_sample_size": int(network_sample_size),
        "resolved_num_neurons": int(selected_node_ids.shape[0]),
        "network_sample_seed": int(network_sample_seed),
        "patch_center_x_um": float(center_x_um),
        "patch_center_z_um": float(center_z_um),
        "patch_radius_um": float(patch_radius_um),
        "patch_x_range_um": [float(np.min(patch_coords[:, 0])), float(np.max(patch_coords[:, 0]))],
        "patch_y_range_um": [float(np.min(patch_coords[:, 1])), float(np.max(patch_coords[:, 1]))],
        "patch_z_range_um": [float(np.min(patch_coords[:, 2])), float(np.max(patch_coords[:, 2]))],
        "dt_ms": float(dt_ms),
        "selected_node_ids_sha1": __import__("hashlib").sha1(selected_node_ids.astype(np.int64).tobytes()).hexdigest(),
        "files": {
            "v1_nodes": file_meta(model_paths.node_files["v1"]),
            "v1_node_types": file_meta(model_paths.node_type_files["v1"]),
            "v1_v1_edges": file_meta(model_paths.edge_files[edge_keys["v1"]]),
            "v1_v1_edge_types": file_meta(model_paths.edge_type_files[edge_keys["v1"]]),
            "lgn_nodes": file_meta(model_paths.node_files["lgn"]),
            "lgn_v1_edges": file_meta(model_paths.edge_files[edge_keys["lgn"]]),
            "lgn_v1_edge_types": file_meta(model_paths.edge_type_files[edge_keys["lgn"]]),
            "bkg_nodes": file_meta(model_paths.node_files["bkg"]),
            "bkg_v1_edges": file_meta(model_paths.edge_files[edge_keys["bkg"]]),
            "bkg_v1_edge_types": file_meta(model_paths.edge_type_files[edge_keys["bkg"]]),
        },
    }
    cache_key = __import__("hashlib").sha1(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"processed_patch_{cache_key}.pkl"
    if cache_file.exists() and not bool(rebuild):
        return cache_file

    print(
        f"Building spatial-patch processed cache: neurons={selected_node_ids.shape[0]} "
        f"center=({float(center_x_um):.1f},{float(center_z_um):.1f}) "
        f"radius={float(patch_radius_um):.1f} config={model_paths.config_path}",
        flush=True,
    )
    selected_lookup = make_compact_lookup(selected_node_ids)
    neuron_params = load_neuron_params(
        selected_node_type_ids,
        node_types,
        model_paths.point_neuron_models_dir,
    )
    population = ProcessedPopulationData(*preprocess_population_arrays(neuron_params))
    recurrent_triplets = load_recurrent_edges(
        model_paths.edge_files[edge_keys["v1"]],
        model_paths.edge_type_files[edge_keys["v1"]],
        model_paths.synaptic_models_dir,
        selected_lookup,
        num_neurons=int(selected_node_ids.shape[0]),
        dt_ms=float(dt_ms),
        edge_population=edge_keys["v1"],
    )
    virtual_internal_ids = read_virtual_internal_ids(model_paths)
    virtual_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for pop, edge_key in (("lgn", edge_keys["lgn"]), ("bkg", edge_keys["bkg"])):
        local_ids = read_sonata_nodes(model_paths.node_files[pop], pop)[0]
        internal_lookup = np.full((int(local_ids.max()) + 1,), np.iinfo(np.int64).min, dtype=np.int64)
        internal_lookup[local_ids] = virtual_internal_ids[pop]
        virtual_parts.extend(
            collect_virtual_edge_parts(
                model_paths.edge_files[edge_key],
                model_paths.edge_type_files[edge_key],
                model_paths.synaptic_models_dir,
                selected_lookup,
                internal_lookup,
                dt_ms=float(dt_ms),
                edge_population=edge_key,
            )
        )
    virtual_triplets, virtual_id_list, virtual_max_delay = build_virtual_triplets(
        virtual_parts,
        num_neurons=int(selected_node_ids.shape[0]),
    )
    recurrent_max_delay = max([1, *[int(key[0]) for key in recurrent_triplets.keys()]])
    processed = ProcessedGLIF3NetworkData(
        population=population,
        connectivity=ProcessedConnectivityData(
            num_neurons=int(selected_node_ids.shape[0]),
            num_receptors=4,
            recurrent_max_delay=int(recurrent_max_delay),
            virtual_max_delay=int(virtual_max_delay),
            csr_triplets=recurrent_triplets,
            virtual_csr_triplets=virtual_triplets,
            virtual_id_list=virtual_id_list,
        ),
        virtual_population=ProcessedVirtualPopulationData(
            id_list=virtual_id_list,
            indices=np.empty((0,), dtype=np.int32),
            times_ms=np.empty((0,), dtype=np.float32),
            weights=np.empty((0,), dtype=np.float32),
            nodes_config={
                int(vid): {
                    "spike_times": [],
                    "precise_times": True,
                    "start_time": 0.0,
                    "stop_time": None,
                }
                for vid in virtual_id_list
            },
        ),
    )
    bundle = {
        "processed_data": processed,
        "selected_node_ids": np.asarray(selected_node_ids, dtype=np.int64),
        "is_excitatory": np.asarray(is_excitatory, dtype=bool),
        "excitatory_indices": np.asarray(excitatory_indices, dtype=np.int32),
        "inhibitory_indices": np.asarray(inhibitory_indices, dtype=np.int32),
        "layer_labels": np.asarray(layer_labels, dtype=object),
        "cache_metadata": payload,
    }
    tmp_path = cache_file.with_suffix(f".{os.getpid()}.tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, cache_file)
    print(f"Saved spatial-patch processed cache: {cache_file}", flush=True)
    return cache_file

