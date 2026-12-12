"""SONATA model loading and preprocessing for GLIF3 simulations."""

from __future__ import annotations

from enactome.precision import FLOAT_DTYPE

import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from enactome.paths import resource_manifest

from enactome.core import (
    CSRTripletData,
    ProcessedConnectivityData,
    ProcessedGLIF3NetworkData,
    ProcessedPopulationData,
    ProcessedVirtualPopulationData,
)

if TYPE_CHECKING:
    import pandas as pd



def _load_payload(stream):
    return pickle.load(stream)

def resolve_manifest_value(value: str, manifest: Dict[str, str], config_dir: Path) -> str:
    manifest = {**manifest, **resource_manifest()}
    resolved = str(value).replace("${configdir}", str(config_dir))
    for _ in range(32):
        previous = resolved
        for key, replacement in manifest.items():
            replacement_resolved = str(replacement).replace("${configdir}", str(config_dir))
            if key in resolved:
                resolved = resolved.replace(key, replacement_resolved)
        if resolved == previous:
            if any(key in resolved for key in manifest):
                raise ValueError(f"Cyclic SONATA manifest variable in {value}")
            return resolved
    raise ValueError(f"SONATA manifest expansion did not converge: {value}")


def load_processed_cache(path: Path) -> Tuple[ProcessedGLIF3NetworkData, Dict[str, Any]]:
    with Path(path).open("rb") as f:
        bundle = _load_payload(f)
    return bundle["processed_data"], bundle


def file_meta(path: Path) -> Dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        return {"exists": False, "size": -1, "mtime_ns": -1}
    stat = path.stat()
    return {"exists": True, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def round_nest_delay(delay_ms: np.ndarray, resolution_ms: float) -> np.ndarray:
    steps_float = np.round(np.asarray(delay_ms, dtype=np.float64) / float(resolution_ms), 10)
    return np.maximum(np.floor(steps_float + 0.5).astype(np.int32), 1)


def resolve_sonata_path(value: str, manifest: Dict[str, str], config_dir: Path) -> Path:
    path_text = resolve_manifest_value(str(value), manifest, config_dir)
    path = Path(path_text).expanduser()
    return path.resolve() if path.is_absolute() else (config_dir / path).resolve()


@dataclass(frozen=True)
class SonataModelPaths:
    config_path: Path
    node_files: Dict[str, Path]
    node_type_files: Dict[str, Path]
    edge_files: Dict[str, Path]
    edge_type_files: Dict[str, Path]
    point_neuron_models_dir: Path
    synaptic_models_dir: Path
    simulated_population: str
    virtual_populations: Tuple[str, ...]
    edge_endpoints: Dict[str, Tuple[str, str]]


def resolve_sonata_model_paths(config_path: Path) -> SonataModelPaths:
    config_path = Path(config_path).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = dict(config.get("manifest", {}))
    config_dir = config_path.parent

    node_files: Dict[str, Path] = {}
    node_type_files: Dict[str, Path] = {}
    virtual_populations = []
    for entry in config.get("networks", {}).get("nodes", []):
        nodes_file = resolve_sonata_path(entry["nodes_file"], manifest, config_dir)
        types_file = resolve_sonata_path(entry["node_types_file"], manifest, config_dir)
        with h5py.File(nodes_file, "r") as handle:
            populations = list(handle["nodes"])
            for pop in populations:
                if pop in node_files:
                    raise ValueError(f"Duplicate SONATA node population: {pop}")
                node_files[pop] = nodes_file
                node_type_files[pop] = types_file
                types = load_node_type_table(types_file)
                used = np.unique(handle[f"nodes/{pop}/node_type_id"][:])
                kinds = set(types.reindex(used)["model_type"].astype(str)) if "model_type" in types else set()
                if kinds == {"virtual"}:
                    virtual_populations.append(pop)
                elif "virtual" in kinds:
                    raise ValueError(f"Population {pop} mixes simulated and virtual nodes")
    options = config.get("enactome", {})
    if "virtual_populations" in options:
        virtual_populations = list(options["virtual_populations"])
    if any(pop not in node_files for pop in virtual_populations):
        raise ValueError("An enactome.virtual_populations entry is absent from SONATA nodes")
    simulated = [pop for pop in node_files if pop not in virtual_populations]
    requested = options.get("simulated_population")
    if len(simulated) != 1 or (requested is not None and simulated != [requested]):
        raise ValueError(
            "This GLIF3 loader requires one simulated node population and any number "
            "of virtual input populations. Set enactome.virtual_populations when "
            "the node type tables omit model_type."
        )
    simulated_population = simulated[0]
    edge_files: Dict[str, Path] = {}
    edge_type_files: Dict[str, Path] = {}
    edge_endpoints = {}
    for entry in config.get("networks", {}).get("edges", []):
        edges_file = resolve_sonata_path(entry["edges_file"], manifest, config_dir)
        types_file = resolve_sonata_path(entry["edge_types_file"], manifest, config_dir)
        with h5py.File(edges_file, "r") as handle:
            for pop, group in handle["edges"].items():
                if pop in edge_files:
                    raise ValueError(f"Duplicate SONATA edge population: {pop}")
                endpoints = []
                for field in ("source_node_id", "target_node_id"):
                    value = group[field].attrs.get("node_population")
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    if value is None:
                        raise ValueError(f"{edges_file}: {pop}/{field} lacks node_population")
                    endpoints.append(str(value))
                source, target = endpoints
                if source not in node_files or target != simulated_population:
                    raise ValueError(f"Unsupported edge population {pop}: {source} -> {target}")
                edge_files[pop] = edges_file
                edge_type_files[pop] = types_file
                edge_endpoints[pop] = (source, target)

    components = dict(config.get("components", {}))
    base_components = Path(resolve_sonata_path(str(manifest.get("$COMPONENTS_DIR", "$BASE_DIR/components")), manifest, config_dir))
    point_dir = resolve_sonata_path(
        str(components.get("point_neuron_models_dir", base_components / "cell_models" / "nest_models")),
        manifest,
        config_dir,
    )
    syn_dir = resolve_sonata_path(
        str(components.get("synaptic_models_dir", base_components / "synaptic_models")),
        manifest,
        config_dir,
    )
    required = [*node_files.values(), *node_type_files.values(),
                *edge_files.values(), *edge_type_files.values(), point_dir, syn_dir]
    missing = [str(path) for path in required if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing SONATA model inputs: {missing}")
    return SonataModelPaths(
        config_path=config_path,
        node_files=node_files,
        node_type_files=node_type_files,
        edge_files=edge_files,
        edge_type_files=edge_type_files,
        point_neuron_models_dir=point_dir,
        synaptic_models_dir=syn_dir,
        simulated_population=simulated_population,
        virtual_populations=tuple(virtual_populations),
        edge_endpoints=edge_endpoints,
    )


def read_sonata_nodes(nodes_h5: Path, population: str) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(nodes_h5, "r") as f:
        group = f[f"nodes/{population}"]
        if "node_id" in group:
            node_ids = np.asarray(group["node_id"][:], dtype=np.int64)
        else:
            node_ids = np.arange(int(group["node_type_id"].shape[0]), dtype=np.int64)
        node_type_ids = np.asarray(group["node_type_id"][:], dtype=np.int64)
    order = np.argsort(node_ids)
    return node_ids[order], node_type_ids[order]


def load_node_type_table(path: Path) -> "pd.DataFrame":
    import pandas as pd

    df = pd.read_csv(path, sep=r"\s+")
    if "node_type_id" not in df.columns:
        raise ValueError(f"{path} lacks node_type_id")
    return df.drop_duplicates(subset="node_type_id", keep="first").set_index("node_type_id")


def resolve_subnetwork_selection(
    node_ids: np.ndarray,
    node_type_ids: np.ndarray,
    node_types: pd.DataFrame,
    *,
    network_sample_size: Optional[int],
    network_sample_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = int(node_ids.shape[0])
    if network_sample_size is None:
        selected_positions = np.arange(total, dtype=np.int64)
    else:
        size = min(max(1, int(network_sample_size)), total)
        if size == total:
            selected_positions = np.arange(total, dtype=np.int64)
        else:
            rng = np.random.default_rng(int(network_sample_seed))
            selected_positions = rng.choice(total, size=size, replace=False)
            selected_positions = selected_positions[np.argsort(node_ids[selected_positions])]

    selected_node_ids = np.asarray(node_ids[selected_positions], dtype=np.int64)
    selected_node_type_ids = np.asarray(node_type_ids[selected_positions], dtype=np.int64)
    metadata = node_types.reindex(selected_node_type_ids)
    required_metadata = ["dynamics_params"]
    missing_mask = metadata[required_metadata].isnull().any(axis=1)
    if missing_mask.any():
        missing = sorted(set(selected_node_type_ids[missing_mask]))
        raise ValueError(f"Missing node_type metadata for ids: {missing[:10]}")
    cell_classes = metadata["ei"].astype(str).str.lower().to_numpy() if "ei" in metadata else np.full(len(metadata), "unknown")
    is_excitatory = cell_classes == "e"
    layer_labels = metadata["layer"].astype(str).to_numpy() if "layer" in metadata else np.full(len(metadata), "")
    excitatory_indices = np.where(is_excitatory)[0].astype(np.int32)
    inhibitory_indices = np.where(cell_classes == "i")[0].astype(np.int32)
    return (
        selected_node_ids,
        selected_node_type_ids,
        is_excitatory.astype(bool),
        excitatory_indices,
        inhibitory_indices,
        layer_labels,
    )


def load_neuron_params(
    selected_node_type_ids: np.ndarray,
    node_types: pd.DataFrame,
    point_neuron_models_dir: Path,
) -> List[Dict[str, Any]]:
    params_by_type: Dict[int, Dict[str, Any]] = {}
    for node_type_id in sorted(set(int(v) for v in np.asarray(selected_node_type_ids, dtype=np.int64))):
        row = node_types.loc[node_type_id]
        param_file = Path(point_neuron_models_dir) / str(row["dynamics_params"])
        params = json.loads(param_file.read_text(encoding="utf-8"))
        params = dict(params)
        for key in ("spike_dependent_threshold", "after_spike_currents", "adapting_threshold"):
            params.pop(key, None)
        params_by_type[node_type_id] = params
    return [params_by_type[int(node_type_id)] for node_type_id in selected_node_type_ids]


def make_compact_lookup(selected_node_ids: np.ndarray) -> np.ndarray:
    selected_node_ids = np.asarray(selected_node_ids, dtype=np.int64)
    lookup = np.full((int(selected_node_ids.max()) + 1,), -1, dtype=np.int32)
    lookup[selected_node_ids] = np.arange(int(selected_node_ids.shape[0]), dtype=np.int32)
    return lookup


def load_edge_type_arrays(edge_type_file: Path, synaptic_models_dir: Path, dt_ms: float) -> Tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    df = pd.read_csv(edge_type_file, sep=r"\s+")
    max_edge_type = int(df["edge_type_id"].max())
    delay_by_type = np.ones((max_edge_type + 1,), dtype=FLOAT_DTYPE)
    receptor_by_type = np.ones((max_edge_type + 1,), dtype=np.int32)
    for row in df.itertuples(index=False):
        edge_type_id = int(getattr(row, "edge_type_id"))
        delay_by_type[edge_type_id] = max(float(getattr(row, "delay")), float(dt_ms))
        dyn_file = Path(synaptic_models_dir) / str(getattr(row, "dynamics_params"))
        receptor = 1
        if dyn_file.exists():
            receptor = int(json.loads(dyn_file.read_text(encoding="utf-8")).get("receptor_type", 1))
        receptor_by_type[edge_type_id] = receptor
    return round_nest_delay(delay_by_type, float(dt_ms)), receptor_by_type - 1


def build_csr_triplets(
    buckets: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    shape: Tuple[int, int],
) -> Dict[Tuple[int, int], CSRTripletData]:
    from scipy.sparse import csr_matrix

    out: Dict[Tuple[int, int], CSRTripletData] = {}
    for key, parts in sorted(buckets.items()):
        if not parts:
            continue
        rows = np.concatenate([part[0] for part in parts]).astype(np.int32, copy=False)
        cols = np.concatenate([part[1] for part in parts]).astype(np.int32, copy=False)
        data = np.concatenate([part[2] for part in parts]).astype(FLOAT_DTYPE, copy=False)
        if data.size == 0:
            continue
        matrix = csr_matrix((data, (rows, cols)), shape=shape, dtype=FLOAT_DTYPE)
        out[(int(key[0]), int(key[1]))] = CSRTripletData(
            data=np.asarray(matrix.data, dtype=FLOAT_DTYPE),
            indices=np.asarray(matrix.indices, dtype=np.int32),
            indptr=np.asarray(matrix.indptr, dtype=np.int32),
            shape=(int(shape[0]), int(shape[1])),
        )
    return out


def load_recurrent_edges(
    edges_file: Path,
    edge_type_file: Path,
    synaptic_models_dir: Path,
    selected_lookup: np.ndarray,
    *,
    num_neurons: int,
    dt_ms: float,
    chunk_size: int = 2_000_000,
    edge_population: Optional[str] = None,
) -> Dict[Tuple[int, int], CSRTripletData]:
    delay_steps_by_type, receptor_by_type = load_edge_type_arrays(edge_type_file, synaptic_models_dir, dt_ms)
    buckets: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    with h5py.File(edges_file, "r") as f:
        group = f[f"edges/{edge_population or next(iter(f['edges'].keys()))}"]
        total = int(group["source_node_id"].shape[0])
        for start in range(0, total, int(chunk_size)):
            end = min(total, start + int(chunk_size))
            src_raw = np.asarray(group["source_node_id"][start:end], dtype=np.int64)
            tgt_raw = np.asarray(group["target_node_id"][start:end], dtype=np.int64)
            src_ok = (src_raw >= 0) & (src_raw < selected_lookup.shape[0])
            tgt_ok = (tgt_raw >= 0) & (tgt_raw < selected_lookup.shape[0])
            valid = src_ok & tgt_ok
            src = np.full(src_raw.shape, -1, dtype=np.int32)
            tgt = np.full(tgt_raw.shape, -1, dtype=np.int32)
            src[valid] = selected_lookup[src_raw[valid]]
            tgt[valid] = selected_lookup[tgt_raw[valid]]
            valid &= (src >= 0) & (tgt >= 0)
            if not np.any(valid):
                continue
            edge_type = np.asarray(group["edge_type_id"][start:end], dtype=np.int64)[valid]
            weights = np.asarray(group["0/syn_weight"][start:end], dtype=FLOAT_DTYPE)[valid]
            src = src[valid]
            tgt = tgt[valid]
            delays = delay_steps_by_type[edge_type]
            receptors = receptor_by_type[edge_type]
            combo = delays.astype(np.int64) * 16 + receptors.astype(np.int64)
            for code in np.unique(combo):
                mask = combo == code
                delay = int(delays[mask][0])
                receptor = int(receptors[mask][0])
                buckets.setdefault((delay, receptor), []).append((src[mask], tgt[mask], weights[mask]))
    return build_csr_triplets(buckets, (int(num_neurons), int(num_neurons)))


def read_virtual_internal_ids(model_paths: SonataModelPaths) -> Dict[str, np.ndarray]:
    result = {}
    offset = 0
    for pop in model_paths.virtual_populations:
        ids = read_sonata_nodes(model_paths.node_files[pop], pop)[0]
        result[pop] = (-(offset + ids + 1)).astype(np.int64)
        offset += int(ids.max()) + 1 if ids.size else 0
    return result


def collect_virtual_edge_parts(
    edges_file: Path,
    edge_type_file: Path,
    synaptic_models_dir: Path,
    selected_lookup: np.ndarray,
    source_internal_lookup: np.ndarray,
    *,
    dt_ms: float,
    chunk_size: int = 2_000_000,
    edge_population: Optional[str] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    delay_steps_by_type, receptor_by_type = load_edge_type_arrays(edge_type_file, synaptic_models_dir, dt_ms)
    parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    with h5py.File(edges_file, "r") as f:
        group = f[f"edges/{edge_population or next(iter(f['edges'].keys()))}"]
        total = int(group["source_node_id"].shape[0])
        for start in range(0, total, int(chunk_size)):
            end = min(total, start + int(chunk_size))
            src_raw = np.asarray(group["source_node_id"][start:end], dtype=np.int64)
            tgt_raw = np.asarray(group["target_node_id"][start:end], dtype=np.int64)
            src_ok = (src_raw >= 0) & (src_raw < source_internal_lookup.shape[0])
            tgt_ok = (tgt_raw >= 0) & (tgt_raw < selected_lookup.shape[0])
            valid = src_ok & tgt_ok
            target = np.full(tgt_raw.shape, -1, dtype=np.int32)
            target[valid] = selected_lookup[tgt_raw[valid]]
            source_internal = np.full(src_raw.shape, np.iinfo(np.int64).min, dtype=np.int64)
            source_internal[src_ok] = source_internal_lookup[src_raw[src_ok]]
            valid &= (target >= 0) & (source_internal != np.iinfo(np.int64).min)
            if not np.any(valid):
                continue
            edge_type = np.asarray(group["edge_type_id"][start:end], dtype=np.int64)[valid]
            parts.append(
                (
                    source_internal[valid].astype(np.int64, copy=False),
                    target[valid],
                    np.asarray(group["0/syn_weight"][start:end], dtype=FLOAT_DTYPE)[valid],
                    delay_steps_by_type[edge_type],
                    receptor_by_type[edge_type],
                )
            )
    return parts


def build_virtual_triplets(
    parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    num_neurons: int,
) -> Tuple[Dict[Tuple[int, int], CSRTripletData], List[int], int]:
    if not parts:
        return {}, [], 1
    virtual_ids = np.unique(np.concatenate([part[0] for part in parts]).astype(np.int64, copy=False))
    virtual_ids = np.sort(virtual_ids)
    id_to_index = {int(vid): idx for idx, vid in enumerate(virtual_ids.tolist())}
    buckets: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    max_delay = 1
    for src_internal, target, weights, delays, receptors in parts:
        src = np.asarray([id_to_index[int(vid)] for vid in src_internal], dtype=np.int32)
        combo = delays.astype(np.int64) * 16 + receptors.astype(np.int64)
        if delays.size:
            max_delay = max(max_delay, int(np.max(delays)))
        for code in np.unique(combo):
            mask = combo == code
            delay = int(delays[mask][0])
            receptor = int(receptors[mask][0])
            buckets.setdefault((delay, receptor), []).append((src[mask], target[mask], weights[mask]))
    return (
        build_csr_triplets(buckets, (int(virtual_ids.shape[0]), int(num_neurons))),
        [int(v) for v in virtual_ids.tolist()],
        int(max_delay),
    )


def build_processed_cache(
    *,
    model_config_path: Path,
    cache_dir: Path,
    network_sample_size: Optional[int],
    network_sample_seed: int,
    dt_ms: float,
    rebuild: bool = False,
) -> Path:
    model_paths = resolve_sonata_model_paths(model_config_path)
    pop = model_paths.simulated_population
    node_ids, node_type_ids = read_sonata_nodes(model_paths.node_files[pop], pop)
    node_types = load_node_type_table(model_paths.node_type_files[pop])
    (
        selected_node_ids,
        selected_node_type_ids,
        is_excitatory,
        excitatory_indices,
        inhibitory_indices,
        layer_labels,
    ) = resolve_subnetwork_selection(
        node_ids,
        node_type_ids,
        node_types,
        network_sample_size=network_sample_size,
        network_sample_seed=network_sample_seed,
    )
    payload = {
        "cache_schema_version": 3,
        "script": "enactome.sonata",
        "builder": "pure_sonata_hdf5",
        "float_dtype": np.dtype(FLOAT_DTYPE).name,
        "model_config_path": str(model_paths.config_path),
        "network_sample_size": None if network_sample_size is None else int(network_sample_size),
        "resolved_num_neurons": int(selected_node_ids.shape[0]),
        "network_sample_seed": int(network_sample_seed),
        "dt_ms": float(dt_ms),
        "selected_node_ids_sha1": hashlib.sha1(selected_node_ids.astype(np.int64).tobytes()).hexdigest(),
        "simulated_population": pop,
        "virtual_populations": model_paths.virtual_populations,
        "files": {str(path): file_meta(path) for path in (
            *model_paths.node_files.values(), *model_paths.node_type_files.values(),
            *model_paths.edge_files.values(), *model_paths.edge_type_files.values(),
            *model_paths.point_neuron_models_dir.glob("*.json"),
            *model_paths.synaptic_models_dir.glob("*.json"),
        )},
    }
    cache_key = hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"processed_{cache_key}.pkl"
    if cache_file.exists() and not bool(rebuild):
        return cache_file

    print(
        f"Building pure-JAX processed cache: neurons={selected_node_ids.shape[0]} "
        f"sample_size={network_sample_size} model_config={model_paths.config_path}"
    )
    selected_lookup = make_compact_lookup(selected_node_ids)
    neuron_params = load_neuron_params(
        selected_node_type_ids,
        node_types,
        model_paths.point_neuron_models_dir,
    )
    population = ProcessedPopulationData(
        *preprocess_population_arrays(neuron_params)
    )
    recurrent_triplets = {}
    virtual_internal_ids = read_virtual_internal_ids(model_paths)
    virtual_parts = []
    for edge_key, (source, target) in model_paths.edge_endpoints.items():
        if source == pop:
            incoming = load_recurrent_edges(
                model_paths.edge_files[edge_key], model_paths.edge_type_files[edge_key],
                model_paths.synaptic_models_dir, selected_lookup,
                num_neurons=int(selected_node_ids.size), dt_ms=float(dt_ms),
                edge_population=edge_key,
            )
            for key, triplet in incoming.items():
                if key in recurrent_triplets:
                    from scipy.sparse import csr_matrix
                    previous = recurrent_triplets[key]
                    combined = csr_matrix((previous.data, previous.indices, previous.indptr), shape=previous.shape)
                    combined = combined + csr_matrix((triplet.data, triplet.indices, triplet.indptr), shape=triplet.shape)
                    triplet = CSRTripletData(combined.data, combined.indices, combined.indptr, combined.shape)
                recurrent_triplets[key] = triplet
        else:
            local_ids = read_sonata_nodes(model_paths.node_files[source], source)[0]
            size = int(local_ids.max()) + 1 if local_ids.size else 0
            internal_lookup = np.full(size, np.iinfo(np.int64).min, dtype=np.int64)
            internal_lookup[local_ids] = virtual_internal_ids[source]
            virtual_parts.extend(collect_virtual_edge_parts(
                model_paths.edge_files[edge_key], model_paths.edge_type_files[edge_key],
                model_paths.synaptic_models_dir, selected_lookup, internal_lookup,
                dt_ms=float(dt_ms), edge_population=edge_key,
            ))
    virtual_triplets, virtual_id_list, virtual_max_delay = build_virtual_triplets(
        virtual_parts,
        num_neurons=int(selected_node_ids.shape[0]),
    )
    recurrent_max_delay = max([1, *[int(key[0]) for key in recurrent_triplets.keys()]])
    num_receptors = int(population.tau_syn_array.shape[0])
    if any(receptor < 0 or receptor >= num_receptors for _, receptor in (*recurrent_triplets, *virtual_triplets)):
        raise ValueError("An edge receptor is outside the cell parameters' tau_syn array")
    processed = ProcessedGLIF3NetworkData(
        population=population,
        connectivity=ProcessedConnectivityData(
            num_neurons=int(selected_node_ids.shape[0]),
            num_receptors=num_receptors,
            recurrent_max_delay=int(recurrent_max_delay),
            virtual_max_delay=int(virtual_max_delay),
            csr_triplets=recurrent_triplets,
            virtual_csr_triplets=virtual_triplets,
            virtual_id_list=virtual_id_list,
        ),
        virtual_population=ProcessedVirtualPopulationData(
            id_list=virtual_id_list,
            indices=np.empty((0,), dtype=np.int32),
            times_ms=np.empty((0,), dtype=FLOAT_DTYPE),
            weights=np.empty((0,), dtype=FLOAT_DTYPE),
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
    print(f"Saved pure-JAX processed cache: {cache_file}")
    return cache_file


def preprocess_population_arrays(
    neuron_params: Sequence[Dict[str, Any]],
) -> Tuple[int, Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    if not neuron_params:
        raise ValueError("No neuron parameters provided.")
    first = neuron_params[0]
    scalar_keys = ["V_m", "V_th", "g", "E_L", "C_m", "V_reset", "t_ref"]
    asc_keys = ["asc_init", "asc_decay", "asc_amps"]
    a = len(first["asc_decay"])
    k = len(first["tau_syn"])
    n = len(neuron_params)
    param_arrays = {key: np.empty((n,), dtype=FLOAT_DTYPE) for key in scalar_keys}
    asc_arrays = {key: np.empty((a, n), dtype=FLOAT_DTYPE) for key in asc_keys}
    tau_syn_array = np.empty((k, n), dtype=FLOAT_DTYPE)
    for idx, params in enumerate(neuron_params):
        for key in scalar_keys:
            param_arrays[key][idx] = float(params[key])
        for key in asc_keys:
            asc_arrays[key][:, idx] = np.asarray(params[key], dtype=FLOAT_DTYPE)
        tau_syn_array[:, idx] = np.asarray(params["tau_syn"], dtype=FLOAT_DTYPE)
    return int(n), param_arrays, asc_arrays, tau_syn_array


