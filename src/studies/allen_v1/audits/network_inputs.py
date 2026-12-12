"""GLIF3 parameter, connectivity, analysis and plotting helpers."""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import pandas as pd
from enactome.paths import ALLEN_ROOT

PARAM_PATH = str(ALLEN_ROOT / "components/cell_models/nest_models")


def sanitize_artifact_tag(tag: Union[int, str]) -> str:
    """Convert an identifier into a stable filename-safe token."""
    return str(tag).replace(".", "p").replace("/", "_")


def format_elapsed_time(seconds: float) -> str:
    """Format elapsed seconds into ``H:MM:SS``."""
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


_SONATA_MANIFEST_TOKEN_RE = re.compile(r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _substitute_sonata_tokens(value: str, variables: Dict[str, str]) -> str:
    """Replace ``${var}`` and ``$VAR`` tokens using the provided mapping."""

    def repl(match: re.Match[str]) -> str:
        token = match.group(1) or match.group(2)
        return variables.get(token, match.group(0))

    return _SONATA_MANIFEST_TOKEN_RE.sub(repl, str(value))


def _resolve_sonata_manifest(
    config_data: Dict[str, Any],
    config_json_path: Path,
) -> Dict[str, str]:
    """Resolve manifest variables used by SONATA config files."""
    config_dir = str(config_json_path.parent.resolve())
    variables: Dict[str, str] = {
        "configdir": config_dir,
        "config_dir": config_dir,
    }
    raw_manifest = dict(config_data.get("manifest", {}))

    unresolved = {
        str(key).lstrip("$"): str(value)
        for key, value in raw_manifest.items()
    }

    for _ in range(max(1, len(unresolved) * 2)):
        progress = False
        for key, raw_value in list(unresolved.items()):
            expanded = _substitute_sonata_tokens(raw_value, variables)
            expanded = os.path.expanduser(expanded)
            if "$" in expanded and expanded != raw_value:
                unresolved[key] = expanded
                progress = True
                continue
            if "$" not in expanded:
                variables[key] = expanded
                unresolved.pop(key)
                progress = True
        if not unresolved or not progress:
            break

    for key, raw_value in unresolved.items():
        variables[key] = os.path.expanduser(_substitute_sonata_tokens(raw_value, variables))

    return variables


def _expand_sonata_path(
    path_value: str,
    *,
    manifest: Dict[str, str],
    config_json_path: Path,
) -> str:
    """Expand SONATA manifest tokens and return an absolute filesystem path."""
    expanded = os.path.expanduser(_substitute_sonata_tokens(str(path_value), manifest))
    path = Path(expanded)
    if not path.is_absolute():
        path = (config_json_path.parent / path).resolve()
    return str(path)


def load_sonata_population_layer_labels(
    node_types_csv_path: Union[str, Path],
    nodes_h5_path: Union[str, Path],
    population_name: str = 'v1',
    default_label: str = 'Unknown',
) -> np.ndarray:
    """Load one layer label per node from SONATA ``node_types`` and ``nodes`` files."""
    node_types_df = pd.read_csv(node_types_csv_path, sep=r"\s+")
    if 'node_type_id' not in node_types_df.columns:
        raise ValueError("node_types CSV must contain 'node_type_id'.")
    if 'layer' not in node_types_df.columns:
        raise ValueError("node_types CSV must contain 'layer'.")

    layer_series = (
        node_types_df[['node_type_id', 'layer']]
        .drop_duplicates(subset='node_type_id', keep='first')
        .set_index('node_type_id')['layer']
    )

    with h5py.File(nodes_h5_path, 'r') as f:
        node_id_key = f'nodes/{population_name}/node_id'
        node_type_key = f'nodes/{population_name}/node_type_id'
        if node_id_key not in f or node_type_key not in f:
            raise ValueError(
                f"nodes file must contain '{node_id_key}' and '{node_type_key}'."
            )
        node_ids = np.asarray(f[node_id_key][:])
        node_type_ids = np.asarray(f[node_type_key][:])

    sort_idx = np.argsort(node_ids)
    node_type_ids = node_type_ids[sort_idx]

    layer_labels = layer_series.reindex(node_type_ids).fillna(default_label)
    return layer_labels.astype(str).to_numpy()


V1_CANONICAL_LAYERS: Tuple[str, ...] = ("L1", "L23", "L4", "L5", "L6")


def normalize_v1_layer_label(label: Union[str, int, float]) -> str:
    """Normalize V1 layer labels such as ``L2/3`` or ``23`` into ``L23``."""
    text = str(label).strip().upper().replace(" ", "")
    if not text:
        raise ValueError("Layer label must be non-empty.")

    if text.startswith("LAYER"):
        text = text[5:]
    if text.startswith("L"):
        text = text[1:]
    text = text.replace("-", "/").replace("\\", "/")

    if text in {"1"}:
        return "L1"
    if text in {"2/3", "23"}:
        return "L23"
    if text in {"4"}:
        return "L4"
    if text in {"5"}:
        return "L5"
    if text in {"6"}:
        return "L6"

    raise ValueError(
        f"Unsupported V1 layer label: {label!r}. "
        f"Expected one of {', '.join(V1_CANONICAL_LAYERS)} or aliases such as L2/3."
    )


def parse_included_v1_layers(layer_spec: Optional[str]) -> Tuple[str, ...]:
    """Parse a comma-separated layer selection string into canonical V1 layer labels."""
    if layer_spec is None:
        return V1_CANONICAL_LAYERS

    raw_parts = [part.strip() for part in str(layer_spec).split(",")]
    parts = [part for part in raw_parts if part]
    if not parts:
        return V1_CANONICAL_LAYERS

    canonical_layers: List[str] = []
    for part in parts:
        canonical = normalize_v1_layer_label(part)
        if canonical not in canonical_layers:
            canonical_layers.append(canonical)
    return tuple(canonical_layers)


def filter_neuron_indices_by_v1_layers(
    candidate_indices: np.ndarray,
    layer_labels: Sequence[str],
    included_layers: Optional[str],
) -> np.ndarray:
    """Restrict candidate neuron indices to the requested canonical V1 layers."""
    candidate_indices = np.asarray(candidate_indices, dtype=np.int32)
    layer_array = np.asarray(layer_labels, dtype=object)
    if layer_array.shape[0] == 0:
        return candidate_indices
    max_candidate_index = -1 if candidate_indices.size == 0 else int(candidate_indices.max())
    if layer_array.shape[0] <= max_candidate_index:
        raise ValueError("layer_labels length does not match network neuron indexing.")

    selected_layers = parse_included_v1_layers(included_layers)
    canonical_layer_array = np.asarray(
        [normalize_v1_layer_label(label) for label in layer_array],
        dtype=object,
    )
    layer_mask = np.isin(canonical_layer_array[candidate_indices], np.asarray(selected_layers, dtype=object))
    return candidate_indices[layer_mask]


def format_neuron_subset_description(
    neuron_selection: str,
    neuron_layers: Optional[str],
) -> str:
    """Format a concise text description for population/layer neuron filters."""
    selected_layers = parse_included_v1_layers(neuron_layers)
    if selected_layers == V1_CANONICAL_LAYERS:
        layer_text = "all_layers"
    else:
        layer_text = ",".join(
            "L2/3" if layer == "L23" else layer
            for layer in selected_layers
        )
    return f"{neuron_selection}, layers={layer_text}"


def create_edge_data(
    num_neurons: int,
    connection_prob: float = 0.1,
    weight_range: Tuple[float, float] = (-100.0, 100.0),
    delay_range: Tuple[float, float] = (1.0, 2.0),
    self_connections: bool = False,
    num_receptor_types: int = 4,
    random_seed: int = 0
) -> Dict[str, List[float]]:
    """Generate seeded random BMTK/NEST connectivity.

    Weights are in pA, delays in ms and receptor indices are one-based.
    Return source/target IDs, weights, delays, synapse counts and effective weights.
    """
    np.random.seed(random_seed)
    if self_connections:
        source_ids, target_ids = np.meshgrid(np.arange(num_neurons), np.arange(num_neurons), indexing='ij')
    else:
        source_ids, target_ids = np.meshgrid(np.arange(num_neurons), np.arange(num_neurons), indexing='ij')
        mask = source_ids != target_ids
        source_ids = source_ids[mask]
        target_ids = target_ids[mask]

    source_ids = source_ids.flatten()
    target_ids = target_ids.flatten()

    connection_mask = np.random.random(len(source_ids)) < connection_prob
    connected_sources = source_ids[connection_mask]
    connected_targets = target_ids[connection_mask]

    num_connections = len(connected_sources)
    synapses_per_conn = np.random.randint(1, 7, size=num_connections)

    source_node_ids = np.repeat(connected_sources, synapses_per_conn)
    target_node_ids = np.repeat(connected_targets, synapses_per_conn)

    num_synapses = len(source_node_ids)
    weights = np.random.uniform(weight_range[0], weight_range[1], size=num_synapses)
    delays = np.random.uniform(delay_range[0], delay_range[1], size=num_synapses)
    nsyns = np.ones(num_synapses)
    syn_weights = weights * nsyns
    receptor_types = np.random.randint(1, num_receptor_types + 1, size=num_synapses)

    edge_data = {
        'source_node_ids': source_node_ids.tolist(),
        'target_node_ids': target_node_ids.tolist(),
        'weights': weights.tolist(),
        'delays': delays.tolist(),
        'nsyns': nsyns.tolist(),
        'syn_weights': syn_weights.tolist(),
        'receptor_types': receptor_types.tolist()
    }

    return edge_data


def _extract_effective_sparse_linear_weights(conn) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return effective sparse weights and their source/target indices."""
    raw_weight = np.asarray(conn.weight.value['weight'])
    sign = np.asarray(conn.sign)
    effective_weight = np.abs(raw_weight) * sign

    indices = np.asarray(conn.spar_mat.indices, dtype=np.int64)
    indptr = np.asarray(conn.spar_mat.indptr, dtype=np.int64)
    sources = np.repeat(np.arange(indptr.size - 1, dtype=np.int64), np.diff(indptr))

    if not (effective_weight.shape[0] == indices.shape[0] == sources.shape[0]):
        raise ValueError("SparseLinear weight/state shape mismatch.")
    return effective_weight, sources, indices


def _layer_sort_key(label: str) -> Tuple[int, str]:
    normalized = str(label).strip()
    priority = {
        'L1': 1,
        'L2': 2,
        'L23': 3,
        'L2/3': 3,
        'L4': 4,
        'L5': 5,
        'L6': 6,
    }
    return priority.get(normalized, 999), normalized


def save_network_edge_weight_distribution_plots(
    network,
    output_dir: Union[str, Path],
    artifact_tag: Union[int, str],
    layer_labels: Optional[Sequence[str]] = None,
    layer_group_mode: str = 'target',
    bins: int = 100,
    percentile_xlim: float = 99.5,
    max_cols: int = 3,
) -> Dict[str, str]:
    """Save total and layer-grouped edge-weight histograms for one network."""
    import math
    import matplotlib.pyplot as plt

    if layer_group_mode not in {'source', 'target'}:
        raise ValueError("layer_group_mode must be 'source' or 'target'.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = sanitize_artifact_tag(artifact_tag)

    recurrent_conn = getattr(network, 'recurrent_conn', {}) or {}
    if not recurrent_conn:
        raise ValueError("network.recurrent_conn is empty; no recurrent edge weights available.")

    layer_arr = None if layer_labels is None else np.asarray(layer_labels, dtype=object)
    weight_chunks: List[np.ndarray] = []
    per_layer_chunks: Dict[str, List[np.ndarray]] = {}

    for _, conn in sorted(recurrent_conn.items()):
        weights, sources, targets = _extract_effective_sparse_linear_weights(conn)
        if weights.size == 0:
            continue
        weight_chunks.append(weights)

        if layer_arr is None:
            continue

        edge_indices = targets if layer_group_mode == 'target' else sources
        if np.any(edge_indices >= layer_arr.shape[0]):
            raise ValueError("layer_labels length does not match network neuron indexing.")

        edge_layers = layer_arr[edge_indices]
        unique_layers = np.unique(edge_layers)
        for layer_name in unique_layers:
            mask = edge_layers == layer_name
            if not np.any(mask):
                continue
            per_layer_chunks.setdefault(str(layer_name), []).append(weights[mask])

    if not weight_chunks:
        raise ValueError("No recurrent edge weights found in network.")

    all_weights = np.concatenate(weight_chunks)
    finite_weights = all_weights[np.isfinite(all_weights)]
    if finite_weights.size == 0:
        raise ValueError("All recurrent edge weights are non-finite.")

    abs_weights = np.abs(finite_weights)
    x_limit = float(np.percentile(abs_weights, percentile_xlim))
    if not np.isfinite(x_limit) or x_limit <= 0:
        x_limit = float(np.max(abs_weights)) if abs_weights.size else 1.0
    if x_limit <= 0:
        x_limit = 1.0
    x_range = (-x_limit, x_limit)

    total_path = output_dir / f'{safe_tag}_edge_weight_distribution_total.png'
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(finite_weights, bins=bins, color='tab:blue', alpha=0.85)
    ax.axvline(0.0, color='black', linestyle='--', linewidth=1)
    ax.set_xlim(*x_range)
    ax.set_xlabel('Effective edge weight')
    ax.set_ylabel('Count')
    ax.set_title(f'Edge Weight Distribution: {artifact_tag} (n={finite_weights.size})')
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(total_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    saved_paths = {'total': str(total_path)}

    if per_layer_chunks:
        layer_names = sorted(per_layer_chunks.keys(), key=_layer_sort_key)
        layer_weights = {
            layer_name: np.concatenate(chunks)
            for layer_name, chunks in per_layer_chunks.items()
            if chunks
        }
        layer_names = [layer_name for layer_name in layer_names if layer_name in layer_weights]

        if layer_names:
            ncols = min(max_cols, len(layer_names))
            nrows = int(math.ceil(len(layer_names) / max(ncols, 1)))
            fig, axes = plt.subplots(
                nrows,
                ncols,
                figsize=(5 * ncols, 3.8 * nrows),
                sharex=True,
                sharey=True,
                squeeze=False,
            )
            axes_flat = axes.ravel()
            for ax, layer_name in zip(axes_flat, layer_names):
                weights = layer_weights[layer_name]
                finite_layer_weights = weights[np.isfinite(weights)]
                ax.hist(finite_layer_weights, bins=bins, color='tab:orange', alpha=0.85)
                ax.axvline(0.0, color='black', linestyle='--', linewidth=1)
                ax.set_xlim(*x_range)
                ax.set_title(f'{layer_group_mode.capitalize()} {layer_name} (n={finite_layer_weights.size})')
                ax.grid(True, alpha=0.25)
            for ax in axes_flat[len(layer_names):]:
                ax.axis('off')
            fig.supxlabel('Effective edge weight')
            fig.supylabel('Count')
            fig.suptitle(f'Edge Weight Distribution by {layer_group_mode.capitalize()} Layer: {artifact_tag}')
            fig.tight_layout()
            layer_path = output_dir / f'{safe_tag}_edge_weight_distribution_by_{layer_group_mode}_layer.png'
            fig.savefig(layer_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            saved_paths['by_layer'] = str(layer_path)

    return saved_paths


def nest_delay_round(
    delay_ms: Union[float, np.ndarray],
    resolution_ms: float
) -> Union[int, np.ndarray]:
    """Convert millisecond delays to at least one time step using round-half-up.

    Round division noise before floor(delay_ms / resolution_ms + 0.5).
    Reference: NEST Time::ld_round(), nestkernel/nest_time.cpp.
    """
    # Convert delay to steps (floating point)
    steps_float = delay_ms / resolution_ms

    # Round division noise before applying NEST delay quantization.
    steps_float = np.round(steps_float, 10)

    # Apply NEST round-half-up quantization: floor(x + 0.5).
    steps = np.floor(steps_float + 0.5).astype(np.int32)

    # NEST requires minimum delay of 1 step
    steps = np.maximum(steps, 1)

    return steps
