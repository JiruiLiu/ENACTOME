from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import jax
import jax.numpy as jnp
import numpy as np
from enactome.core import GlifConstants, NetworkBundle, SimulationSpec
from enactome.dynamics import compute_glif_constants
from enactome.inputs import build_bundle
from enactome.weights import build_fused_csr_spec, merge_csr_specs
from enactome.studies.allen_v1.tracking.environment import TrackingConfig

@jax.tree_util.register_pytree_node_class
@dataclass
class TrackingParams:
    synapse_weights: jnp.ndarray

    def tree_flatten(self):
        return ((self.synapse_weights,), None)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

@dataclass(frozen=True)
class TrackingNetwork:
    bundle: NetworkBundle
    constants: GlifConstants
    spec: SimulationSpec
    initial_params: TrackingParams
    recurrent_nnz: int
    l5e_indices: np.ndarray
    total_l5e_neurons: int

def select_l5e_indices(bundle: NetworkBundle, *, sample_size: Optional[int]=4096, seed: int=0, explicit_indices: Optional[np.ndarray]=None) -> np.ndarray:
    layers = np.asarray(bundle.layer_labels, dtype=str)
    mask = (layers == 'L5') & np.asarray(bundle.is_excitatory, dtype=bool)
    indices = np.flatnonzero(mask).astype(np.int32)
    if indices.size == 0:
        raise ValueError('The processed network does not contain L5 excitatory neurons')
    if explicit_indices is not None:
        selected = np.asarray(explicit_indices, dtype=np.int32)
        if selected.ndim != 1 or selected.size == 0:
            raise ValueError('explicit L5e indices must be a non-empty vector')
        if np.unique(selected).size != selected.size:
            raise ValueError('explicit L5e indices must be unique')
        if sample_size is not None and selected.size != int(sample_size):
            raise ValueError('explicit L5e indices do not match readout_neurons')
        if not np.all(np.isin(selected, indices)):
            raise ValueError('explicit L5e indices contain non-L5-excitatory neurons')
        return np.sort(selected).astype(np.int32)
    if sample_size is not None and int(sample_size) < indices.size:
        if int(sample_size) <= 0:
            raise ValueError('sample_size must be positive or None')
        rng = np.random.default_rng(int(seed))
        indices = np.sort(rng.choice(indices, size=int(sample_size), replace=False)).astype(np.int32)
    return indices

def _frame_partition(total_steps: int, frame_count: int) -> tuple[np.ndarray, np.ndarray]:
    total_steps = int(total_steps)
    frame_count = int(frame_count)
    if total_steps <= 0 or frame_count <= 0 or frame_count > total_steps:
        raise ValueError('frame partition requires 0 < frame_count <= total_steps')
    edges = np.round(np.linspace(0, total_steps, frame_count + 1)).astype(np.int32)
    starts = edges[:-1]
    ends = np.maximum(edges[1:], starts + 1)
    ends[-1] = total_steps
    step_index = np.full((total_steps,), -1, dtype=np.int32)
    counts = np.empty((frame_count,), dtype=np.float32)
    for frame_idx, (start, end) in enumerate(zip(starts, ends)):
        step_index[int(start):int(end)] = int(frame_idx)
        counts[frame_idx] = float(int(end) - int(start))
    if np.any(step_index < 0):
        raise ValueError('frame partition left simulation steps unassigned')
    return (step_index, counts)

def build_tracking_simulation_spec(tracking_config: TrackingConfig, constants: GlifConstants, *, csr_shape: Tuple[int, int], csr_indptr: jnp.ndarray, csr_cols: jnp.ndarray, num_virtual_sources: int, l5e_indices: np.ndarray, dt_ms: float, max_events: int, edge_block_size: int, surrogate_gradient_scale: float, rate_filter_tau_ms: float=50.0, numerical_quantum: float=0.0) -> SimulationSpec:
    if float(rate_filter_tau_ms) <= 0.0:
        raise ValueError('rate_filter_tau_ms must be positive')
    if float(numerical_quantum) < 0.0:
        raise ValueError('numerical_quantum must be non-negative')
    total_steps = int(round(tracking_config.duration_sec * 1000.0 / float(dt_ms)))
    control_frames = int(tracking_config.control_steps)
    frame_step_index, frame_counts = _frame_partition(total_steps, control_frames)
    return SimulationSpec(csr_shape=(int(csr_shape[0]), int(csr_shape[1])), csr_indptr=csr_indptr, csr_cols=csr_cols, num_virtual_sources=int(num_virtual_sources), sample_neuron_indices=jnp.asarray(l5e_indices, dtype=jnp.int32), frame_step_index=jnp.asarray(frame_step_index, dtype=jnp.int32), frame_counts=jnp.asarray(frame_counts, dtype=jnp.float32), total_steps=int(total_steps), warmup_steps=0, frames_per_window=control_frames, temporal_context_bins=1, rate_filter_alpha=float(np.exp(-float(dt_ms) / float(rate_filter_tau_ms))), dt_sec=float(dt_ms) / 1000.0, rate_scale=100.0, max_events=int(max_events), edge_block_size=int(edge_block_size), surrogate_gradient_scale=float(surrogate_gradient_scale), numerical_quantum=float(numerical_quantum))

def build_tracking_network(*, cache_file: Path, model_config_path: Path, tracking_config: TrackingConfig, dt_ms: float=1.0, max_events: int=262144, edge_block_size: int=128, readout_neurons: Optional[int]=4096, surrogate_gradient_scale: float=0.05, rate_filter_tau_ms: float=50.0, numerical_quantum: float=0.0, seed: int=0, l5e_indices: Optional[np.ndarray]=None) -> TrackingNetwork:
    bundle = build_bundle(Path(cache_file).expanduser().resolve(), Path(model_config_path).expanduser().resolve())
    processed = bundle.processed_data
    if int(processed.population.num_neurons) != 230924:
        raise ValueError(f'Visual tracking requires the complete 230,924-neuron V1 cache; received {processed.population.num_neurons}')
    constants = compute_glif_constants(processed, dt_ms=float(dt_ms))
    recurrent = build_fused_csr_spec(processed.connectivity.csr_triplets, {}, prefix=('network', 'recurrent_conn'), num_sources=processed.population.num_neurons, num_targets=processed.population.num_neurons, num_receptors=processed.connectivity.num_receptors, max_delay=processed.connectivity.recurrent_max_delay)
    virtual = build_fused_csr_spec(processed.connectivity.virtual_csr_triplets, {}, prefix=('network', 'virtual_conn'), num_sources=len(processed.connectivity.virtual_id_list), num_targets=processed.population.num_neurons, num_receptors=processed.connectivity.num_receptors, max_delay=processed.connectivity.virtual_max_delay)
    fused = merge_csr_specs(recurrent, virtual)
    total_l5e_neurons = int(np.count_nonzero((np.asarray(bundle.layer_labels, dtype=str) == 'L5') & np.asarray(bundle.is_excitatory, dtype=bool)))
    l5e_indices = select_l5e_indices(bundle, sample_size=readout_neurons, seed=int(seed), explicit_indices=l5e_indices)
    spec = build_tracking_simulation_spec(tracking_config, constants, csr_shape=fused.shape, csr_indptr=fused.indptr, csr_cols=fused.cols, num_virtual_sources=len(processed.connectivity.virtual_id_list), l5e_indices=l5e_indices, dt_ms=float(dt_ms), max_events=int(max_events), edge_block_size=int(edge_block_size), surrogate_gradient_scale=float(surrogate_gradient_scale), rate_filter_tau_ms=float(rate_filter_tau_ms), numerical_quantum=float(numerical_quantum))
    recurrent_nnz = int(recurrent.data.shape[0])
    weights = jnp.asarray(fused.data, dtype=jnp.float32)
    return TrackingNetwork(bundle=bundle, constants=constants, spec=spec,
        initial_params=TrackingParams(synapse_weights=weights), recurrent_nnz=recurrent_nnz,
        l5e_indices=l5e_indices, total_l5e_neurons=total_l5e_neurons)

def motor_features(rate_features: jnp.ndarray, membrane_features: jnp.ndarray) -> jnp.ndarray:
    """Build the normalized L5e feature vector consumed by the GLIF3 controller."""
    rate_features = jnp.asarray(rate_features, dtype=jnp.float32)
    membrane_features = jnp.clip(jnp.asarray(membrane_features, dtype=jnp.float32), -2.0, 2.0)
    rate_scale = jnp.asarray(1.0 / np.sqrt(max(1, int(rate_features.shape[-1]))), dtype=jnp.float32)
    membrane_scale = jnp.asarray(1.0 / np.sqrt(max(1, int(membrane_features.shape[-1]))), dtype=jnp.float32)
    return jnp.concatenate((rate_features * rate_scale, membrane_features * membrane_scale), axis=-1)

def l5e_control_features(rate_features: jnp.ndarray, membrane_features: jnp.ndarray, feature_mode: str) -> jnp.ndarray:
    """Convert raw sampled V1 state to the exact feature tensor seen by motor."""
    mode = str(feature_mode)
    if mode == 'rate':
        width = int(rate_features.shape[-1])
        return motor_features(rate_features, membrane_features)[..., :width]
    if mode == 'rate-membrane':
        return motor_features(rate_features, membrane_features)
    raise ValueError(f'Unsupported feature mode: {mode}')

def simulation_l5e_control_features(simulation, feature_mode: str) -> jnp.ndarray:
    """Apply the shared offline/online transform to one simulation result."""
    return l5e_control_features(simulation.features, simulation.membrane_features, feature_mode)
