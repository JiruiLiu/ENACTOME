from __future__ import annotations
import hashlib
import json
import os
import pickle
from enactome.sonata import _load_payload
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import numpy as np
from enactome.core import CSRTripletData

@dataclass(frozen=True)
class ShuffleStats:
    source_cache: str
    output_cache: str
    seed: int
    intervention: str
    mapping_scope: str
    neuron_count: int
    recurrent_nnz: int
    virtual_nnz: int
    recurrent_keys: tuple[str, ...]
    fixed_points_in_target_maps: int
    original_self_loops: int
    shuffled_self_loops: int
    original_recurrent_sha256: str
    shuffled_recurrent_sha256: str
INTERVENTION_GLOBAL_DEGREE = 'global_degree_preserving_target_shuffle_self_loop_free'

def _triplet_sha256(triplets: dict[tuple[int, int], CSRTripletData]) -> str:
    digest = hashlib.sha256()
    for key in sorted(triplets):
        triplet = triplets[key]
        digest.update(np.asarray(key, dtype=np.int32).tobytes())
        for values in (triplet.data, triplet.indices, triplet.indptr):
            array = np.ascontiguousarray(np.asarray(values))
            digest.update(str(array.dtype).encode('ascii'))
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(array.view(np.uint8))
    return digest.hexdigest()

def _self_loop_count(triplets: dict[tuple[int, int], CSRTripletData], neuron_count: int) -> int:
    total = 0
    source_ids = np.arange(int(neuron_count), dtype=np.int32)
    for triplet in triplets.values():
        row_counts = np.diff(np.asarray(triplet.indptr, dtype=np.int64))
        if not np.any(row_counts):
            continue
        sources = np.repeat(source_ids, row_counts)
        total += int(np.count_nonzero(np.asarray(triplet.indices, dtype=np.int32) == sources))
    return int(total)

def _repair_self_loops(targets: np.ndarray, indptr: np.ndarray, neuron_count: int, rng: np.random.Generator) -> int:
    """Remove self-loops by swapping endpoints while preserving their multiset.

    Accept swaps only when both endpoints differ from their source rows; use a
    deterministic partner scan if random search fails.
    """
    values = np.asarray(targets, dtype=np.int32)
    row_ptr = np.asarray(indptr, dtype=np.int64)
    if values.size == 0:
        return 0
    row_counts = np.diff(row_ptr)
    sources = np.repeat(np.arange(int(neuron_count), dtype=np.int32), row_counts)
    bad = np.flatnonzero(values == sources)
    if bad.size == 0:
        return 0
    edge_count = int(values.size)
    for position_value in bad.tolist():
        position = int(position_value)
        if values[position] != sources[position]:
            continue
        partner = -1
        for _ in range(256):
            candidate = int(rng.integers(0, edge_count))
            if candidate == position:
                continue
            if values[candidate] == sources[position]:
                continue
            if values[position] == sources[candidate]:
                continue
            partner = candidate
            break
        if partner < 0:
            for candidate in range(edge_count):
                if candidate == position:
                    continue
                if values[candidate] == sources[position]:
                    continue
                if values[position] == sources[candidate]:
                    continue
                partner = candidate
                break
        if partner < 0:
            raise RuntimeError('could not repair a self-loop without changing the endpoint multiset')
        values[position], values[partner] = (values[partner], values[position])
    remaining = int(np.count_nonzero(values == sources))
    if remaining:
        raise RuntimeError(f'self-loop repair left {remaining} self-loops')
    return int(bad.size)

def shuffle_recurrent_triplets_global_degree(triplets: dict[tuple[int, int], CSRTripletData], neuron_count: int, *, seed: int) -> tuple[dict[tuple[int, int], CSRTripletData], int, int]:
    """Shuffle targets across all buckets while preserving total in/out degree."""
    rng = np.random.default_rng(int(seed))
    keys = sorted(triplets)
    sizes = [int(np.asarray(triplets[key].indices).size) for key in keys]
    all_targets = np.concatenate([np.asarray(triplets[key].indices, dtype=np.int32) for key in keys])
    rng.shuffle(all_targets)
    output: dict[tuple[int, int], CSRTripletData] = {}
    original_self_loops = _self_loop_count(triplets, int(neuron_count))
    repaired_self_loops = 0
    offset = 0
    for key, size in zip(keys, sizes, strict=True):
        triplet = triplets[key]
        targets = all_targets[offset:offset + size].copy()
        offset += size
        repaired_self_loops += _repair_self_loops(targets, np.asarray(triplet.indptr, dtype=np.int32), int(neuron_count), rng)
        output[key] = CSRTripletData(data=np.asarray(triplet.data, dtype=np.float32), indices=targets, indptr=np.asarray(triplet.indptr, dtype=np.int32).copy(), shape=tuple((int(value) for value in triplet.shape)))
    return (output, int(original_self_loops), int(repaired_self_loops))

def _weight_moments(values: np.ndarray) -> tuple[int, float, float, int, int, int]:
    array = np.asarray(values, dtype=np.float64)
    return (int(array.size), float(np.sum(array, dtype=np.float64)), float(np.sum(np.square(array), dtype=np.float64)), int(np.count_nonzero(array > 0.0)), int(np.count_nonzero(array < 0.0)), int(np.count_nonzero(array == 0.0)))

def _same_weight_marginals(left: np.ndarray, right: np.ndarray) -> bool:
    """Check permutation-preserved float32 weights without order-sensitive equality."""
    left_moments = _weight_moments(left)
    right_moments = _weight_moments(right)
    if left_moments[0] != right_moments[0] or left_moments[3:] != right_moments[3:]:
        return False
    return bool(np.isclose(left_moments[1], right_moments[1], rtol=1e-12, atol=1e-07) and np.isclose(left_moments[2], right_moments[2], rtol=1e-12, atol=1e-07))

def _validate_rewiring(original: dict[tuple[int, int], CSRTripletData], shuffled: dict[tuple[int, int], CSRTripletData], neuron_count: int, intervention: str) -> None:
    if sorted(original) != sorted(shuffled):
        raise ValueError('shuffle changed recurrent bucket keys')
    original_total_in = np.zeros(int(neuron_count), dtype=np.int64)
    shuffled_total_in = np.zeros(int(neuron_count), dtype=np.int64)
    for key in sorted(original):
        left = original[key]
        right = shuffled[key]
        if left.shape != right.shape or left.data.size != right.data.size:
            raise ValueError(f'shuffle changed shape or nnz for bucket {key}')
        if not _same_weight_marginals(left.data, right.data):
            raise ValueError(f'shuffle changed weight marginals for bucket {key}')
        if np.any(np.asarray(right.indices) < 0) or np.any(np.asarray(right.indices) >= int(neuron_count)):
            raise ValueError(f'shuffle produced out-of-range targets for bucket {key}')
        left_out = np.diff(np.asarray(left.indptr, dtype=np.int64))
        right_out = np.diff(np.asarray(right.indptr, dtype=np.int64))
        left_in = np.bincount(np.asarray(left.indices, dtype=np.int32), minlength=int(neuron_count))
        right_in = np.bincount(np.asarray(right.indices, dtype=np.int32), minlength=int(neuron_count))
        original_total_in += left_in
        shuffled_total_in += right_in
        if not np.array_equal(left_out, right_out):
            raise ValueError(f'global-degree shuffle changed source rows in {key}')
    if intervention == INTERVENTION_GLOBAL_DEGREE and (not np.array_equal(original_total_in, shuffled_total_in)):
        raise ValueError('global-degree shuffle changed total target in-degree identity')
    if _self_loop_count(shuffled, int(neuron_count)):
        raise ValueError('shuffle contains recurrent self-loops')

def make_shuffled_bundle(source_bundle: dict[str, Any], *, seed: int, intervention: str=INTERVENTION_GLOBAL_DEGREE) -> tuple[dict[str, Any], ShuffleStats]:
    if intervention != INTERVENTION_GLOBAL_DEGREE:
        raise ValueError('Only degree-preserving recurrent rewiring is supported.')
    processed = source_bundle['processed_data']
    connectivity = processed.connectivity
    neuron_count = int(processed.population.num_neurons)
    if neuron_count != int(np.asarray(source_bundle['layer_labels']).size):
        raise ValueError('cache neuron metadata is not aligned with population size')
    original = connectivity.csr_triplets
    shuffled, original_self_loops, repaired_self_loops = shuffle_recurrent_triplets_global_degree(original, neuron_count, seed=int(seed))
    _validate_rewiring(original, shuffled, neuron_count, intervention)
    shuffled_self_loops = _self_loop_count(shuffled, neuron_count)
    mapping_scope = 'all_recurrent_target_endpoints_across_all_buckets'
    metadata = {'intervention': intervention, 'constraints': ['exact per-neuron total in-degree and total out-degree', 'exact per-source delay/receptor out-degree profile', 'exact bucket edge counts and weight arrays', 'LGN and BKG virtual connectivity unchanged', 'self-loop-free endpoint assignment'], 'destroyed_structure': ['bucket-specific target in-degree profiles', 'target receptor/delay composition', 'distance, layer and excitatory/inhibitory motifs', 'weight/delay/receptor to target identity association'], 'repaired_self_loops': int(repaired_self_loops), 'seed': int(seed)}
    fixed_point_stat = -1
    shuffled_processed = type(processed)(population=processed.population, connectivity=type(connectivity)(num_neurons=connectivity.num_neurons, num_receptors=connectivity.num_receptors, recurrent_max_delay=connectivity.recurrent_max_delay, virtual_max_delay=connectivity.virtual_max_delay, csr_triplets=shuffled, virtual_csr_triplets=connectivity.virtual_csr_triplets, virtual_id_list=connectivity.virtual_id_list), virtual_population=processed.virtual_population)
    output_bundle = dict(source_bundle)
    output_bundle['processed_data'] = shuffled_processed
    output_bundle['shuffle_metadata'] = metadata
    stats = ShuffleStats(source_cache='', output_cache='', seed=int(seed), intervention=str(intervention), mapping_scope=mapping_scope, neuron_count=neuron_count, recurrent_nnz=int(sum((np.asarray(t.data).size for t in original.values()))), virtual_nnz=int(sum((np.asarray(t.data).size for t in connectivity.virtual_csr_triplets.values()))), recurrent_keys=tuple((str(key) for key in sorted(original))), fixed_points_in_target_maps=fixed_point_stat, original_self_loops=int(original_self_loops), shuffled_self_loops=int(shuffled_self_loops), original_recurrent_sha256=_triplet_sha256(original), shuffled_recurrent_sha256=_triplet_sha256(shuffled))
    return (output_bundle, stats)

def write_shuffled_cache(source: Path, output: Path, *, seed: int, intervention: str=INTERVENTION_GLOBAL_DEGREE) -> ShuffleStats:
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if source == output:
        raise ValueError('source and output caches must be different')
    with source.open('rb') as handle:
        source_bundle = _load_payload(handle)
    if not isinstance(source_bundle, dict) or 'processed_data' not in source_bundle:
        raise ValueError('source cache does not contain a processed_data bundle')
    shuffled_bundle, stats = make_shuffled_bundle(source_bundle, seed=int(seed), intervention=str(intervention))
    stats = ShuffleStats(**{**asdict(stats), 'source_cache': str(source), 'output_cache': str(output)})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='wb', prefix=f'.{output.name}.', suffix='.tmp', dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        pickle.dump(shuffled_bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(output)
    audit_path = output.with_suffix('.audit.json')
    audit_tmp = audit_path.with_name(f'.{audit_path.name}.{os.getpid()}.tmp')
    audit_tmp.write_text(json.dumps(asdict(stats), indent=2, sort_keys=True) + '\n', encoding='utf-8')
    audit_tmp.replace(audit_path)
    return stats
