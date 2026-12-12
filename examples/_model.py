"""Four-cell demonstration network with illustrative parameters."""
import numpy as np
import jax.numpy as jnp
from scipy.sparse import csr_matrix

from enactome.core import (
    CSRTripletData, ProcessedPopulationData, ProcessedConnectivityData,
    ProcessedGLIF3NetworkData, SimulationSpec, SynapseParams, WindowBatch,
)
from enactome.dynamics import compute_glif_constants
from enactome.sonata import preprocess_population_arrays
from enactome.weights import build_fused_csr_spec, merge_csr_specs


def build_demo():
    cell = dict(V_m=-65., V_th=-50., g=10., E_L=-65., C_m=200.,
                V_reset=-65., t_ref=2., asc_init=[0., 0.],
                asc_decay=[0.1, 0.01], asc_amps=[-10., -2.], tau_syn=[5.])
    population = ProcessedPopulationData(*preprocess_population_arrays([cell] * 4))

    def triplet(weights, rows, columns, shape):
        matrix = csr_matrix((weights, (rows, columns)), shape=shape, dtype=np.float32)
        return CSRTripletData(matrix.data, matrix.indices, matrix.indptr, matrix.shape)

    recurrent = {(1, 0): triplet([30.] * 4, [0, 1, 2, 3], [1, 2, 3, 0], (4, 4))}
    virtual = {(2, 0): triplet([180.] * 4, [0] * 4, list(range(4)), (1, 4))}
    connectivity = ProcessedConnectivityData(4, 1, 1, 2, recurrent, virtual, [0])
    processed = ProcessedGLIF3NetworkData(population, connectivity, None)
    constants = compute_glif_constants(processed, dt_ms=1.)
    recurrent_csr = build_fused_csr_spec(
        recurrent, {}, prefix=("network", "recurrent"), num_sources=4,
        num_targets=4, num_receptors=1, max_delay=1,
    )
    virtual_csr = build_fused_csr_spec(
        virtual, {}, prefix=("network", "virtual"), num_sources=1,
        num_targets=4, num_receptors=1, max_delay=2,
    )
    csr = merge_csr_specs(recurrent_csr, virtual_csr)
    spec = SimulationSpec(
        csr_shape=csr.shape, csr_indptr=csr.indptr, csr_cols=csr.cols,
        num_virtual_sources=1, sample_neuron_indices=jnp.arange(4),
        frame_step_index=jnp.zeros(1, dtype=jnp.int32), frame_counts=jnp.ones(1),
        total_steps=1, warmup_steps=0, frames_per_window=1, temporal_context_bins=1,
        rate_filter_alpha=0., dt_sec=0.001, rate_scale=1.,
        max_events=64, edge_block_size=64, bptt_truncate_steps=0,
    )
    return SynapseParams(csr.data), constants, spec


def input_window(start_step, steps):
    active = (np.arange(start_step, start_step + steps) % 5) == 0
    return WindowBatch(
        jnp.asarray(np.where(active, 0, -1)[None, :, None], dtype=jnp.int32),
        jnp.asarray(active[None, :, None], dtype=jnp.float32),
        jnp.asarray(active[None, :], dtype=jnp.int32),
    )
