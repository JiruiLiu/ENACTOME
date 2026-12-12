"""Public API for the pure JAX/Pallas GLIF3 simulation toolkit."""

from __future__ import annotations

from enactome.core import (
    CSRTripletData,
    GlifConstants,
    ProcessedConnectivityData,
    ProcessedGLIF3NetworkData,
    ProcessedPopulationData,
    ProcessedVirtualPopulationData,
    ScheduleStep,
    SimulationSpec,
    CSRSpec,
    WindowBatch,
    SynapseParams,
    TrainState,
    auto_event_capacity,
    empty_csr_spec,
)
from enactome.dynamics import (
    apply_event_csr,
    build_events,
    compute_glif_constants,
    glif_step,
    simulate_activity_features,
)
from enactome.inputs import (
    add_events_to_dense_input,
    build_spike_cache,
    build_window_events,
    event_steps,
    event_rows,
    resolve_virtual_maps,
    events_to_table,
)
from enactome.weights import merge_csr_specs, build_fused_csr_spec
from enactome.simulation import (
    SimulationWriter, StreamState, WindowResult, detach_state,
    simulate_long, simulate_window, start_stream,
)
from enactome.training import apply_sgd_update, clip_grads_by_global_norm, make_loss_fn, make_train_step, tree_l2_norm


__all__ = [
    "CSRTripletData",
    "GlifConstants",
    "ProcessedConnectivityData",
    "ProcessedGLIF3NetworkData",
    "ProcessedPopulationData",
    "ProcessedVirtualPopulationData",
    "ScheduleStep",
    "SimulationSpec",
    "CSRSpec",
    "WindowBatch",
    "SynapseParams",
    "TrainState",
    "SimulationWriter",
    "StreamState",
    "WindowResult",
    "detach_state",
    "simulate_long",
    "simulate_window",
    "start_stream",
    "add_events_to_dense_input",
    "apply_sgd_update",
    "apply_event_csr",
    "auto_event_capacity",
    "merge_csr_specs",
    "build_fused_csr_spec",
    "build_events",
    "build_spike_cache",
    "build_window_events",
    "compute_glif_constants",
    "empty_csr_spec",
    "glif_step",
    "clip_grads_by_global_norm",
    "make_loss_fn",
    "make_train_step",
    "event_steps",
    "event_rows",
    "resolve_virtual_maps",
    "simulate_activity_features",
    "events_to_table",
    "tree_l2_norm",
]

