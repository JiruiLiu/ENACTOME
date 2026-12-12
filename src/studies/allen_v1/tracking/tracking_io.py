from __future__ import annotations
import jax
from enactome.core import SynapseParams
from enactome.dynamics import simulate_activity_features_stateful
from enactome.studies.allen_v1.tracking.model import TrackingNetwork

def make_stateful_simulation_fn(network: TrackingNetwork):
    return jax.jit(lambda weights, batch, state: simulate_activity_features_stateful(SynapseParams(weights=weights), network.constants, network.spec, batch, state))
