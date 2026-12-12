#!/usr/bin/env python
"""Train Allen V1 with Dale-constrained STDP or response-window coactivity.

Project weights and wiring length per target/projection, then evaluate response-derived
orientation maps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _read_cli_option(argv: Sequence[str], option: str) -> Optional[str]:
    for i, arg in enumerate(argv):
        if arg == option and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(option + "="):
            return arg.split("=", 1)[1]
    return None


def _configure_runtime_environment(argv: Sequence[str]) -> None:
    gpu = _read_cli_option(argv, "--gpu")
    if gpu is not None and str(gpu) not in {"", "all"}:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    elif gpu is not None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    xla_memory_env = _read_cli_option(argv, "--xla-memory-env") or "off"
    if str(xla_memory_env) != "off":
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("XLA_CLIENT_MEM_FRACTION", "0.86")
        os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-enactome")


_configure_runtime_environment(sys.argv[1:])

import h5py  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

_JAX_BACKEND_AT_IMPORT = jax.default_backend()
_JAX_DEVICES_AT_IMPORT = tuple(jax.devices())

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


from enactome.paths import PACKAGE_ROOT, OUTPUTS, EXPERIMENT_DATA
CORE = PACKAGE_ROOT
HERE = Path(__file__).resolve().parent

import enactome.api as glif3  # noqa: E402
import enactome.studies.allen_v1.lgn as run_LGN  # noqa: E402
from enactome.core import CSRSpec, ScheduleStep, SynapseParams, WindowBatch  # noqa: E402
from enactome.dynamics import apply_event_updates, build_events, build_step_events, glif_step, initial_state  # noqa: E402
from enactome.inputs import (  # noqa: E402
    build_spike_cache,
    build_window_batch,
    build_window_events,
    resolve_spike_inputs,
    resolve_virtual_maps,
)
from enactome.studies.allen_v1.orientation.stimuli import (  # noqa: E402
    DEFAULT_MODEL_CONFIG,
    generate_bkg_spikes,
    generate_drifting_gratings_movie,
    run_lgn,
    write_v1_config,
    write_wrapper_lgn_config,
)
from enactome.studies.allen_v1.orientation.wiring import (  # noqa: E402
    CsrEdgeTable,
    csr_to_edge_table,
    estimate_length_constant,
    scale_added_edges_to_input_budget,
    wiring_stats,
)
from enactome.studies.allen_v1.orientation.responses import (  # noqa: E402
    TrialBatchData,
    build_batched_trial_data,
    build_op_sim_spec,
    build_response_mask,
    build_recurrent_virtual_csrs,
    interpolate_orientation_field,
    json_default,
    load_selected_node_coords,
    limit_trials_balanced,
    local_orientation_homogeneity,
    local_processed_cache_path,
    make_op_design,
    pinwheel_metrics,
    plot_condition_comparison,
    plot_interpolated_orientation_field,
    plot_orientation_map,
    select_l23e_indices,
    select_train_eval_indices,
    subsample_spread,
    terms_to_float,
)
from enactome.sonata import resolve_sonata_model_paths  # noqa: E402


OUT_ROOT = OUTPUTS / "orientation"
DEFAULT_CACHE = EXPERIMENT_DATA / "orientation" / "initial_reference" / "processed_patch.pkl"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


@dataclass(frozen=True)
class VirtualEdgeTable:
    rows: np.ndarray
    cols: np.ndarray
    data: np.ndarray
    source: np.ndarray
    target: np.ndarray
    delay: np.ndarray
    receptor: np.ndarray
    virtual_id: np.ndarray
    is_added: np.ndarray
    shape: Tuple[int, int]


@dataclass(frozen=True)
class PlasticSelection:
    recurrent_idx: np.ndarray
    virtual_idx: np.ndarray
    recurrent_meta: Dict[str, Any]
    virtual_meta: Dict[str, Any]


@dataclass(frozen=True)
class ProjectionBudgets:
    rec_keys: np.ndarray
    rec_order: np.ndarray
    rec_group_keys: np.ndarray
    rec_group_starts: np.ndarray
    rec_group_counts: np.ndarray
    rec_weight_budget: Dict[int, float]
    rec_weight_budget_values: np.ndarray
    rec_wire_budget: Dict[int, float]
    rec_wire_budget_values: np.ndarray
    virt_keys: np.ndarray
    virt_order: np.ndarray
    virt_group_keys: np.ndarray
    virt_group_starts: np.ndarray
    virt_group_counts: np.ndarray
    virt_weight_budget: Dict[int, float]
    virt_weight_budget_values: np.ndarray
    virt_wire_budget: Dict[int, float]
    virt_wire_budget_values: Optional[np.ndarray]
    virt_wire_values: Optional[np.ndarray]


@dataclass(frozen=True)
class RecurrentCandidatePrior:
    layer_names: List[str]
    layer_codes: np.ndarray
    distance_bin_um: float
    num_distance_bins: int
    max_delay: int
    prior_by_layer: np.ndarray
    prior_by_receptor: np.ndarray
    edge_count_by_layer: np.ndarray
    edge_count_by_receptor: np.ndarray
    delay_counts_by_layer: np.ndarray
    delay_counts_by_receptor_bin: np.ndarray
    delay_counts_by_receptor: np.ndarray


@dataclass(frozen=True)
class DevelopmentalControl:
    progress: float
    lr_recurrent_scale: float
    lr_virtual_scale: float
    recurrent_weight_budget_scale: float
    recurrent_wire_budget_scale: float
    virtual_weight_budget_scale: float
    virtual_wire_budget_scale: float


@dataclass(frozen=True)
class LgnRfCoords:
    path: str
    x_by_node_id: np.ndarray
    y_by_node_id: np.ndarray
    valid_by_node_id: np.ndarray


@dataclass(frozen=True)
class OrganizationState:
    block_by_neuron: np.ndarray
    block_count: int
    grid_nx: int
    grid_nz: int
    block_cell_counts: np.ndarray
    op_cell_mask: np.ndarray
    op_block_cell_counts: np.ndarray
    op_real: np.ndarray
    op_imag: np.ndarray
    smooth_op_real: np.ndarray
    smooth_op_imag: np.ndarray
    smooth_confidence: np.ndarray
    filtered_op_real: np.ndarray
    filtered_op_imag: np.ndarray
    filtered_confidence: np.ndarray
    confidence: np.ndarray
    block_boundary_weight: np.ndarray
    updates: int


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--processed-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--local-cache-copy-dir", type=Path, default=None)
    parser.add_argument("--xla-memory-env", choices=("off", "default"), default="off")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--force", action="store_true")

    parser.add_argument("--full-lgn", action="store_true")
    parser.add_argument("--eval-event-capacity", type=int, default=1048576)
    parser.add_argument("--lgn-batch-size", type=int, default=256)
    parser.add_argument("--lgn-spike-workers", type=int, default=8)
    parser.add_argument("--bkg-rate-hz", type=float, default=1000.0)
    parser.add_argument("--random-seed", type=int, default=2026073001)

    parser.add_argument("--width", type=int, default=240)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--frame-rate-hz", type=float, default=60.0)
    parser.add_argument("--baseline-ms", type=float, default=0.0)
    parser.add_argument("--stim-ms", type=float, default=2500.0)
    parser.add_argument("--response-latency-ms", type=float, default=0.0)
    parser.add_argument("--response-window-ms", type=float, default=2500.0)
    parser.add_argument("--spatial-frequency-cpd", type=float, default=0.04)
    parser.add_argument("--temporal-frequency-hz", type=float, default=2.0)
    parser.add_argument("--pixels-per-degree", type=float, default=10.0)
    parser.add_argument("--contrast", type=float, default=1.0)
    parser.add_argument("--n-directions", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--train-repeat-count", type=int, default=0)
    parser.add_argument("--max-train-trials", type=int, default=0)
    parser.add_argument("--max-eval-trials", type=int, default=4)
    parser.add_argument(
        "--reuse-train-input-dir",
        type=Path,
        default=None,
        help="Reuse an existing localized_gabor_train_input directory with LGN/BKG spikes and V1 config.",
    )
    parser.add_argument(
        "--reuse-eval-input-dir",
        type=Path,
        default=None,
        help="Reuse an existing drifting_grating_eval_input directory with LGN/BKG spikes and V1 config.",
    )
    parser.add_argument(
        "--reuse-train-spike-index-cache-dir",
        type=Path,
        default=None,
        help="Reuse an existing shared_spike_index cache for training input event packing.",
    )
    parser.add_argument(
        "--reuse-eval-spike-index-cache-dir",
        type=Path,
        default=None,
        help="Reuse an existing shared_spike_index cache for OP evaluation input event packing.",
    )

    parser.add_argument("--train-stimulus", choices=("localized_gabor", "drifting_grating"), default="localized_gabor")
    parser.add_argument("--train-presentations", type=int, default=32)
    parser.add_argument("--train-batch-trials", type=int, default=8)
    parser.add_argument("--shuffle-train-trials", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--eval-batch-trials", type=int, default=0)
    parser.add_argument("--train-baseline-ms", type=float, default=0.0)
    parser.add_argument("--train-stim-ms", type=float, default=600.0)
    parser.add_argument("--train-response-latency-ms", type=float, default=0.0)
    parser.add_argument("--train-response-window-ms", type=float, default=600.0)
    parser.add_argument("--gabor-sigma-long-deg", type=float, default=3.2)
    parser.add_argument("--gabor-sigma-short-deg", type=float, default=0.55)
    parser.add_argument("--gabor-position-margin-deg", type=float, default=1.5)

    parser.add_argument("--dt-ms", type=float, default=2.0)
    parser.add_argument("--v1-dt-ms", type=float, default=None)
    parser.add_argument("--rate-tau-ms", type=float, default=50.0)
    parser.add_argument("--rate-scale", type=float, default=100.0)
    parser.add_argument("--response-rate-mode", choices=("spike_count", "filtered"), default="spike_count")
    parser.add_argument("--event-capacity", type=int, default=131072)
    parser.add_argument("--max-events-per-step", type=int, default=32768)
    parser.add_argument("--edge-block-size", type=int, default=256)

    parser.add_argument("--max-l23e-readout", type=int, default=256)
    parser.add_argument("--l23e-readout-seed", type=int, default=2026073002)
    parser.add_argument("--l23e-readout-mode", choices=("spread", "random"), default="spread")
    parser.add_argument("--op-field-grid-size", type=int, default=96)
    parser.add_argument("--op-field-smooth-sigma", type=float, default=1.0)
    parser.add_argument("--pinwheel-smooth-sigmas", type=str, default="1,2,3,4,5,6")
    parser.add_argument("--graph-only", action="store_true", help="Build graph/candidate/selection metadata, then stop before LGN/event generation.")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=1)
    parser.add_argument("--train-batch-cache-size", type=int, default=2, help="Number of training chunks to keep resident; use <=0 for eager/all chunks.")
    parser.add_argument("--eval-batch-cache-size", type=int, default=1, help="Number of evaluation chunks to keep resident; use <=0 for eager/all chunks.")
    parser.add_argument(
        "--packed-batch-disk-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cache fully packed WindowBatch chunks under the run directory so later epochs avoid rebuilding input events.",
    )
    parser.add_argument(
        "--checkpoint-every-epochs",
        type=int,
        default=1,
        help="Write a full training checkpoint every N completed epochs; use <=0 to disable epoch checkpoints.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help=(
            "Initialize training weights from a previous dale_lissom_stdp checkpoint_final.npz "
            "or checkpoint_epoch_*.npz. The Allen-V1 graph and GLIF dynamics are unchanged."
        ),
    )
    parser.add_argument(
        "--init-organization-state",
        type=Path,
        default=None,
        help=(
            "Optional organization_state_final.npz to seed the response-derived OP slow variable. "
            "If omitted and --init-checkpoint is checkpoint_final.npz, the sibling organization_state_final.npz is used when present."
        ),
    )
    parser.add_argument("--stdp-lr-recurrent", type=float, default=2.0e-4)
    parser.add_argument("--stdp-lr-virtual", type=float, default=1.0e-4)
    parser.add_argument("--stdp-lambda-recurrent", type=float, default=None)
    parser.add_argument("--stdp-lambda-virtual", type=float, default=None)
    parser.add_argument("--stdp-tau-pre-ms", type=float, default=20.0)
    parser.add_argument("--stdp-tau-post-ms", type=float, default=20.0)
    parser.add_argument("--stdp-a-plus", type=float, default=1.0)
    parser.add_argument("--stdp-a-minus", type=float, default=0.85, help="Deprecated compatibility alias; NEST stdp_synapse uses alpha for depression.")
    parser.add_argument("--stdp-alpha", type=float, default=1.0)
    parser.add_argument("--stdp-mu-plus", type=float, default=1.0)
    parser.add_argument("--stdp-mu-minus", type=float, default=1.0)
    parser.add_argument("--stdp-wmax-factor", type=float, default=2.5)
    parser.add_argument("--learning-rule", choices=("stdp", "coactivity"), default="stdp")
    parser.add_argument("--coactivity-mode", choices=("hebbian", "covariance"), default="hebbian")
    parser.add_argument("--coactivity-rate-scale-hz", type=float, default=5.0)
    parser.add_argument("--host-coactivity-update", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--host-update-block-size", type=int, default=1000000)
    parser.add_argument("--istdp-rate-target-hz", type=float, default=6.0)
    parser.add_argument("--istdp-scale", type=float, default=0.35)
    parser.add_argument("--developmental-schedule", choices=("none", "linear", "cosine"), default="none")
    parser.add_argument("--developmental-lr-start-factor", type=float, default=1.0)
    parser.add_argument("--developmental-lr-final-factor", type=float, default=1.0)
    parser.add_argument("--developmental-recurrent-weight-budget-start-factor", type=float, default=1.0)
    parser.add_argument("--developmental-recurrent-weight-budget-final-factor", type=float, default=1.0)
    parser.add_argument("--developmental-recurrent-wire-budget-start-factor", type=float, default=1.0)
    parser.add_argument("--developmental-recurrent-wire-budget-final-factor", type=float, default=1.0)
    parser.add_argument("--developmental-virtual-weight-budget-start-factor", type=float, default=1.0)
    parser.add_argument("--developmental-virtual-weight-budget-final-factor", type=float, default=1.0)
    parser.add_argument("--developmental-virtual-wire-budget-start-factor", type=float, default=1.0)
    parser.add_argument("--developmental-virtual-wire-budget-final-factor", type=float, default=1.0)

    parser.add_argument("--plastic-scope", choices=("all", "l23", "l4_l23", "e_l4_l23"), default="l4_l23")
    parser.add_argument("--plastic-recurrent-classes", choices=("all", "exc_only", "inh_only", "ee_ei_ie"), default="all")
    parser.add_argument("--recurrent-selection-mode", choices=("random", "local_lissom"), default="random")
    parser.add_argument("--plastic-max-distance-um", type=float, default=300.0)
    parser.add_argument("--local-exc-radius-um", type=float, default=160.0)
    parser.add_argument("--local-inh-radius-um", type=float, default=260.0)
    parser.add_argument("--local-exc-sigma-um", type=float, default=80.0)
    parser.add_argument("--local-inh-sigma-um", type=float, default=130.0)
    parser.add_argument("--recurrent-target-topk", type=int, default=0)
    parser.add_argument("--max-plastic-recurrent-edges", type=int, default=200000)
    parser.add_argument("--recurrent-cap-preserve-source-class-ratio", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-plastic-virtual-edges", type=int, default=150000)
    parser.add_argument("--plastic-seed", type=int, default=2026073003)
    parser.add_argument("--virtual-plastic-population", choices=("none", "lgn", "all"), default="lgn")
    parser.add_argument("--virtual-selection-mode", choices=("random", "retinotopic"), default="random")
    parser.add_argument("--retinotopic-radius-px", type=float, default=35.0)
    parser.add_argument("--retinotopic-sigma-px", type=float, default=18.0)
    parser.add_argument("--retinotopic-target-topk", type=int, default=0)
    parser.add_argument("--inject-lissom-candidate-edges", action="store_true")
    parser.add_argument(
        "--plastic-added-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When candidate edges are injected, restrict plastic recurrent/virtual selection to is_added edges only.",
    )
    parser.add_argument("--candidate-recurrent-fan-in", type=int, default=8)
    parser.add_argument("--candidate-recurrent-fan-in-e", type=int, default=None)
    parser.add_argument("--candidate-recurrent-fan-in-i", type=int, default=0)
    parser.add_argument("--candidate-virtual-fan-in", type=int, default=12)
    parser.add_argument(
        "--candidate-virtual-target-scope",
        choices=("plastic", "all", "l23", "l4_l23", "e_l4_l23"),
        default="plastic",
        help="Targets allowed for added LGN/virtual candidates; plastic reuses --plastic-scope.",
    )
    parser.add_argument("--candidate-virtual-retinotopic-radius-px", type=float, default=-1.0)
    parser.add_argument("--candidate-virtual-retinotopic-sigma-px", type=float, default=-1.0)
    parser.add_argument("--candidate-recurrent-init-scale", type=float, default=0.03)
    parser.add_argument("--candidate-virtual-init-scale", type=float, default=0.03)
    parser.add_argument("--candidate-recurrent-input-budget-fraction", type=float, default=-1.0)
    parser.add_argument("--candidate-use-existing-delays", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--candidate-delay-mode",
        choices=("one", "receptor", "receptor_distance", "layer_receptor_distance"),
        default="one",
        help="How to assign delays to injected recurrent candidate edges.",
    )
    parser.add_argument(
        "--candidate-recurrent-prior-mode",
        choices=("none", "receptor_distance", "layer_receptor_distance"),
        default="none",
        help="Allen-style empirical prior used when sampling recurrent candidate source-target pairs.",
    )
    parser.add_argument("--candidate-recurrent-prior-power", type=float, default=1.0)
    parser.add_argument("--candidate-recurrent-distance-power-e", type=float, default=0.0)
    parser.add_argument("--candidate-recurrent-distance-power-i", type=float, default=0.0)
    parser.add_argument("--candidate-inh-annulus-inner-um", type=float, default=0.0)
    parser.add_argument("--candidate-inh-annulus-outer-um", type=float, default=0.0)
    parser.add_argument("--candidate-inh-annulus-fraction", type=float, default=0.0)
    parser.add_argument("--candidate-inh-annulus-query-k", type=int, default=0)
    parser.add_argument("--candidate-recurrent-angular-sectors", type=int, default=0)
    parser.add_argument("--candidate-recurrent-radial-bins-e", type=int, default=0)
    parser.add_argument("--candidate-recurrent-radial-bins-i", type=int, default=0)
    parser.add_argument(
        "--candidate-recurrent-spatial-quota-mode",
        choices=("off", "balance", "hard"),
        default="balance",
        help="How angular/radial recurrent candidate bins affect target-balanced sampling.",
    )
    parser.add_argument("--candidate-recurrent-prior-bin-um", type=float, default=25.0)
    parser.add_argument("--candidate-recurrent-prior-pseudocount", type=float, default=1.0)
    parser.add_argument("--candidate-recurrent-prior-min-samples", type=int, default=128)
    parser.add_argument(
        "--candidate-recurrent-duplicate-policy",
        choices=("delay_receptor", "source_target_receptor", "source_target"),
        default="delay_receptor",
        help="Which Allen-existing recurrent edges block an injected recurrent candidate.",
    )
    parser.add_argument("--candidate-query-slack-factor", type=int, default=8)
    parser.add_argument("--candidate-query-extra", type=int, default=64)
    parser.add_argument("--candidate-target-chunk-size", type=int, default=8192)
    parser.add_argument("--candidate-wmax-factor", type=float, default=12.0)
    parser.add_argument("--candidate-budget-factor", type=float, default=12.0)
    parser.add_argument("--candidate-virtual-budget-factor", type=float, default=None)

    parser.add_argument("--weight-budget-factor", type=float, default=1.0)
    parser.add_argument("--wire-budget-factor", type=float, default=1.0)
    parser.add_argument("--virtual-weight-budget-factor", type=float, default=1.0)
    parser.add_argument("--virtual-wire-budget-factor", type=float, default=1.0)
    parser.add_argument(
        "--projection-split-added-inh-annulus",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Project added broad inhibitory annulus candidate edges in their own per-target/receptor budget group.",
    )
    parser.add_argument("--projection-added-inh-annulus-inner-um", type=float, default=-1.0)
    parser.add_argument("--projection-added-inh-annulus-outer-um", type=float, default=-1.0)
    parser.add_argument("--projection-added-inh-annulus-weight-budget-factor", type=float, default=1.0)
    parser.add_argument("--projection-added-inh-annulus-wire-budget-factor", type=float, default=1.0)
    parser.add_argument("--projection-topk-per-target-class", type=int, default=0)
    parser.add_argument("--projection-renormalize-budget", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-weight-scale", type=float, default=2.5)
    parser.add_argument("--min-weight-scale", type=float, default=0.0)
    parser.add_argument("--homeostatic-projection", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--homeostatic-target-rate-hz", type=float, default=2.0)
    parser.add_argument("--homeostatic-rate-floor-hz", type=float, default=0.05)
    parser.add_argument("--homeostatic-strength-e", type=float, default=0.0)
    parser.add_argument("--homeostatic-strength-i", type=float, default=0.0)
    parser.add_argument("--homeostatic-strength-virtual", type=float, default=0.0)
    parser.add_argument("--homeostatic-max-step-scale", type=float, default=1.05)
    parser.add_argument("--organization-update", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--organization-update-interval", type=int, default=4)
    parser.add_argument("--organization-block-um", type=float, default=60.0)
    parser.add_argument("--organization-op-ema", type=float, default=0.08)
    parser.add_argument("--organization-op-ema-start", type=float, default=None)
    parser.add_argument("--organization-op-ema-final", type=float, default=None)
    parser.add_argument(
        "--organization-op-cell-class",
        choices=("all", "exc", "l23e", "l4e", "l23e_l4e", "e_l4_l23"),
        default="all",
        help="Cells used to estimate the slow OP field; all cells still participate in Allen-V1 forward simulation.",
    )
    parser.add_argument("--organization-op-min-osi", type=float, default=0.0)
    parser.add_argument("--organization-op-min-rate-hz", type=float, default=0.0)
    parser.add_argument("--organization-op-osi-power", type=float, default=1.0)
    parser.add_argument("--organization-op-rate-power", type=float, default=1.0)
    parser.add_argument("--organization-conf-rate-hz", type=float, default=3.0)
    parser.add_argument("--organization-min-block-cells", type=int, default=8)
    parser.add_argument("--organization-min-confidence", type=float, default=0.03)
    parser.add_argument(
        "--organization-boundary-taper-um",
        type=float,
        default=0.0,
        help="Downweight response-derived OP organization confidence near cortical patch borders; <=0 disables.",
    )
    parser.add_argument("--organization-field-filter", choices=("none", "mexican_hat"), default="none")
    parser.add_argument("--organization-field-local-sigma-blocks", type=float, default=1.0)
    parser.add_argument("--organization-field-local-sigma-start-blocks", type=float, default=None)
    parser.add_argument("--organization-field-broad-sigma-blocks", type=float, default=4.0)
    parser.add_argument("--organization-field-broad-sigma-start-blocks", type=float, default=None)
    parser.add_argument("--organization-field-broad-strength", type=float, default=0.65)
    parser.add_argument("--organization-field-broad-strength-start", type=float, default=None)
    parser.add_argument("--organization-field-contrast-gain", type=float, default=1.5)
    parser.add_argument("--organization-field-contrast-gain-start", type=float, default=None)
    parser.add_argument("--organization-field-min-confidence", type=float, default=-1.0)
    parser.add_argument("--organization-field-min-filtered-norm", type=float, default=0.01)
    parser.add_argument(
        "--organization-smooth-field-sigma-blocks",
        type=float,
        default=-1.0,
        help="Low-pass OP field sigma used as an optional organization reference; <0 reuses field-local sigma.",
    )
    parser.add_argument("--organization-smooth-field-sigma-start-blocks", type=float, default=None)
    parser.add_argument("--organization-smooth-field-min-confidence", type=float, default=-1.0)
    parser.add_argument("--organization-smooth-field-min-norm", type=float, default=0.006)
    parser.add_argument(
        "--organization-local-e-field-source",
        choices=("raw", "smooth", "filtered"),
        default="filtered",
        help="OP field source used to compute local excitatory organization similarity.",
    )
    parser.add_argument(
        "--organization-remote-i-field-source",
        choices=("raw", "smooth", "filtered"),
        default="filtered",
        help="OP field source used to compute remote inhibitory organization dissimilarity.",
    )
    parser.add_argument("--organization-local-e-radius-um", type=float, default=180.0)
    parser.add_argument("--organization-local-e-radius-start-um", type=float, default=None)
    parser.add_argument("--organization-local-e-sigma-um", type=float, default=90.0)
    parser.add_argument("--organization-local-e-sigma-start-um", type=float, default=None)
    parser.add_argument("--organization-local-e-strength", type=float, default=0.0)
    parser.add_argument("--organization-local-e-strength-start", type=float, default=None)
    parser.add_argument("--organization-local-e-sim-threshold", type=float, default=0.15)
    parser.add_argument("--organization-remote-i-inner-um", type=float, default=120.0)
    parser.add_argument("--organization-remote-i-inner-start-um", type=float, default=None)
    parser.add_argument("--organization-remote-i-outer-um", type=float, default=420.0)
    parser.add_argument("--organization-remote-i-outer-start-um", type=float, default=None)
    parser.add_argument("--organization-remote-i-sigma-um", type=float, default=140.0)
    parser.add_argument("--organization-remote-i-sigma-start-um", type=float, default=None)
    parser.add_argument("--organization-remote-i-strength", type=float, default=0.0)
    parser.add_argument("--organization-remote-i-strength-start", type=float, default=None)
    parser.add_argument("--organization-remote-i-dissim-threshold", type=float, default=0.35)
    parser.add_argument("--organization-max-step-scale", type=float, default=1.03)
    parser.add_argument("--organization-target-competition", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--organization-target-competition-min-edges", type=int, default=4)
    parser.add_argument(
        "--organization-target-competition-normalize",
        choices=("none", "std"),
        default="none",
        help="Optionally normalize centered OP organization drive within each target/competition block.",
    )
    parser.add_argument("--organization-target-competition-std-floor", type=float, default=0.02)
    parser.add_argument("--organization-target-competition-drive-clip", type=float, default=3.0)
    parser.add_argument(
        "--organization-competition-granularity",
        choices=("target", "block"),
        default="target",
        help="Center OP organization competition per target neuron or per cortical block.",
    )
    parser.add_argument("--organization-competition-stratify-receptor", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--organization-competition-distance-bin-um", type=float, default=0.0)
    parser.add_argument("--organization-competition-distance-max-um", type=float, default=0.0)
    parser.add_argument("--organization-edge-block-size", type=int, default=2000000)
    parser.add_argument(
        "--op-eval-center-margin-um",
        type=float,
        default=0.0,
        help="Also report orientation/pinwheel metrics after excluding this cortical margin from x/z borders; <=0 disables.",
    )
    parser.add_argument("--op-eval-center-min-neurons", type=int, default=256)
    args = parser.parse_args(argv)
    if args.v1_dt_ms is None:
        args.v1_dt_ms = float(args.dt_ms)
    if args.stdp_lambda_recurrent is None:
        args.stdp_lambda_recurrent = float(args.stdp_lr_recurrent)
    if args.stdp_lambda_virtual is None:
        args.stdp_lambda_virtual = float(args.stdp_lr_virtual)
    if bool(args.candidate_use_existing_delays) and str(args.candidate_delay_mode) == "one":
        args.candidate_delay_mode = "receptor"
    return args


def frames_for_ms_allow_zero(ms: float, frame_rate_hz: float) -> int:
    if float(ms) <= 0.0:
        return 0
    return max(1, int(round(float(ms) * float(frame_rate_hz) / 1000.0)))


def localized_gabor_frame(
    *,
    orientation_deg: float,
    phase: float,
    center_x_deg: float,
    center_y_deg: float,
    width: int,
    height: int,
    pixels_per_degree: float,
    spatial_frequency_cpd: float,
    sigma_long_deg: float,
    sigma_short_deg: float,
    contrast: float,
) -> np.ndarray:
    x_deg = (np.arange(int(width), dtype=np.float32) - (int(width) - 1) / 2.0) / float(pixels_per_degree)
    y_deg = (np.arange(int(height), dtype=np.float32) - (int(height) - 1) / 2.0) / float(pixels_per_degree)
    yy, xx = np.meshgrid(y_deg, x_deg, indexing="ij")
    xx = xx - float(center_x_deg)
    yy = yy - float(center_y_deg)
    theta = np.deg2rad(float(orientation_deg))
    carrier = xx * np.cos(theta) + yy * np.sin(theta)
    orth = -xx * np.sin(theta) + yy * np.cos(theta)
    envelope = np.exp(
        -0.5
        * (
            np.square(carrier / max(float(sigma_long_deg), 1.0e-6))
            + np.square(orth / max(float(sigma_short_deg), 1.0e-6))
        )
    )
    frame = float(contrast) * envelope * np.cos(2.0 * np.pi * float(spatial_frequency_cpd) * carrier + float(phase))
    return np.clip(frame, -1.0, 1.0).astype(np.float32, copy=False)


def generate_localized_gabor_movie(args: argparse.Namespace, run_dir: Path) -> Tuple[Path, Path, Dict[str, Any]]:
    movie_path = run_dir / "movie_localized_gabor.npz"
    trials_path = run_dir / "trials_localized_gabor.csv"
    summary_path = run_dir / "stimulus_localized_gabor_summary.json"
    if movie_path.exists() and trials_path.exists() and summary_path.exists() and not bool(args.force):
        return movie_path, trials_path, json.loads(summary_path.read_text(encoding="utf-8"))

    rng = np.random.default_rng(int(args.random_seed) + 1701)
    baseline_frames = frames_for_ms_allow_zero(float(args.train_baseline_ms), float(args.frame_rate_hz))
    stim_frames = max(1, frames_for_ms_allow_zero(float(args.train_stim_ms), float(args.frame_rate_hz)))
    baseline_ms = 1000.0 * baseline_frames / float(args.frame_rate_hz)
    stim_ms = 1000.0 * stim_frames / float(args.frame_rate_hz)
    trial_frames = baseline_frames + stim_frames
    n_trials = int(args.train_presentations)
    n_frames = n_trials * trial_frames + 1
    movie = np.zeros((n_frames, int(args.height), int(args.width)), dtype=np.float32)

    orientations = np.linspace(0.0, 180.0, int(args.n_directions), endpoint=False, dtype=np.float64)
    field_half_x = 0.5 * int(args.width) / float(args.pixels_per_degree)
    field_half_y = 0.5 * int(args.height) / float(args.pixels_per_degree)
    margin = float(args.gabor_position_margin_deg)
    cx_min, cx_max = -max(field_half_x - margin, 0.0), max(field_half_x - margin, 0.0)
    cy_min, cy_max = -max(field_half_y - margin, 0.0), max(field_half_y - margin, 0.0)
    rows: List[Dict[str, Any]] = []
    for trial_id in range(n_trials):
        orientation = float(orientations[trial_id % int(orientations.size)])
        direction = orientation if bool(rng.integers(0, 2)) else orientation + 180.0
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        cx = float(rng.uniform(cx_min, cx_max)) if cx_max > cx_min else 0.0
        cy = float(rng.uniform(cy_min, cy_max)) if cy_max > cy_min else 0.0
        frame = localized_gabor_frame(
            orientation_deg=direction,
            phase=phase,
            center_x_deg=cx,
            center_y_deg=cy,
            width=int(args.width),
            height=int(args.height),
            pixels_per_degree=float(args.pixels_per_degree),
            spatial_frequency_cpd=float(args.spatial_frequency_cpd),
            sigma_long_deg=float(args.gabor_sigma_long_deg),
            sigma_short_deg=float(args.gabor_sigma_short_deg),
            contrast=float(args.contrast),
        )
        frame0 = trial_id * trial_frames
        stim0 = frame0 + baseline_frames
        stim1 = stim0 + stim_frames
        movie[stim0:stim1] = frame[None, :, :]
        trial_start_ms = 1000.0 * frame0 / float(args.frame_rate_hz)
        stim_start_ms = 1000.0 * stim0 / float(args.frame_rate_hz)
        stim_stop_ms = 1000.0 * stim1 / float(args.frame_rate_hz)
        response_start_ms = stim_start_ms + float(args.train_response_latency_ms)
        response_stop_ms = min(response_start_ms + float(args.train_response_window_ms), stim_stop_ms)
        rows.append(
            {
                "trial_id": int(trial_id),
                "repeat": int(trial_id // int(orientations.size)),
                "direction_deg": float(direction % 360.0),
                "orientation_deg": float(orientation % 180.0),
                "phase_rad": float(phase),
                "center_x_deg": float(cx),
                "center_y_deg": float(cy),
                "spatial_frequency_cpd": float(args.spatial_frequency_cpd),
                "baseline_start_ms": float(trial_start_ms),
                "baseline_stop_ms": float(trial_start_ms + baseline_ms),
                "stim_start_ms": float(stim_start_ms),
                "stim_stop_ms": float(stim_stop_ms),
                "start_ms": float(response_start_ms),
                "stop_ms": float(response_stop_ms),
            }
        )

    np.savez_compressed(movie_path, movie=movie)
    pd.DataFrame(rows).to_csv(trials_path, index=False)
    summary = {
        "movie_npz": str(movie_path),
        "trials_csv": str(trials_path),
        "movie_shape_fhw": [int(v) for v in movie.shape],
        "frame_rate_hz": float(args.frame_rate_hz),
        "duration_s": float(n_frames / float(args.frame_rate_hz)),
        "n_presentations": int(n_trials),
        "n_orientations": int(orientations.size),
        "orientations_deg": [float(v) for v in orientations],
        "baseline_ms_actual": float(baseline_ms),
        "stim_ms_actual": float(stim_ms),
        "trial_ms_actual": float(baseline_ms + stim_ms),
        "response_latency_ms": float(args.train_response_latency_ms),
        "response_window_ms": float(args.train_response_window_ms),
        "spatial_frequency_cpd": float(args.spatial_frequency_cpd),
        "pixels_per_degree": float(args.pixels_per_degree),
        "contrast": float(args.contrast),
        "gabor_sigma_long_deg": float(args.gabor_sigma_long_deg),
        "gabor_sigma_short_deg": float(args.gabor_sigma_short_deg),
        "intensity": {"gray": 0.0, "min": float(movie.min()), "max": float(movie.max())},
        "note": "LISSOM-style localized oriented Gabor/bar presentations for unsupervised STDP.",
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    return movie_path, trials_path, summary


def load_reused_input_dir(input_dir: Path, *, summary_name: str, label: str) -> Tuple[Path, pd.DataFrame, Dict[str, Any]]:
    src = Path(input_dir).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Cannot reuse {label} input directory; not found: {src}")
    summary_path = src / summary_name
    if not summary_path.exists():
        raise FileNotFoundError(f"Cannot reuse {label} input directory; missing {summary_name}: {src}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"Cannot reuse {label} input directory; summary is not a JSON object: {summary_path}")
    v1_config = Path(str(summary.get("v1_config", src / "config_v1_drifting_gratings_enactome.json"))).expanduser()
    if not v1_config.is_absolute():
        v1_config = src / v1_config
    stim_summary = summary.get("stimulus", {}) if isinstance(summary.get("stimulus", {}), Mapping) else {}
    if stim_summary.get("trials_csv"):
        trials_path = Path(str(stim_summary["trials_csv"])).expanduser()
        if not trials_path.is_absolute():
            trials_path = src / trials_path
    else:
        matches = sorted(src.glob("trials_*.csv"))
        if not matches:
            raise FileNotFoundError(f"Cannot reuse {label} input directory; no trials_*.csv found: {src}")
        trials_path = matches[0]
    if not v1_config.exists():
        raise FileNotFoundError(f"Cannot reuse {label} input directory; missing V1 config: {v1_config}")
    if not trials_path.exists():
        raise FileNotFoundError(f"Cannot reuse {label} input directory; missing trials CSV: {trials_path}")
    summary = dict(summary)
    summary["reused_from"] = str(src)
    summary["reuse_label"] = str(label)
    log(f"Reusing {label} input directory: {src}")
    return v1_config.resolve(), pd.read_csv(trials_path), summary


def prepare_train_inputs(args: argparse.Namespace, run_dir: Path, bundle: Any) -> Tuple[Path, pd.DataFrame, Dict[str, Any]]:
    if args.reuse_train_input_dir is not None:
        return load_reused_input_dir(
            Path(args.reuse_train_input_dir),
            summary_name="stdp_train_input_summary.json",
            label="STDP training",
        )
    stim_dir = run_dir / "localized_gabor_train_input"
    stim_dir.mkdir(parents=True, exist_ok=True)
    if str(args.train_stimulus) == "drifting_grating":
        movie_path, trials_path, stim_summary = generate_drifting_gratings_movie(args, stim_dir)
    else:
        log("Generating localized Gabor/bar training movie")
        movie_path, trials_path, stim_summary = generate_localized_gabor_movie(args, stim_dir)
    log("Writing LGN wrapper config for STDP training stimulus")
    wrapper_path = write_wrapper_lgn_config(args, stim_dir, movie_path, stim_summary)
    log("Running LGN for STDP training stimulus")
    lgn_h5, lgn_summary = run_lgn(args, {"run_LGN": run_LGN}, wrapper_path, bundle, stim_dir)
    bkg_h5 = stim_dir / "spikes_bkg_localized_gabor.h5"
    log(f"Generating BKG spikes for STDP training at {float(args.bkg_rate_hz):.1f} Hz")
    bkg_summary = generate_bkg_spikes(
        bkg_h5,
        duration_ms=float(stim_summary["duration_s"]) * 1000.0,
        seed=int(args.random_seed) + 201,
        rate_hz=float(args.bkg_rate_hz),
        force=bool(args.force),
    )
    log("Writing V1 config for STDP training stimulus")
    v1_config = write_v1_config(args, stim_dir, lgn_h5, bkg_h5, duration_ms=float(stim_summary["duration_s"]) * 1000.0)
    trials = pd.read_csv(trials_path)
    summary = {"stimulus": stim_summary, "lgn": lgn_summary, "bkg": bkg_summary, "v1_config": str(v1_config)}
    (stim_dir / "stdp_train_input_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    return v1_config, trials, summary


def prepare_eval_inputs(args: argparse.Namespace, run_dir: Path, bundle: Any) -> Tuple[Path, pd.DataFrame, Dict[str, Any]]:
    if args.reuse_eval_input_dir is not None:
        return load_reused_input_dir(
            Path(args.reuse_eval_input_dir),
            summary_name="op_eval_input_summary.json",
            label="OP evaluation",
        )
    stim_dir = run_dir / "drifting_grating_eval_input"
    stim_dir.mkdir(parents=True, exist_ok=True)
    log("Generating drifting-grating evaluation movie")
    movie_path, trials_path, stim_summary = generate_drifting_gratings_movie(args, stim_dir)
    log("Writing LGN wrapper config for OP evaluation")
    wrapper_path = write_wrapper_lgn_config(args, stim_dir, movie_path, stim_summary)
    log("Running LGN for OP evaluation stimulus")
    lgn_h5, lgn_summary = run_lgn(args, {"run_LGN": run_LGN}, wrapper_path, bundle, stim_dir)
    bkg_h5 = stim_dir / "spikes_bkg_drifting_gratings.h5"
    log(f"Generating BKG spikes for OP evaluation at {float(args.bkg_rate_hz):.1f} Hz")
    bkg_summary = generate_bkg_spikes(
        bkg_h5,
        duration_ms=float(stim_summary["duration_s"]) * 1000.0,
        seed=int(args.random_seed) + 301,
        rate_hz=float(args.bkg_rate_hz),
        force=bool(args.force),
    )
    log("Writing V1 config for OP evaluation")
    v1_config = write_v1_config(args, stim_dir, lgn_h5, bkg_h5, duration_ms=float(stim_summary["duration_s"]) * 1000.0)
    trials = pd.read_csv(trials_path)
    summary = {"stimulus": stim_summary, "lgn": lgn_summary, "bkg": bkg_summary, "v1_config": str(v1_config)}
    (stim_dir / "op_eval_input_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    return v1_config, trials, summary


def select_training_trial_indices(trials: pd.DataFrame, args: argparse.Namespace) -> np.ndarray:
    repeats = trials["repeat"].to_numpy(np.int32)
    train_repeat_count = int(args.train_repeat_count)
    if train_repeat_count <= 0:
        idx = trials.index.to_numpy(np.int32)
    else:
        idx = trials.index[repeats < train_repeat_count].to_numpy(np.int32)
    if idx.size == 0:
        idx = trials.index.to_numpy(np.int32)
    idx = limit_trials_balanced(trials, idx, int(args.max_train_trials)).astype(np.int32, copy=False)
    if bool(args.shuffle_train_trials) and idx.size:
        rng = np.random.default_rng(int(args.random_seed) + 909)
        idx = rng.permutation(idx).astype(np.int32, copy=False)
    return idx


def chunk_trial_indices(indices: np.ndarray, chunk_size: int) -> List[np.ndarray]:
    indices = np.asarray(indices, dtype=np.int32)
    if indices.size == 0:
        raise ValueError("No training trials selected.")
    if int(chunk_size) <= 0 or indices.size <= int(chunk_size):
        return [indices]
    chunks = []
    for start in range(0, int(indices.size), int(chunk_size)):
        chunk = indices[start : start + int(chunk_size)]
        if chunk.size:
            chunks.append(chunk.astype(np.int32, copy=False))
    return chunks


def chunk_trial_indices_balanced_by_orientation(
    trials: pd.DataFrame,
    indices: np.ndarray,
    chunk_size: int,
    *,
    min_orientations: int = 3,
) -> List[np.ndarray]:
    indices = np.asarray(indices, dtype=np.int32)
    if indices.size == 0:
        raise ValueError("No training trials selected.")
    if "orientation_deg" not in trials.columns or int(chunk_size) < int(min_orientations):
        return chunk_trial_indices(indices, chunk_size)
    if indices.size <= int(chunk_size):
        return [indices]

    orientations = trials.iloc[indices]["orientation_deg"].to_numpy(np.float64)
    by_orientation: Dict[float, List[int]] = {}
    for idx, theta in zip(indices.tolist(), orientations.tolist()):
        by_orientation.setdefault(round(float(theta), 6), []).append(int(idx))
    keys = sorted(by_orientation)
    if len(keys) < int(min_orientations):
        return chunk_trial_indices(indices, chunk_size)

    chunks: List[np.ndarray] = []
    cursor = 0
    while any(by_orientation[key] for key in keys):
        chunk: List[int] = []
        for offset in range(len(keys)):
            key = keys[(cursor + offset) % len(keys)]
            if by_orientation[key] and len(chunk) < int(chunk_size):
                chunk.append(by_orientation[key].pop(0))
        cursor = (cursor + int(chunk_size)) % len(keys)
        if len(chunk) < int(chunk_size):
            for key in keys:
                while by_orientation[key] and len(chunk) < int(chunk_size):
                    chunk.append(by_orientation[key].pop(0))
                if len(chunk) >= int(chunk_size):
                    break
        if chunk:
            chunks.append(np.asarray(chunk, dtype=np.int32))

    if len(chunks) >= 2:
        last_orientations = trials.iloc[chunks[-1]]["orientation_deg"].round(6).unique()
        if len(last_orientations) < int(min_orientations):
            chunks[-2] = np.concatenate([chunks[-2], chunks[-1]]).astype(np.int32, copy=False)
            chunks.pop()
    return chunks


def parse_float_list(text: str) -> List[float]:
    values: List[float] = []
    for raw in str(text).split(","):
        raw = raw.strip()
        if not raw:
            continue
        values.append(float(raw))
    return values


def combine_trial_batch_metadata(batches: Sequence[TrialBatchData]) -> TrialBatchData:
    if not batches:
        raise ValueError("Cannot combine empty trial batch metadata")
    if len(batches) == 1:
        return batches[0]
    first = batches[0]
    trials = pd.concat([batch.trials for batch in batches], ignore_index=True)
    used_trials, orientation_weight, orientations_deg = make_op_design(
        trials,
        np.arange(int(trials.shape[0]), dtype=np.int32),
    )
    total_steps = int(first.total_steps)
    response_mask = np.asarray(first.response_mask, dtype=bool)
    window_duration_ms = float(first.window_duration_ms)
    response_duration_ms = float(first.response_duration_ms)
    for batch in batches[1:]:
        if int(batch.total_steps) != total_steps:
            raise ValueError(f"Eval chunks have inconsistent total_steps: {total_steps} vs {batch.total_steps}")
        if not np.array_equal(np.asarray(batch.response_mask, dtype=bool), response_mask):
            raise ValueError("Eval chunks have inconsistent response masks")
        if abs(float(batch.window_duration_ms) - window_duration_ms) > 1.0e-6:
            raise ValueError("Eval chunks have inconsistent window durations")
        if abs(float(batch.response_duration_ms) - response_duration_ms) > 1.0e-6:
            raise ValueError("Eval chunks have inconsistent response durations")
    return TrialBatchData(
        batch=first.batch,
        trials=used_trials,
        trial_indices=np.concatenate([np.asarray(batch.trial_indices, dtype=np.int32) for batch in batches]).astype(np.int32, copy=False),
        orientation_weight=orientation_weight,
        orientations_deg=orientations_deg,
        response_mask=response_mask,
        total_steps=total_steps,
        window_duration_ms=window_duration_ms,
        response_duration_ms=response_duration_ms,
        batch_stats={
            "chunked": True,
            "chunk_count": int(len(batches)),
            "trial_count": int(sum(int(batch.trials.shape[0]) for batch in batches)),
            "chunk_trial_counts": [int(batch.trials.shape[0]) for batch in batches],
            "chunks": [batch.batch_stats for batch in batches],
        },
    )


def combine_trial_chunk_metadata(
    *,
    first_batch: TrialBatchData,
    trials: pd.DataFrame,
    trial_chunks: Sequence[np.ndarray],
) -> TrialBatchData:
    if not trial_chunks:
        raise ValueError("Cannot combine empty trial chunk metadata")
    trial_indices = np.concatenate([np.asarray(chunk, dtype=np.int32) for chunk in trial_chunks]).astype(np.int32, copy=False)
    used_trials, orientation_weight, orientations_deg = make_op_design(trials, trial_indices)
    chunk_trial_counts = [int(np.asarray(chunk).size) for chunk in trial_chunks]
    return TrialBatchData(
        batch=None,
        trials=used_trials,
        trial_indices=trial_indices,
        orientation_weight=orientation_weight,
        orientations_deg=orientations_deg,
        response_mask=np.asarray(first_batch.response_mask, dtype=bool),
        total_steps=int(first_batch.total_steps),
        window_duration_ms=float(first_batch.window_duration_ms),
        response_duration_ms=float(first_batch.response_duration_ms),
        batch_stats={
            "chunked": True,
            "metadata_only": True,
            "chunk_count": int(len(trial_chunks)),
            "trial_count": int(trial_indices.size),
            "chunk_trial_counts": chunk_trial_counts,
        },
    )


PACKED_WINDOW_BATCH_CACHE_VERSION = 1


def _json_to_uint8(payload: Mapping[str, Any]) -> np.ndarray:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=json_default)
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8)


def _json_from_uint8(array: np.ndarray) -> Dict[str, Any]:
    raw = np.asarray(array, dtype=np.uint8).tobytes().decode("utf-8")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("cached JSON payload is not an object")
    return payload


def _packed_batch_cache_metadata(
    *,
    config_path: Path,
    bundle: Any,
    trial_indices: np.ndarray,
    dt_ms: float,
    requested_capacity: int,
    include_bkg: bool,
    total_steps: int,
    window_duration_ms: float,
    response_duration_ms: float,
) -> Dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    return {
        "version": int(PACKED_WINDOW_BATCH_CACHE_VERSION),
        "config_path": str(path),
        "config_mtime_ns": int(path.stat().st_mtime_ns) if path.exists() else 0,
        "trial_indices": np.asarray(trial_indices, dtype=np.int32).tolist(),
        "dt_ms": float(dt_ms),
        "requested_capacity": int(requested_capacity),
        "include_bkg": bool(include_bkg),
        "total_steps": int(total_steps),
        "window_duration_ms": float(window_duration_ms),
        "response_duration_ms": float(response_duration_ms),
        "sparse_virtual_count": int(len(bundle.sparse_virtual_ids)),
        "background_virtual_count": int(len(bundle.background_virtual_ids)),
        "all_virtual_column_count": int(len(bundle.all_virtual_id_to_col)),
    }


def _packed_batch_cache_matches(cached: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    exact_keys = (
        "version",
        "config_path",
        "config_mtime_ns",
        "trial_indices",
        "requested_capacity",
        "include_bkg",
        "total_steps",
        "sparse_virtual_count",
        "background_virtual_count",
        "all_virtual_column_count",
    )
    for key in exact_keys:
        if cached.get(key) != expected.get(key):
            return False
    for key in ("dt_ms", "window_duration_ms", "response_duration_ms"):
        if not math.isclose(float(cached.get(key, float("nan"))), float(expected.get(key, float("nan"))), rel_tol=0.0, abs_tol=1.0e-6):
            return False
    return True


def load_packed_trial_batch_cache(
    *,
    cache_path: Path,
    expected_metadata: Mapping[str, Any],
    used_trials: pd.DataFrame,
    trial_indices: np.ndarray,
    orientation_weight: np.ndarray,
    orientations_deg: np.ndarray,
    response_mask: np.ndarray,
) -> Optional[TrialBatchData]:
    path = Path(cache_path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as payload:
            metadata = _json_from_uint8(payload["metadata_json"])
            if not _packed_batch_cache_matches(metadata, expected_metadata):
                log(f"Packed batch cache stale; rebuilding {path}")
                return None
            cached_response_mask = np.asarray(payload["response_mask"], dtype=bool)
            expected_response_mask = np.asarray(response_mask, dtype=bool)
            if not np.array_equal(cached_response_mask, expected_response_mask):
                log(f"Packed batch cache response mask mismatch; rebuilding {path}")
                return None
            event_indices = np.asarray(payload["event_indices"], dtype=np.int32)
            event_weights = np.asarray(payload["event_weights"], dtype=np.float32)
            row_counts = np.asarray(payload["row_counts"], dtype=np.int32)
            batch_stats = _json_from_uint8(payload["batch_stats_json"])
    except Exception as exc:
        log(f"Packed batch cache load failed; rebuilding {path}: {exc}")
        return None

    batch_stats = dict(batch_stats)
    batch_stats.update(
        {
            "packed_batch_disk_cache": True,
            "packed_batch_disk_cache_hit": True,
            "packed_batch_cache_path": str(path),
        }
    )
    log(f"Loaded packed window batch cache: {path}")
    return TrialBatchData(
        batch=WindowBatch(
            event_indices=jnp.asarray(event_indices, dtype=jnp.int32),
            event_weights=jnp.asarray(event_weights, dtype=jnp.float32),
            row_counts=jnp.asarray(row_counts, dtype=jnp.int32),
        ),
        trials=used_trials,
        trial_indices=np.asarray(trial_indices, dtype=np.int32),
        orientation_weight=np.asarray(orientation_weight, dtype=np.float32),
        orientations_deg=np.asarray(orientations_deg, dtype=np.float32),
        response_mask=np.asarray(response_mask, dtype=bool),
        total_steps=int(expected_metadata["total_steps"]),
        window_duration_ms=float(expected_metadata["window_duration_ms"]),
        response_duration_ms=float(expected_metadata["response_duration_ms"]),
        batch_stats=batch_stats,
    )


def write_packed_trial_batch_cache(
    *,
    cache_path: Path,
    metadata: Mapping[str, Any],
    batch: WindowBatch,
    response_mask: np.ndarray,
    batch_stats: Mapping[str, Any],
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                metadata_json=_json_to_uint8(metadata),
                batch_stats_json=_json_to_uint8(dict(batch_stats)),
                response_mask=np.asarray(response_mask, dtype=np.bool_),
                event_indices=np.asarray(jax.device_get(batch.event_indices), dtype=np.int32),
                event_weights=np.asarray(jax.device_get(batch.event_weights), dtype=np.float32),
                row_counts=np.asarray(jax.device_get(batch.row_counts), dtype=np.int32),
            )
        os.replace(tmp_path, path)
        log(f"Wrote packed window batch cache: {path}")
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        log(f"Packed batch cache write failed; continuing without cache {path}: {exc}")


def build_batched_trial_data_shared_index(
    *,
    config_path: Path,
    bundle: Any,
    trials: pd.DataFrame,
    trial_indices: np.ndarray,
    dt_ms: float,
    requested_capacity: int,
    cache_dir: Path,
    include_bkg: bool = True,
    spike_index_cache_dir: Optional[Path] = None,
    packed_batch_disk_cache: bool = False,
) -> TrialBatchData:
    if spike_index_cache_dir is None:
        return build_batched_trial_data(
            config_path=config_path,
            bundle=bundle,
            trials=trials,
            trial_indices=trial_indices,
            dt_ms=dt_ms,
            requested_capacity=requested_capacity,
            cache_dir=cache_dir,
            include_bkg=include_bkg,
        )

    log(f"Preparing batched trial metadata for {len(trial_indices)} trials from {Path(config_path).name}")
    used_trials, orientation_weight, orientations_deg = make_op_design(trials, trial_indices)
    first = used_trials.iloc[0]
    if "baseline_start_ms" in used_trials.columns:
        window_start = float(first["baseline_start_ms"])
    else:
        window_start = float(first["stim_start_ms"])
    if "stim_stop_ms" in used_trials.columns:
        window_stop = float(first["stim_stop_ms"])
    else:
        window_stop = float(first["stop_ms"])
    window_duration_ms = float(window_stop - window_start)
    total_steps = int(round(window_duration_ms / float(dt_ms)))
    response_mask = build_response_mask(first, total_steps=total_steps, dt_ms=float(dt_ms), window_start_ms=window_start)
    response_duration_ms = float(np.count_nonzero(response_mask) * float(dt_ms))
    cache_path = Path(cache_dir) / "packed_window_batch_v1.npz"
    cache_metadata = _packed_batch_cache_metadata(
        config_path=config_path,
        bundle=bundle,
        trial_indices=trial_indices,
        dt_ms=float(dt_ms),
        requested_capacity=int(requested_capacity),
        include_bkg=bool(include_bkg),
        total_steps=int(total_steps),
        window_duration_ms=float(window_duration_ms),
        response_duration_ms=float(response_duration_ms),
    )
    if bool(packed_batch_disk_cache):
        cached = load_packed_trial_batch_cache(
            cache_path=cache_path,
            expected_metadata=cache_metadata,
            used_trials=used_trials,
            trial_indices=trial_indices,
            orientation_weight=orientation_weight,
            orientations_deg=orientations_deg,
            response_mask=response_mask,
        )
        if cached is not None:
            return cached

    log(f"Building batched trial events for {len(trial_indices)} trials from {Path(config_path).name}")
    spike_files = resolve_spike_inputs(config_path)
    virtual_maps = resolve_virtual_maps(config_path)
    if "lgn" not in spike_files:
        raise FileNotFoundError(f"No LGN spike input found in {config_path}")
    shared_index_dir = Path(spike_index_cache_dir)
    lgn_cache = build_spike_cache(
        spike_files["lgn"],
        bundle.sparse_virtual_ids,
        population="lgn",
        virtual_id_to_node_id=virtual_maps.get("lgn", {}),
        index_cache_dir=shared_index_dir,
    )
    bkg_cache = None
    if bool(include_bkg) and "bkg" in spike_files and bundle.background_virtual_ids:
        bkg_cache = build_spike_cache(
            spike_files["bkg"],
            bundle.background_virtual_ids,
            population="bkg",
            virtual_id_to_node_id=virtual_maps.get("bkg", {}),
            index_cache_dir=shared_index_dir,
        )

    chunks = []
    observed_max = 0
    actual_counts = []
    for row in used_trials.itertuples(index=False):
        if "baseline_start_ms" in used_trials.columns:
            start_ms = float(getattr(row, "baseline_start_ms"))
        else:
            start_ms = float(getattr(row, "stim_start_ms"))
        step = ScheduleStep(
            tag=f"op_train_trial_{int(getattr(row, 'trial_id')):05d}",
            start_sec=start_ms / 1000.0,
            duration_sec=float(window_duration_ms) / 1000.0,
        )
        rows, indices, weights, actual_count = build_window_events(
            lgn_cache,
            bundle.sparse_virtual_ids,
            bundle.all_virtual_id_to_col,
            step,
            total_steps=int(total_steps),
            dt_ms=float(dt_ms),
            background_spike_cache=bkg_cache,
            background_virtual_ids=bundle.background_virtual_ids,
        )
        if rows.size:
            counts = np.bincount(rows.astype(np.intp), minlength=int(total_steps) + 1)
            observed_max = max(observed_max, int(counts.max()))
        chunks.append((rows, indices, weights, int(actual_count)))
        actual_counts.append(int(actual_count))

    capacity = max(int(requested_capacity), int(math.ceil(max(1, observed_max) / 64.0) * 64))
    log(
        "Packing window batch: "
        f"trials={len(chunks)} total_steps={total_steps} "
        f"observed_max_events_per_step={observed_max} capacity={capacity}"
    )
    batch, _, stats = build_window_batch(chunks, total_steps=int(total_steps), max_events_per_step=int(capacity))
    if int(stats["sparse_input_row_overflow_count"]) != 0:
        raise RuntimeError(f"Sparse input overflow at capacity={capacity}: {stats}")
    batch_stats = {
        **stats,
        "trial_count": int(len(chunks)),
        "requested_capacity": int(requested_capacity),
        "observed_max_events_per_step": int(observed_max),
        "actual_events_total": int(np.sum(actual_counts)),
        "actual_events_mean_per_trial": float(np.mean(actual_counts)) if actual_counts else 0.0,
        "include_bkg": bool(include_bkg),
        "shared_spike_index_cache": str(shared_index_dir),
    }
    if bool(packed_batch_disk_cache):
        batch_stats.update(
            {
                "packed_batch_disk_cache": True,
                "packed_batch_disk_cache_hit": False,
                "packed_batch_cache_path": str(cache_path),
            }
        )
        write_packed_trial_batch_cache(
            cache_path=cache_path,
            metadata=cache_metadata,
            batch=batch,
            response_mask=response_mask,
            batch_stats=batch_stats,
        )
    return TrialBatchData(
        batch=batch,
        trials=used_trials,
        trial_indices=np.asarray(trial_indices, dtype=np.int32),
        orientation_weight=orientation_weight,
        orientations_deg=orientations_deg,
        response_mask=response_mask,
        total_steps=int(total_steps),
        window_duration_ms=float(window_duration_ms),
        response_duration_ms=float(response_duration_ms),
        batch_stats=batch_stats,
    )


class LazyTrialBatchCache:
    def __init__(
        self,
        *,
        config_path: Path,
        bundle: Any,
        trials: pd.DataFrame,
        trial_chunks: Sequence[np.ndarray],
        dt_ms: float,
        requested_capacity: int,
        cache_root: Path,
        include_bkg: bool,
        max_resident: int,
        shared_spike_index_cache_dir: Optional[Path] = None,
        packed_batch_disk_cache: bool = False,
    ) -> None:
        self.config_path = Path(config_path)
        self.bundle = bundle
        self.trials = trials
        self.trial_chunks = [np.asarray(chunk, dtype=np.int32) for chunk in trial_chunks]
        self.dt_ms = float(dt_ms)
        self.requested_capacity = int(requested_capacity)
        self.cache_root = Path(cache_root)
        self.include_bkg = bool(include_bkg)
        self.max_resident = max(1, int(max_resident))
        self.shared_spike_index_cache_dir = None if shared_spike_index_cache_dir is None else Path(shared_spike_index_cache_dir)
        self.packed_batch_disk_cache = bool(packed_batch_disk_cache)
        self._resident: Dict[int, TrialBatchData] = {}
        self._lru: List[int] = []
        self._stats: List[Optional[Dict[str, Any]]] = [None for _ in self.trial_chunks]

    def __len__(self) -> int:
        return len(self.trial_chunks)

    def __getitem__(self, index: int) -> TrialBatchData:
        index = int(index)
        if index < 0:
            index += len(self.trial_chunks)
        if index < 0 or index >= len(self.trial_chunks):
            raise IndexError(index)
        if index in self._resident:
            if index in self._lru:
                self._lru.remove(index)
            self._lru.append(index)
            return self._resident[index]
        while len(self._lru) >= self.max_resident:
            evict = self._lru.pop(0)
            self._resident.pop(evict, None)
        batch = build_batched_trial_data_shared_index(
            config_path=self.config_path,
            bundle=self.bundle,
            trials=self.trials,
            trial_indices=self.trial_chunks[index],
            dt_ms=self.dt_ms,
            requested_capacity=self.requested_capacity,
            cache_dir=self.cache_root / f"chunk_{index:03d}",
            include_bkg=self.include_bkg,
            spike_index_cache_dir=self.shared_spike_index_cache_dir,
            packed_batch_disk_cache=self.packed_batch_disk_cache,
        )
        self._resident[index] = batch
        self._lru.append(index)
        self._stats[index] = dict(batch.batch_stats)
        return batch

    def clear(self) -> None:
        self._resident.clear()
        self._lru.clear()

    def stats_list(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for i, stats in enumerate(self._stats):
            if stats is None:
                out.append({"chunk": int(i), "trial_count": int(self.trial_chunks[i].size), "not_built_yet": True})
            else:
                row = dict(stats)
                row["chunk"] = int(i)
                out.append(row)
        return out


def virtual_csr_to_edge_table(csr: CSRSpec, bundle: Any, num_neurons: int) -> VirtualEdgeTable:
    num_virtual = len(bundle.processed_data.connectivity.virtual_id_list)
    indptr = np.asarray(jax.device_get(csr.indptr), dtype=np.int64)
    cols = np.asarray(jax.device_get(csr.cols), dtype=np.int32)
    data = np.asarray(jax.device_get(csr.data), dtype=np.float32)
    row_counts = np.diff(indptr)
    rows = np.repeat(np.arange(row_counts.shape[0], dtype=np.int32), row_counts)
    source = (rows % int(num_virtual)).astype(np.int32, copy=False)
    delay = (rows // int(num_virtual) + 1).astype(np.int32, copy=False)
    target = (cols % int(num_neurons)).astype(np.int32, copy=False)
    receptor = (cols // int(num_neurons)).astype(np.int32, copy=False)
    virtual_ids = np.asarray(bundle.processed_data.connectivity.virtual_id_list, dtype=np.int64)
    return VirtualEdgeTable(
        rows=rows.astype(np.int32, copy=False),
        cols=cols.astype(np.int32, copy=False),
        data=data,
        source=source,
        target=target,
        delay=delay,
        receptor=receptor,
        virtual_id=virtual_ids[source],
        is_added=np.zeros(data.shape, dtype=bool),
        shape=tuple(int(v) for v in csr.shape),
    )


def recurrent_edge_table_to_csr(table: CsrEdgeTable) -> CSRSpec:
    rows = table.rows.astype(np.int64, copy=False)
    if rows.size > 1 and bool(np.any(rows[1:] < rows[:-1])):
        raise ValueError("recurrent edge table must be row-sorted before CSR conversion")
    cols = table.cols.astype(np.int32, copy=False)
    data = table.data.astype(np.float32, copy=False)
    n_rows = int(table.shape[0])
    counts = np.bincount(rows, minlength=n_rows).astype(np.int64, copy=False)
    indptr = np.empty((n_rows + 1,), dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    if int(indptr[-1]) > np.iinfo(np.int32).max:
        raise ValueError(f"CSR nnz={int(indptr[-1])} exceeds int32 capacity")
    return CSRSpec(
        indptr=jnp.asarray(indptr.astype(np.int32, copy=False), dtype=jnp.int32),
        cols=jnp.asarray(cols, dtype=jnp.int32),
        shape=tuple(int(v) for v in table.shape),
        data=jnp.asarray(data, dtype=jnp.float32),
    )


def virtual_edge_table_to_csr(table: VirtualEdgeTable) -> CSRSpec:
    rows = table.rows.astype(np.int64, copy=False)
    if rows.size > 1 and bool(np.any(rows[1:] < rows[:-1])):
        raise ValueError("virtual edge table must be row-sorted before CSR conversion")
    cols = table.cols.astype(np.int32, copy=False)
    data = table.data.astype(np.float32, copy=False)
    n_rows = int(table.shape[0])
    counts = np.bincount(rows, minlength=n_rows).astype(np.int64, copy=False)
    indptr = np.empty((n_rows + 1,), dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    if int(indptr[-1]) > np.iinfo(np.int32).max:
        raise ValueError(f"CSR nnz={int(indptr[-1])} exceeds int32 capacity")
    return CSRSpec(
        indptr=jnp.asarray(indptr.astype(np.int32, copy=False), dtype=jnp.int32),
        cols=jnp.asarray(cols, dtype=jnp.int32),
        shape=tuple(int(v) for v in table.shape),
        data=jnp.asarray(data, dtype=jnp.float32),
    )


def append_recurrent_edges(base: CsrEdgeTable, added: CsrEdgeTable) -> CsrEdgeTable:
    if tuple(base.shape) != tuple(added.shape):
        raise ValueError(f"recurrent shapes differ: {base.shape} vs {added.shape}")
    return CsrEdgeTable(
        rows=np.concatenate([base.rows, added.rows]).astype(np.int32, copy=False),
        cols=np.concatenate([base.cols, added.cols]).astype(np.int32, copy=False),
        data=np.concatenate([base.data, added.data]).astype(np.float32, copy=False),
        source=np.concatenate([base.source, added.source]).astype(np.int32, copy=False),
        target=np.concatenate([base.target, added.target]).astype(np.int32, copy=False),
        delay=np.concatenate([base.delay, added.delay]).astype(np.int32, copy=False),
        receptor=np.concatenate([base.receptor, added.receptor]).astype(np.int32, copy=False),
        distance_um=np.concatenate([base.distance_um, added.distance_um]).astype(np.float32, copy=False),
        is_added=np.concatenate([base.is_added, added.is_added]).astype(bool, copy=False),
        shape=tuple(int(v) for v in base.shape),
    )


def append_virtual_edges(base: VirtualEdgeTable, added: VirtualEdgeTable) -> VirtualEdgeTable:
    if tuple(base.shape) != tuple(added.shape):
        raise ValueError(f"virtual shapes differ: {base.shape} vs {added.shape}")
    return VirtualEdgeTable(
        rows=np.concatenate([base.rows, added.rows]).astype(np.int32, copy=False),
        cols=np.concatenate([base.cols, added.cols]).astype(np.int32, copy=False),
        data=np.concatenate([base.data, added.data]).astype(np.float32, copy=False),
        source=np.concatenate([base.source, added.source]).astype(np.int32, copy=False),
        target=np.concatenate([base.target, added.target]).astype(np.int32, copy=False),
        delay=np.concatenate([base.delay, added.delay]).astype(np.int32, copy=False),
        receptor=np.concatenate([base.receptor, added.receptor]).astype(np.int32, copy=False),
        virtual_id=np.concatenate([base.virtual_id, added.virtual_id]).astype(np.int64, copy=False),
        is_added=np.concatenate([base.is_added, added.is_added]).astype(bool, copy=False),
        shape=tuple(int(v) for v in base.shape),
    )


def layer_scope_mask(bundle: Any, scope: str) -> np.ndarray:
    labels = np.char.lower(np.asarray(bundle.layer_labels).astype(str))
    exc = np.asarray(bundle.is_excitatory, dtype=bool)
    l23 = (np.char.find(labels, "l23") >= 0) | (np.char.find(labels, "l2/3") >= 0) | (np.char.find(labels, "2/3") >= 0)
    l4 = np.char.find(labels, "l4") >= 0
    if str(scope) == "all":
        return np.ones((labels.size,), dtype=bool)
    if str(scope) == "l23":
        return l23
    if str(scope) == "l4_l23":
        return l4 | l23
    if str(scope) == "e_l4_l23":
        return (l4 | l23) & exc
    raise ValueError(f"unknown plastic scope: {scope}")


def organization_op_cell_mask(bundle: Any, args: argparse.Namespace) -> np.ndarray:
    labels = np.char.lower(np.asarray(bundle.layer_labels).astype(str))
    exc = np.asarray(bundle.is_excitatory, dtype=bool)
    l23 = (np.char.find(labels, "l23") >= 0) | (np.char.find(labels, "l2/3") >= 0) | (np.char.find(labels, "2/3") >= 0)
    l4 = np.char.find(labels, "l4") >= 0
    mode = str(args.organization_op_cell_class)
    if mode == "all":
        mask = np.ones((labels.size,), dtype=bool)
    elif mode == "exc":
        mask = exc
    elif mode == "l23e":
        mask = exc & l23
    elif mode == "l4e":
        mask = exc & l4
    elif mode in {"l23e_l4e", "e_l4_l23"}:
        mask = exc & (l23 | l4)
    else:
        raise ValueError(f"unknown organization OP cell class: {mode}")
    if not np.any(mask):
        mask = exc.copy()
    if not np.any(mask):
        mask = np.ones((labels.size,), dtype=bool)
    return mask.astype(bool, copy=False)


def _normalize_to_range(values: np.ndarray, out_max: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros_like(values, dtype=np.float32)
    lo = float(np.min(values[finite]))
    hi = float(np.max(values[finite]))
    if hi <= lo:
        return np.full(values.shape, 0.5 * float(out_max), dtype=np.float32)
    return ((values - lo) / (hi - lo) * float(out_max)).astype(np.float32, copy=False)


def v1_patch_visual_coords(coords_xz: np.ndarray, *, width: float, height: float) -> np.ndarray:
    coords = np.asarray(coords_xz, dtype=np.float32)
    visual_x = _normalize_to_range(coords[:, 0], float(width))
    visual_y = _normalize_to_range(coords[:, 1], float(height))
    return np.stack([visual_x, visual_y], axis=1).astype(np.float32, copy=False)


def load_lgn_rf_coords(model_config: Path) -> LgnRfCoords:
    paths = resolve_sonata_model_paths(Path(model_config).expanduser().resolve())
    lgn_path = paths.node_files.get("lgn")
    if lgn_path is None:
        raise FileNotFoundError(f"No LGN node file was found in model config: {model_config}")
    with h5py.File(lgn_path, "r") as h5:
        root = h5["nodes"]["lgn"]
        node_id = np.asarray(root["node_id"], dtype=np.int64)
        group_id = np.asarray(root["node_group_id"], dtype=np.int64)
        group_index = np.asarray(root["node_group_index"], dtype=np.int64)
        max_node_id = int(np.max(node_id)) if node_id.size else -1
        x_by_node_id = np.full((max_node_id + 1,), np.nan, dtype=np.float32)
        y_by_node_id = np.full((max_node_id + 1,), np.nan, dtype=np.float32)
        for gid in np.unique(group_id).tolist():
            group_name = str(int(gid))
            if group_name not in root:
                continue
            group = root[group_name]
            if "x" not in group or "y" not in group:
                continue
            mask = group_id == int(gid)
            ids = node_id[mask]
            local_idx = group_index[mask]
            x_values = np.asarray(group["x"], dtype=np.float32)
            y_values = np.asarray(group["y"], dtype=np.float32)
            valid = (local_idx >= 0) & (local_idx < x_values.shape[0])
            x_by_node_id[ids[valid]] = x_values[local_idx[valid]]
            y_by_node_id[ids[valid]] = y_values[local_idx[valid]]
    valid_by_node_id = np.isfinite(x_by_node_id) & np.isfinite(y_by_node_id)
    if not np.any(valid_by_node_id):
        raise ValueError(f"LGN node file does not contain usable x/y RF coordinates: {lgn_path}")
    return LgnRfCoords(
        path=str(lgn_path),
        x_by_node_id=x_by_node_id,
        y_by_node_id=y_by_node_id,
        valid_by_node_id=valid_by_node_id,
    )


def virtual_lgn_rf_distances_px(
    table: VirtualEdgeTable,
    edge_idx: np.ndarray,
    coords_xz: np.ndarray,
    args: argparse.Namespace,
    lgn_rf: LgnRfCoords,
) -> np.ndarray:
    edge_idx = np.asarray(edge_idx, dtype=np.int64)
    if edge_idx.size == 0:
        return np.zeros((0,), dtype=np.float32)
    visual_coords = v1_patch_visual_coords(coords_xz, width=float(args.width), height=float(args.height))
    lgn_node_id = (-table.virtual_id[edge_idx].astype(np.int64) - 1).astype(np.int64, copy=False)
    distance = np.full((edge_idx.size,), np.inf, dtype=np.float32)
    valid_lgn = (lgn_node_id >= 0) & (lgn_node_id < lgn_rf.valid_by_node_id.shape[0])
    if np.any(valid_lgn):
        valid_pos = np.flatnonzero(valid_lgn)
        valid_node = lgn_node_id[valid_pos]
        valid_lgn[valid_pos] = lgn_rf.valid_by_node_id[valid_node]
    if np.any(valid_lgn):
        dx = lgn_rf.x_by_node_id[lgn_node_id[valid_lgn]] - visual_coords[table.target[edge_idx[valid_lgn]], 0]
        dy = lgn_rf.y_by_node_id[lgn_node_id[valid_lgn]] - visual_coords[table.target[edge_idx[valid_lgn]], 1]
        distance[valid_lgn] = np.sqrt(dx * dx + dy * dy).astype(np.float32, copy=False)
    return distance


def _topk_positions_by_group(group: np.ndarray, score: np.ndarray, k: int) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    if int(k) <= 0 or group.size == 0:
        return np.arange(group.size, dtype=np.int64)
    order = np.lexsort((-score, group))
    sorted_group = group[order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    counts = np.diff(np.r_[starts, sorted_group.size])
    ranks = np.arange(sorted_group.size, dtype=np.int64) - np.repeat(starts, counts)
    return order[ranks < int(k)].astype(np.int64, copy=False)


def _cap_positions_balanced_by_group(
    group: np.ndarray,
    score: np.ndarray,
    max_count: int,
    *,
    seed: int,
) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n = int(group.size)
    max_count = int(max_count)
    if max_count <= 0 or n <= max_count:
        return np.arange(n, dtype=np.int64)
    unique_groups = np.unique(group)
    if unique_groups.size == 0:
        return np.zeros((0,), dtype=np.int64)
    quota = max(1, max_count // int(unique_groups.size))
    keep = np.zeros((n,), dtype=bool)
    first = _topk_positions_by_group(group, score, quota)
    keep[first] = True
    keep_count = int(np.count_nonzero(keep))
    if keep_count > max_count:
        rng = np.random.default_rng(int(seed))
        first_score = np.maximum(score[first], 0.0)
        if float(np.sum(first_score)) > 0.0:
            p = first_score / np.sum(first_score)
            chosen = rng.choice(first, size=max_count, replace=False, p=p)
        else:
            chosen = rng.choice(first, size=max_count, replace=False)
        return np.sort(chosen.astype(np.int64, copy=False))
    remaining_slots = max_count - keep_count
    if remaining_slots > 0:
        rest = np.flatnonzero(~keep)
        if rest.size:
            rng = np.random.default_rng(int(seed))
            rest_score = np.maximum(score[rest], 0.0)
            take = min(int(remaining_slots), int(rest.size))
            if float(np.sum(rest_score)) > 0.0:
                p = rest_score / np.sum(rest_score)
                extra = rng.choice(rest, size=take, replace=False, p=p)
            else:
                extra = rng.choice(rest, size=take, replace=False)
        keep[extra] = True
    return np.sort(np.flatnonzero(keep).astype(np.int64, copy=False))


def _cap_positions_preserve_class_ratio_by_group(
    group: np.ndarray,
    class_id: np.ndarray,
    score: np.ndarray,
    max_count: int,
    *,
    seed: int,
) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    class_id = np.asarray(class_id, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n = int(group.size)
    max_count = int(max_count)
    if max_count <= 0 or n <= max_count:
        return np.arange(n, dtype=np.int64)
    if class_id.shape[0] != n:
        raise ValueError("class_id must be aligned with group")

    classes, counts = np.unique(class_id, return_counts=True)
    if classes.size == 0:
        return np.zeros((0,), dtype=np.int64)

    quota_float = max_count * counts.astype(np.float64) / max(float(n), 1.0)
    quotas = np.floor(quota_float).astype(np.int64)
    if max_count >= int(classes.size):
        quotas = np.where((counts > 0) & (quotas == 0), 1, quotas)
    quotas = np.minimum(quotas, counts.astype(np.int64))

    while int(np.sum(quotas)) > max_count:
        removable = np.flatnonzero(quotas > 0)
        if removable.size == 0:
            break
        frac = quota_float[removable] - np.floor(quota_float[removable])
        take = int(removable[np.lexsort((counts[removable], frac))[0]])
        quotas[take] -= 1

    remaining = max_count - int(np.sum(quotas))
    if remaining > 0:
        available = np.flatnonzero(quotas < counts)
        if available.size:
            frac = quota_float[available] - np.floor(quota_float[available])
            order = available[np.argsort(-frac, kind="stable")]
            for pos in order.tolist():
                if remaining <= 0:
                    break
                add = min(int(counts[pos] - quotas[pos]), int(remaining))
                quotas[pos] += add
                remaining -= add

    kept: List[np.ndarray] = []
    for cls, quota in zip(classes.tolist(), quotas.tolist()):
        local = np.flatnonzero(class_id == int(cls))
        if local.size == 0 or int(quota) <= 0:
            continue
        local_keep = _cap_positions_balanced_by_group(
            group[local],
            score[local],
            int(quota),
            seed=int(seed) + int(cls) * 9973,
        )
        kept.append(local[local_keep].astype(np.int64, copy=False))

    if not kept:
        return np.zeros((0,), dtype=np.int64)

    keep = np.zeros((n,), dtype=bool)
    keep[np.concatenate(kept)] = True
    if int(np.count_nonzero(keep)) < max_count:
        rest = np.flatnonzero(~keep)
        if rest.size:
            fill = _cap_positions_balanced_by_group(
                group[rest],
                score[rest],
                max_count - int(np.count_nonzero(keep)),
                seed=int(seed) + 7919,
            )
            keep[rest[fill]] = True
    return np.sort(np.flatnonzero(keep).astype(np.int64, copy=False))


def _packed_edge_keys(rows: np.ndarray, cols: np.ndarray, n_cols: int) -> np.ndarray:
    return np.asarray(rows, dtype=np.int64) * np.int64(n_cols) + np.asarray(cols, dtype=np.int64)


def _existing_edge_mask(rows: np.ndarray, cols: np.ndarray, sorted_keys: np.ndarray, n_cols: int) -> np.ndarray:
    if rows.size == 0 or sorted_keys.size == 0:
        return np.zeros(rows.shape, dtype=bool)
    keys = _packed_edge_keys(rows, cols, n_cols)
    pos = np.searchsorted(sorted_keys, keys)
    in_range = pos < int(sorted_keys.size)
    out = np.zeros(keys.shape, dtype=bool)
    if np.any(in_range):
        out[in_range] = sorted_keys[pos[in_range]] == keys[in_range]
    return out


def _packed_source_target_keys(source: np.ndarray, target: np.ndarray, num_neurons: int) -> np.ndarray:
    return np.asarray(source, dtype=np.int64) * np.int64(num_neurons) + np.asarray(target, dtype=np.int64)


def _packed_source_target_receptor_keys(source: np.ndarray, target: np.ndarray, receptor: np.ndarray, num_neurons: int) -> np.ndarray:
    return _packed_source_target_keys(source, target, num_neurons) * np.int64(4) + np.asarray(receptor, dtype=np.int64)


def _existing_sorted_key_mask(keys: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    keys = np.asarray(keys, dtype=np.int64)
    if keys.size == 0 or sorted_keys.size == 0:
        return np.zeros(keys.shape, dtype=bool)
    pos = np.searchsorted(sorted_keys, keys)
    in_range = pos < int(sorted_keys.size)
    out = np.zeros(keys.shape, dtype=bool)
    if np.any(in_range):
        out[in_range] = sorted_keys[pos[in_range]] == keys[in_range]
    return out


def _weighted_k_positions_by_group(group: np.ndarray, weight: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    weight = np.asarray(weight, dtype=np.float64)
    if int(k) <= 0 or group.size == 0:
        return np.arange(group.size, dtype=np.int64)
    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    stops = np.r_[starts[1:], sorted_group.size]
    keep: List[np.ndarray] = []
    for start, stop in zip(starts.tolist(), stops.tolist()):
        pos = order[int(start) : int(stop)]
        if pos.size <= int(k):
            keep.append(pos.astype(np.int64, copy=False))
            continue
        score = np.maximum(weight[pos], 0.0)
        if float(np.sum(score)) > 0.0:
            p = score / float(np.sum(score))
            chosen = rng.choice(pos, size=int(k), replace=False, p=p)
        else:
            chosen = rng.choice(pos, size=int(k), replace=False)
        keep.append(np.asarray(chosen, dtype=np.int64))
    if not keep:
        return np.zeros((0,), dtype=np.int64)
    return np.sort(np.concatenate(keep).astype(np.int64, copy=False))


def _weighted_annulus_quota_positions_by_group(
    group: np.ndarray,
    weight: np.ndarray,
    annulus_mask: np.ndarray,
    annulus_k: int,
    total_k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    weight = np.asarray(weight, dtype=np.float64)
    annulus_mask = np.asarray(annulus_mask, dtype=bool)
    if int(total_k) <= 0 or group.size == 0:
        return np.arange(group.size, dtype=np.int64)
    if int(annulus_k) <= 0 or not np.any(annulus_mask):
        return _weighted_k_positions_by_group(group, weight, int(total_k), rng)

    def choose(pos: np.ndarray, k: int) -> np.ndarray:
        pos = np.asarray(pos, dtype=np.int64)
        if int(k) <= 0 or pos.size == 0:
            return np.zeros((0,), dtype=np.int64)
        if pos.size <= int(k):
            return pos.astype(np.int64, copy=False)
        score = np.maximum(weight[pos], 0.0)
        if float(np.sum(score)) > 0.0:
            return rng.choice(pos, size=int(k), replace=False, p=score / float(np.sum(score))).astype(np.int64, copy=False)
        return rng.choice(pos, size=int(k), replace=False).astype(np.int64, copy=False)

    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    stops = np.r_[starts[1:], sorted_group.size]
    keep: List[np.ndarray] = []
    ann_k = max(0, min(int(annulus_k), int(total_k)))
    for start, stop in zip(starts.tolist(), stops.tolist()):
        pos = order[int(start) : int(stop)]
        ann_pos = pos[annulus_mask[pos]]
        selected = choose(ann_pos, min(ann_k, int(ann_pos.size)))
        remaining_k = min(int(total_k) - int(selected.size), int(pos.size) - int(selected.size))
        if remaining_k > 0:
            if selected.size:
                rem_pos = pos[~np.isin(pos, selected, assume_unique=False)]
            else:
                rem_pos = pos
            fill = choose(rem_pos, remaining_k)
            selected = np.concatenate([selected, fill]).astype(np.int64, copy=False)
        if selected.size:
            keep.append(selected.astype(np.int64, copy=False))
    if not keep:
        return np.zeros((0,), dtype=np.int64)
    return np.sort(np.concatenate(keep).astype(np.int64, copy=False))


def _weighted_spatial_quota_pick(
    pos: np.ndarray,
    weight: np.ndarray,
    spatial_bin: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.int64)
    if int(k) <= 0 or pos.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if pos.size <= int(k):
        return pos.astype(np.int64, copy=False)
    spatial = np.asarray(spatial_bin, dtype=np.int64)
    score_all = np.maximum(np.asarray(weight, dtype=np.float64), 0.0)
    bin_values = np.unique(spatial[pos])
    if bin_values.size <= 1:
        score = score_all[pos]
        if float(np.sum(score)) > 0.0:
            return rng.choice(pos, size=int(k), replace=False, p=score / float(np.sum(score))).astype(np.int64, copy=False)
        return rng.choice(pos, size=int(k), replace=False).astype(np.int64, copy=False)

    bin_scores = np.asarray(
        [float(np.sum(score_all[pos[spatial[pos] == int(bin_key)]])) for bin_key in bin_values.tolist()],
        dtype=np.float64,
    )
    first_bin_count = min(int(k), int(bin_values.size))
    if bin_values.size > first_bin_count:
        if float(np.sum(bin_scores)) > 0.0:
            chosen_bins = rng.choice(bin_values, size=first_bin_count, replace=False, p=bin_scores / float(np.sum(bin_scores)))
        else:
            chosen_bins = rng.choice(bin_values, size=first_bin_count, replace=False)
    else:
        chosen_bins = bin_values

    selected: List[np.ndarray] = []
    for bin_key in np.asarray(chosen_bins, dtype=np.int64).tolist():
        bin_pos = pos[spatial[pos] == int(bin_key)]
        if bin_pos.size == 0:
            continue
        score = score_all[bin_pos]
        if float(np.sum(score)) > 0.0:
            chosen = rng.choice(bin_pos, size=1, replace=False, p=score / float(np.sum(score))).astype(np.int64, copy=False)
        else:
            chosen = rng.choice(bin_pos, size=1, replace=False).astype(np.int64, copy=False)
        selected.append(chosen)

    if selected:
        selected_arr = np.unique(np.concatenate(selected).astype(np.int64, copy=False))
    else:
        selected_arr = np.zeros((0,), dtype=np.int64)
    remaining_k = int(k) - int(selected_arr.size)
    if remaining_k > 0:
        remaining = pos[~np.isin(pos, selected_arr, assume_unique=False)]
        if remaining.size:
            score = score_all[remaining]
            take = min(int(remaining_k), int(remaining.size))
            if float(np.sum(score)) > 0.0:
                fill = rng.choice(remaining, size=take, replace=False, p=score / float(np.sum(score))).astype(np.int64, copy=False)
            else:
                fill = rng.choice(remaining, size=take, replace=False).astype(np.int64, copy=False)
            selected_arr = np.concatenate([selected_arr, fill]).astype(np.int64, copy=False)
    return np.asarray(selected_arr, dtype=np.int64)


def _weighted_spatial_quota_positions_by_group(
    group: np.ndarray,
    weight: np.ndarray,
    spatial_bin: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    if int(k) <= 0 or group.size == 0:
        return np.arange(group.size, dtype=np.int64)
    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    stops = np.r_[starts[1:], sorted_group.size]
    keep: List[np.ndarray] = []
    for start, stop in zip(starts.tolist(), stops.tolist()):
        pos = order[int(start) : int(stop)]
        chosen = _weighted_spatial_quota_pick(pos, weight, spatial_bin, int(k), rng)
        if chosen.size:
            keep.append(chosen.astype(np.int64, copy=False))
    if not keep:
        return np.zeros((0,), dtype=np.int64)
    return np.sort(np.concatenate(keep).astype(np.int64, copy=False))


def _weighted_annulus_spatial_quota_positions_by_group(
    group: np.ndarray,
    weight: np.ndarray,
    annulus_mask: np.ndarray,
    spatial_bin: np.ndarray,
    annulus_k: int,
    total_k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    annulus_mask = np.asarray(annulus_mask, dtype=bool)
    if int(total_k) <= 0 or group.size == 0:
        return np.arange(group.size, dtype=np.int64)
    if int(annulus_k) <= 0 or not np.any(annulus_mask):
        return _weighted_spatial_quota_positions_by_group(group, weight, spatial_bin, int(total_k), rng)

    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    stops = np.r_[starts[1:], sorted_group.size]
    keep: List[np.ndarray] = []
    ann_k = max(0, min(int(annulus_k), int(total_k)))
    for start, stop in zip(starts.tolist(), stops.tolist()):
        pos = order[int(start) : int(stop)]
        ann_pos = pos[annulus_mask[pos]]
        selected = _weighted_spatial_quota_pick(ann_pos, weight, spatial_bin, min(ann_k, int(ann_pos.size)), rng)
        remaining_k = min(int(total_k) - int(selected.size), int(pos.size) - int(selected.size))
        if remaining_k > 0:
            rem_pos = pos[~np.isin(pos, selected, assume_unique=False)] if selected.size else pos
            fill = _weighted_spatial_quota_pick(rem_pos, weight, spatial_bin, remaining_k, rng)
            selected = np.concatenate([selected, fill]).astype(np.int64, copy=False)
        if selected.size:
            keep.append(selected.astype(np.int64, copy=False))
    if not keep:
        return np.zeros((0,), dtype=np.int64)
    return np.sort(np.concatenate(keep).astype(np.int64, copy=False))


def _candidate_query_k(source_count: int, fan_in: int, args: argparse.Namespace) -> int:
    if int(source_count) <= 0 or int(fan_in) <= 0:
        return 0
    slack_factor = max(1, int(args.candidate_query_slack_factor))
    extra = max(0, int(args.candidate_query_extra))
    requested = max(int(fan_in), int(fan_in) * slack_factor, int(fan_in) + extra)
    return min(int(source_count), int(requested))


def _stable_layer_codes(layer_labels: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    labels = np.char.lower(np.asarray(layer_labels).astype(str))
    names = sorted(set(labels.tolist()))
    lookup = {name: idx for idx, name in enumerate(names)}
    codes = np.asarray([lookup[str(label)] for label in labels.tolist()], dtype=np.int32)
    return codes, names


def _distance_bins(distances_um: np.ndarray, *, bin_um: float, num_bins: int) -> np.ndarray:
    distances = np.asarray(distances_um, dtype=np.float32)
    bins = np.floor(np.maximum(distances, 0.0) / max(float(bin_um), 1.0)).astype(np.int64)
    return np.clip(bins, 0, max(int(num_bins) - 1, 0)).astype(np.int32, copy=False)


def build_recurrent_candidate_prior(
    base: CsrEdgeTable,
    bundle: Any,
    args: argparse.Namespace,
) -> RecurrentCandidatePrior:
    layer_codes, layer_names = _stable_layer_codes(np.asarray(bundle.layer_labels))
    num_layers = int(max(len(layer_names), 1))
    finite_dist = np.asarray(base.distance_um, dtype=np.float32)
    finite_dist = finite_dist[np.isfinite(finite_dist) & (finite_dist >= 0.0)]
    max_candidate_radius = max(float(args.local_exc_radius_um), float(args.local_inh_radius_um), 1.0)
    max_distance = max(float(np.max(finite_dist)) if finite_dist.size else max_candidate_radius, max_candidate_radius)
    bin_um = max(float(args.candidate_recurrent_prior_bin_um), 1.0)
    num_bins = max(1, int(math.ceil(max_distance / bin_um)) + 1)
    max_delay = max(1, int(np.max(base.delay)) if base.delay.size else 1)

    edge_count_by_layer = np.zeros((4, num_layers, num_layers, num_bins), dtype=np.float64)
    delay_counts_by_layer = np.zeros((4, num_layers, num_layers, num_bins, max_delay + 1), dtype=np.float64)
    valid = (
        np.isfinite(base.distance_um)
        & (base.receptor >= 0)
        & (base.receptor < 4)
        & (base.delay >= 1)
        & (base.delay <= max_delay)
    )
    if np.any(valid):
        source = np.asarray(base.source[valid], dtype=np.int64)
        target = np.asarray(base.target[valid], dtype=np.int64)
        receptor = np.asarray(base.receptor[valid], dtype=np.int64)
        delay = np.asarray(base.delay[valid], dtype=np.int64)
        src_layer = np.asarray(layer_codes[source], dtype=np.int64)
        tgt_layer = np.asarray(layer_codes[target], dtype=np.int64)
        dist_bin = _distance_bins(base.distance_um[valid], bin_um=bin_um, num_bins=num_bins).astype(np.int64, copy=False)
        np.add.at(edge_count_by_layer, (receptor, src_layer, tgt_layer, dist_bin), 1.0)
        np.add.at(delay_counts_by_layer, (receptor, src_layer, tgt_layer, dist_bin, delay), 1.0)

    edge_count_by_receptor = np.sum(edge_count_by_layer, axis=(1, 2))
    delay_counts_by_receptor_bin = np.sum(delay_counts_by_layer, axis=(1, 2))
    delay_counts_by_receptor = np.sum(delay_counts_by_receptor_bin, axis=1)
    pseudocount = max(float(args.candidate_recurrent_prior_pseudocount), 0.0)
    prior_by_layer = edge_count_by_layer + pseudocount
    layer_norm = np.sum(prior_by_layer, axis=-1, keepdims=True)
    prior_by_layer = prior_by_layer / np.maximum(layer_norm, 1.0e-12)
    prior_by_receptor = edge_count_by_receptor + pseudocount
    receptor_norm = np.sum(prior_by_receptor, axis=-1, keepdims=True)
    prior_by_receptor = prior_by_receptor / np.maximum(receptor_norm, 1.0e-12)
    return RecurrentCandidatePrior(
        layer_names=layer_names,
        layer_codes=layer_codes.astype(np.int32, copy=False),
        distance_bin_um=float(bin_um),
        num_distance_bins=int(num_bins),
        max_delay=int(max_delay),
        prior_by_layer=prior_by_layer.astype(np.float32, copy=False),
        prior_by_receptor=prior_by_receptor.astype(np.float32, copy=False),
        edge_count_by_layer=edge_count_by_layer.astype(np.float32, copy=False),
        edge_count_by_receptor=edge_count_by_receptor.astype(np.float32, copy=False),
        delay_counts_by_layer=delay_counts_by_layer.astype(np.float32, copy=False),
        delay_counts_by_receptor_bin=delay_counts_by_receptor_bin.astype(np.float32, copy=False),
        delay_counts_by_receptor=delay_counts_by_receptor.astype(np.float32, copy=False),
    )


def recurrent_candidate_prior_values(
    prior: RecurrentCandidatePrior,
    *,
    mode: str,
    receptor: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    distance_um: np.ndarray,
    min_samples: int,
    power: float,
) -> np.ndarray:
    receptor_i = np.clip(np.asarray(receptor, dtype=np.int64), 0, 3)
    dist_bin = _distance_bins(distance_um, bin_um=prior.distance_bin_um, num_bins=prior.num_distance_bins).astype(np.int64, copy=False)
    values = prior.prior_by_receptor[receptor_i, dist_bin].astype(np.float64, copy=False)
    if str(mode) == "layer_receptor_distance":
        source_layer = prior.layer_codes[np.asarray(source, dtype=np.int64)].astype(np.int64, copy=False)
        target_layer = prior.layer_codes[np.asarray(target, dtype=np.int64)].astype(np.int64, copy=False)
        layer_values = prior.prior_by_layer[receptor_i, source_layer, target_layer, dist_bin].astype(np.float64, copy=False)
        layer_counts = np.sum(prior.edge_count_by_layer[receptor_i, source_layer, target_layer, :], axis=-1)
        values = np.where(layer_counts >= max(int(min_samples), 1), layer_values, values)
    values = np.maximum(values, 1.0e-12)
    if float(power) != 1.0:
        values = np.power(values, float(power))
    return values.astype(np.float64, copy=False)


def _sample_delays_from_counts(counts: np.ndarray, size: int, rng: np.random.Generator, fallback_delay: int = 1) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    if counts.size <= 1 or int(size) <= 0:
        return np.full((int(size),), int(fallback_delay), dtype=np.int32)
    weights = np.maximum(counts[1:], 0.0)
    total = float(np.sum(weights))
    if total <= 0.0:
        return np.full((int(size),), int(fallback_delay), dtype=np.int32)
    values = np.arange(1, counts.size, dtype=np.int32)
    return rng.choice(values, size=int(size), replace=True, p=weights / total).astype(np.int32, copy=False)


def sample_recurrent_candidate_delays(
    prior: RecurrentCandidatePrior,
    *,
    mode: str,
    receptor: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    distance_um: np.ndarray,
    min_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    receptor_i = np.clip(np.asarray(receptor, dtype=np.int64), 0, 3)
    out = np.ones((receptor_i.size,), dtype=np.int32)
    if str(mode) == "one" or receptor_i.size == 0:
        return out
    min_count = max(int(min_samples), 1)
    dist_bin = _distance_bins(distance_um, bin_um=prior.distance_bin_um, num_bins=prior.num_distance_bins).astype(np.int64, copy=False)

    if str(mode) == "receptor":
        keys = receptor_i
    elif str(mode) == "receptor_distance":
        keys = receptor_i * int(prior.num_distance_bins) + dist_bin
    elif str(mode) == "layer_receptor_distance":
        num_layers = int(len(prior.layer_names))
        src_layer = prior.layer_codes[np.asarray(source, dtype=np.int64)].astype(np.int64, copy=False)
        tgt_layer = prior.layer_codes[np.asarray(target, dtype=np.int64)].astype(np.int64, copy=False)
        keys = (((receptor_i * num_layers + src_layer) * num_layers + tgt_layer) * int(prior.num_distance_bins) + dist_bin)
    else:
        raise ValueError(f"unknown candidate delay mode: {mode}")

    delay_fallback = int(np.argmax(np.sum(prior.delay_counts_by_receptor, axis=0)))
    delay_fallback = max(delay_fallback, 1)
    for key in np.unique(keys).tolist():
        local = np.flatnonzero(keys == int(key))
        if local.size == 0:
            continue
        r = int(receptor_i[local[0]])
        b = int(dist_bin[local[0]])
        counts = prior.delay_counts_by_receptor[r]
        if str(mode) in {"receptor_distance", "layer_receptor_distance"}:
            rb_counts = prior.delay_counts_by_receptor_bin[r, b]
            if float(np.sum(rb_counts)) >= float(min_count):
                counts = rb_counts
        if str(mode) == "layer_receptor_distance":
            num_layers = int(len(prior.layer_names))
            src_l = int(prior.layer_codes[int(source[local[0]])])
            tgt_l = int(prior.layer_codes[int(target[local[0]])])
            layer_counts = prior.delay_counts_by_layer[r, src_l, tgt_l, b]
            if float(np.sum(layer_counts)) >= float(min_count):
                counts = layer_counts
        out[local] = _sample_delays_from_counts(counts, int(local.size), rng, fallback_delay=delay_fallback)
    return out.astype(np.int32, copy=False)


def sort_recurrent_edge_table(table: CsrEdgeTable) -> CsrEdgeTable:
    order = np.lexsort((table.cols.astype(np.int64), table.rows.astype(np.int64)))
    return CsrEdgeTable(
        rows=table.rows[order].astype(np.int32, copy=False),
        cols=table.cols[order].astype(np.int32, copy=False),
        data=table.data[order].astype(np.float32, copy=False),
        source=table.source[order].astype(np.int32, copy=False),
        target=table.target[order].astype(np.int32, copy=False),
        delay=table.delay[order].astype(np.int32, copy=False),
        receptor=table.receptor[order].astype(np.int32, copy=False),
        distance_um=table.distance_um[order].astype(np.float32, copy=False),
        is_added=table.is_added[order].astype(bool, copy=False),
        shape=tuple(int(v) for v in table.shape),
    )


def sort_virtual_edge_table(table: VirtualEdgeTable) -> VirtualEdgeTable:
    order = np.lexsort((table.cols.astype(np.int64), table.rows.astype(np.int64)))
    return VirtualEdgeTable(
        rows=table.rows[order].astype(np.int32, copy=False),
        cols=table.cols[order].astype(np.int32, copy=False),
        data=table.data[order].astype(np.float32, copy=False),
        source=table.source[order].astype(np.int32, copy=False),
        target=table.target[order].astype(np.int32, copy=False),
        delay=table.delay[order].astype(np.int32, copy=False),
        receptor=table.receptor[order].astype(np.int32, copy=False),
        virtual_id=table.virtual_id[order].astype(np.int64, copy=False),
        is_added=table.is_added[order].astype(bool, copy=False),
        shape=tuple(int(v) for v in table.shape),
    )


def build_lissom_recurrent_candidate_edges(
    base: CsrEdgeTable,
    bundle: Any,
    coords_xz: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[CsrEdgeTable, Dict[str, Any]]:
    fan_in_e = int(args.candidate_recurrent_fan_in if args.candidate_recurrent_fan_in_e is None else args.candidate_recurrent_fan_in_e)
    fan_in_i = int(args.candidate_recurrent_fan_in_i)

    def empty_result(reason: str, group_meta: Optional[Dict[str, Any]] = None) -> Tuple[CsrEdgeTable, Dict[str, Any]]:
        empty = CsrEdgeTable(
            rows=np.zeros((0,), dtype=np.int32),
            cols=np.zeros((0,), dtype=np.int32),
            data=np.zeros((0,), dtype=np.float32),
            source=np.zeros((0,), dtype=np.int32),
            target=np.zeros((0,), dtype=np.int32),
            delay=np.zeros((0,), dtype=np.int32),
            receptor=np.zeros((0,), dtype=np.int32),
            distance_um=np.zeros((0,), dtype=np.float32),
            is_added=np.zeros((0,), dtype=bool),
            shape=tuple(int(v) for v in base.shape),
        )
        meta: Dict[str, Any] = {
            "added_edges": 0,
            "reason": reason,
            "fan_in_e": fan_in_e,
            "fan_in_i": fan_in_i,
            "local_exc_radius_um": float(args.local_exc_radius_um),
            "local_inh_radius_um": float(args.local_inh_radius_um),
            "local_exc_sigma_um": float(args.local_exc_sigma_um),
            "local_inh_sigma_um": float(args.local_inh_sigma_um),
        }
        if group_meta:
            meta["groups"] = group_meta
        return empty, meta

    if (fan_in_e <= 0 or float(args.local_exc_radius_um) <= 0.0) and (fan_in_i <= 0 or float(args.local_inh_radius_um) <= 0.0):
        return empty_result("candidate recurrent disabled")

    allowed = layer_scope_mask(bundle, str(args.plastic_scope))
    is_exc = np.asarray(bundle.is_excitatory, dtype=bool)
    targets = np.flatnonzero(allowed).astype(np.int32)
    if targets.size == 0:
        raise ValueError("Cannot build recurrent LISSOM candidates without allowed targets")
    coords = np.asarray(coords_xz, dtype=np.float32)
    n = int(is_exc.size)
    n_cols = int(base.shape[1])
    existing_keys = np.sort(_packed_edge_keys(base.rows, base.cols, n_cols))
    existing_source_target_keys = np.sort(_packed_source_target_keys(base.source, base.target, n))
    existing_source_target_receptor_keys = np.sort(_packed_source_target_receptor_keys(base.source, base.target, base.receptor, n))
    rng = np.random.default_rng(int(args.plastic_seed) + 101)
    prior = build_recurrent_candidate_prior(base, bundle, args)

    rows_all: List[np.ndarray] = []
    cols_all: List[np.ndarray] = []
    data_all: List[np.ndarray] = []
    source_all: List[np.ndarray] = []
    target_all: List[np.ndarray] = []
    delay_all: List[np.ndarray] = []
    receptor_all: List[np.ndarray] = []
    dist_all: List[np.ndarray] = []
    group_meta: Dict[str, Any] = {}

    def receptor_for_group(source_is_exc: bool, target: np.ndarray) -> np.ndarray:
        target_is_exc = is_exc[np.asarray(target, dtype=np.int64)]
        if bool(source_is_exc):
            return np.where(target_is_exc, 0, 2).astype(np.int32, copy=False)
        return np.where(target_is_exc, 1, 3).astype(np.int32, copy=False)

    def add_source_group(
        *,
        group_name: str,
        source_mask: np.ndarray,
        source_is_exc: bool,
        fan_in: int,
        radius_um: float,
        sigma_um: float,
        sign: float,
    ) -> None:
        sources = np.flatnonzero(allowed & np.asarray(source_mask, dtype=bool)).astype(np.int32)
        meta: Dict[str, Any] = {
            "fan_in": int(fan_in),
            "radius_um": float(radius_um),
            "sigma_um": float(sigma_um),
            "candidate_sources": int(sources.size),
            "angular_sectors": int(args.candidate_recurrent_angular_sectors),
            "radial_bins": int(args.candidate_recurrent_radial_bins_e if bool(source_is_exc) else args.candidate_recurrent_radial_bins_i),
            "spatial_quota_mode": str(args.candidate_recurrent_spatial_quota_mode),
            "added_edges": 0,
        }
        if not bool(source_is_exc):
            meta.update(
                {
                    "annulus_inner_um": float(args.candidate_inh_annulus_inner_um),
                    "annulus_outer_um": float(args.candidate_inh_annulus_outer_um),
                    "annulus_fraction": float(args.candidate_inh_annulus_fraction),
                    "annulus_query_k": int(args.candidate_inh_annulus_query_k),
                }
            )
        if int(fan_in) <= 0 or float(radius_um) <= 0.0 or sources.size == 0:
            meta["reason"] = "disabled_or_empty_sources"
            group_meta[group_name] = meta
            return

        tree = cKDTree(coords[sources])
        sigma = max(float(sigma_um), 1.0)
        query_k = _candidate_query_k(int(sources.size), int(fan_in), args)
        if not bool(source_is_exc) and int(args.candidate_inh_annulus_query_k) > 0:
            query_k = min(int(sources.size), max(int(query_k), int(args.candidate_inh_annulus_query_k)))
        target_chunk_size = max(1, int(args.candidate_target_chunk_size))
        selected_row_parts: List[np.ndarray] = []
        selected_col_parts: List[np.ndarray] = []
        selected_source_parts: List[np.ndarray] = []
        selected_target_parts: List[np.ndarray] = []
        selected_delay_parts: List[np.ndarray] = []
        selected_receptor_parts: List[np.ndarray] = []
        selected_dist_parts: List[np.ndarray] = []
        candidate_count_before_existing = 0
        candidate_count_after_pair_filter = 0
        candidate_count_after_existing = 0
        selected_annulus_edges = 0
        for target_start in range(0, int(targets.size), target_chunk_size):
            target_stop = min(target_start + target_chunk_size, int(targets.size))
            target_chunk = targets[target_start:target_stop]
            dist, pos = tree.query(coords[target_chunk], k=query_k, distance_upper_bound=float(radius_um))
            dist = np.asarray(dist, dtype=np.float32)
            pos = np.asarray(pos, dtype=np.int64)
            if dist.ndim == 1:
                dist = dist[:, None]
                pos = pos[:, None]
            target_pos_mat = np.broadcast_to(
                np.arange(target_start, target_stop, dtype=np.int32)[:, None],
                pos.shape,
            )
            valid = np.isfinite(dist) & (pos >= 0) & (pos < int(sources.size))
            src_mat = np.full(pos.shape, -1, dtype=np.int32)
            src_mat[valid] = sources[pos[valid]]
            tgt_mat = np.broadcast_to(target_chunk[:, None], pos.shape).astype(np.int32, copy=False)
            valid &= src_mat != tgt_mat
            if not np.any(valid):
                continue
            source = src_mat[valid].astype(np.int32, copy=False)
            target = tgt_mat[valid].astype(np.int32, copy=False)
            dist_out = dist[valid].astype(np.float32, copy=False)
            target_pos = target_pos_mat[valid].astype(np.int64, copy=False)
            receptor = receptor_for_group(bool(source_is_exc), target)
            candidate_count_before_existing += int(source.size)
            duplicate_policy = str(args.candidate_recurrent_duplicate_policy)
            if source.size and duplicate_policy == "source_target":
                keep = ~_existing_sorted_key_mask(_packed_source_target_keys(source, target, n), existing_source_target_keys)
                source = source[keep]
                target = target[keep]
                receptor = receptor[keep]
                dist_out = dist_out[keep]
                target_pos = target_pos[keep]
            elif source.size and duplicate_policy == "source_target_receptor":
                keep = ~_existing_sorted_key_mask(
                    _packed_source_target_receptor_keys(source, target, receptor, n),
                    existing_source_target_receptor_keys,
                )
                source = source[keep]
                target = target[keep]
                receptor = receptor[keep]
                dist_out = dist_out[keep]
                target_pos = target_pos[keep]
            candidate_count_after_pair_filter += int(source.size)
            delay = sample_recurrent_candidate_delays(
                prior,
                mode=str(args.candidate_delay_mode),
                receptor=receptor,
                source=source,
                target=target,
                distance_um=dist_out,
                min_samples=int(args.candidate_recurrent_prior_min_samples),
                rng=rng,
            )
            rows = ((delay.astype(np.int64) - 1) * int(n) + source.astype(np.int64)).astype(np.int32, copy=False)
            cols = (receptor.astype(np.int64) * int(n) + target.astype(np.int64)).astype(np.int32, copy=False)
            if rows.size:
                keep = ~_existing_edge_mask(rows.astype(np.int64), cols.astype(np.int64), existing_keys, n_cols)
                rows = rows[keep]
                cols = cols[keep]
                source = source[keep]
                target = target[keep]
                delay = delay[keep]
                receptor = receptor[keep]
                dist_out = dist_out[keep]
                target_pos = target_pos[keep]
            candidate_count_after_existing += int(rows.size)
            if not rows.size:
                continue
            keys = _packed_edge_keys(rows, cols, n_cols)
            _, unique_pos = np.unique(keys, return_index=True)
            unique_pos = np.sort(unique_pos.astype(np.int64, copy=False))
            rows = rows[unique_pos]
            cols = cols[unique_pos]
            source = source[unique_pos]
            target = target[unique_pos]
            delay = delay[unique_pos]
            receptor = receptor[unique_pos]
            dist_out = dist_out[unique_pos]
            target_pos = target_pos[unique_pos]
            mexican_weight = np.exp(-np.square(dist_out.astype(np.float64)) / (2.0 * sigma * sigma))
            if str(args.candidate_recurrent_prior_mode) == "none":
                prior_weight = np.ones_like(mexican_weight, dtype=np.float64)
            else:
                prior_weight = recurrent_candidate_prior_values(
                    prior,
                    mode=str(args.candidate_recurrent_prior_mode),
                    receptor=receptor,
                    source=source,
                    target=target,
                    distance_um=dist_out,
                    min_samples=int(args.candidate_recurrent_prior_min_samples),
                    power=float(args.candidate_recurrent_prior_power),
                )
                prior_weight = prior_weight / max(float(np.mean(prior_weight)), 1.0e-12)
            candidate_weight = mexican_weight * prior_weight
            distance_power = float(args.candidate_recurrent_distance_power_e if bool(source_is_exc) else args.candidate_recurrent_distance_power_i)
            if distance_power > 0.0:
                distance_weight = np.power(np.maximum(dist_out.astype(np.float64), 1.0) / sigma, distance_power)
                distance_weight = distance_weight / max(float(np.mean(distance_weight)), 1.0e-12)
                candidate_weight = candidate_weight * distance_weight
            annulus_mask = np.zeros(dist_out.shape, dtype=bool)
            annulus_fraction = float(args.candidate_inh_annulus_fraction) if not bool(source_is_exc) else 0.0
            annulus_k = 0
            if annulus_fraction > 0.0 and int(fan_in) > 0:
                annulus_inner = max(float(args.candidate_inh_annulus_inner_um), 0.0)
                annulus_outer = float(args.candidate_inh_annulus_outer_um)
                if annulus_outer <= 0.0:
                    annulus_outer = float(radius_um)
                annulus_outer = min(max(float(annulus_outer), annulus_inner), float(radius_um))
                if annulus_outer > annulus_inner:
                    annulus_mask = (dist_out >= np.float32(annulus_inner)) & (dist_out <= np.float32(annulus_outer))
                    annulus_k = max(1, min(int(fan_in), int(round(float(fan_in) * min(max(annulus_fraction, 0.0), 1.0)))))
            angular_sectors = max(0, int(args.candidate_recurrent_angular_sectors))
            radial_bins = max(
                0,
                int(args.candidate_recurrent_radial_bins_e if bool(source_is_exc) else args.candidate_recurrent_radial_bins_i),
            )
            spatial_mode = str(args.candidate_recurrent_spatial_quota_mode)
            spatial_quota = spatial_mode != "off" and (angular_sectors > 1 or radial_bins > 1)
            if spatial_quota:
                sector_count = max(1, angular_sectors)
                radial_count = max(1, radial_bins)
                vec = coords[source.astype(np.int64)] - coords[target.astype(np.int64)]
                angle = (np.arctan2(vec[:, 1].astype(np.float64), vec[:, 0].astype(np.float64)) + 2.0 * math.pi) % (2.0 * math.pi)
                sector = np.floor(angle / (2.0 * math.pi) * float(sector_count)).astype(np.int64)
                sector = np.clip(sector, 0, sector_count - 1)
                radial = np.floor(np.maximum(dist_out.astype(np.float64), 0.0) / max(float(radius_um), 1.0) * float(radial_count)).astype(np.int64)
                radial = np.clip(radial, 0, radial_count - 1)
                spatial_bin = (radial * int(sector_count) + sector).astype(np.int64, copy=False)
                if spatial_mode == "balance":
                    spatial_bin_count = int(sector_count) * int(radial_count)
                    target_bin_key = target_pos.astype(np.int64) * np.int64(spatial_bin_count) + spatial_bin
                    bin_counts = np.bincount(target_bin_key)
                    candidate_weight = candidate_weight / np.sqrt(np.maximum(bin_counts[target_bin_key].astype(np.float64), 1.0))
            else:
                spatial_bin = np.zeros(dist_out.shape, dtype=np.int64)
            if annulus_k > 0 and np.any(annulus_mask) and spatial_quota and spatial_mode == "hard":
                keep_pos = _weighted_annulus_spatial_quota_positions_by_group(
                    target_pos,
                    candidate_weight,
                    annulus_mask,
                    spatial_bin,
                    annulus_k,
                    int(fan_in),
                    rng,
                )
            elif annulus_k > 0 and np.any(annulus_mask):
                keep_pos = _weighted_annulus_quota_positions_by_group(
                    target_pos,
                    candidate_weight,
                    annulus_mask,
                    annulus_k,
                    int(fan_in),
                    rng,
                )
            elif spatial_quota and spatial_mode == "hard":
                keep_pos = _weighted_spatial_quota_positions_by_group(target_pos, candidate_weight, spatial_bin, int(fan_in), rng)
            else:
                keep_pos = _weighted_k_positions_by_group(target_pos, candidate_weight, int(fan_in), rng)
            if keep_pos.size:
                selected_annulus_edges += int(np.count_nonzero(annulus_mask[keep_pos]))
                selected_row_parts.append(rows[keep_pos].astype(np.int32, copy=False))
                selected_col_parts.append(cols[keep_pos].astype(np.int32, copy=False))
                selected_source_parts.append(source[keep_pos].astype(np.int32, copy=False))
                selected_target_parts.append(target[keep_pos].astype(np.int32, copy=False))
                selected_delay_parts.append(delay[keep_pos].astype(np.int32, copy=False))
                selected_receptor_parts.append(receptor[keep_pos].astype(np.int32, copy=False))
                selected_dist_parts.append(dist_out[keep_pos].astype(np.float32, copy=False))
        if selected_row_parts:
            rows = np.concatenate(selected_row_parts).astype(np.int32, copy=False)
            cols = np.concatenate(selected_col_parts).astype(np.int32, copy=False)
            source = np.concatenate(selected_source_parts).astype(np.int32, copy=False)
            target = np.concatenate(selected_target_parts).astype(np.int32, copy=False)
            delay = np.concatenate(selected_delay_parts).astype(np.int32, copy=False)
            receptor = np.concatenate(selected_receptor_parts).astype(np.int32, copy=False)
            dist_out = np.concatenate(selected_dist_parts).astype(np.float32, copy=False)
        else:
            rows = np.zeros((0,), dtype=np.int32)
            cols = np.zeros((0,), dtype=np.int32)
            source = np.zeros((0,), dtype=np.int32)
            target = np.zeros((0,), dtype=np.int32)
            delay = np.zeros((0,), dtype=np.int32)
            receptor = np.zeros((0,), dtype=np.int32)
            dist_out = np.zeros((0,), dtype=np.float32)
        data = (
            float(sign)
            * float(args.candidate_recurrent_init_scale)
            * np.exp(-np.square(dist_out.astype(np.float64)) / (2.0 * sigma * sigma))
            * rng.uniform(0.8, 1.2, size=dist_out.shape[0])
        ).astype(np.float32, copy=False)
        rows_all.append(rows.astype(np.int32, copy=False))
        cols_all.append(cols.astype(np.int32, copy=False))
        data_all.append(data)
        source_all.append(source.astype(np.int32, copy=False))
        target_all.append(target.astype(np.int32, copy=False))
        delay_all.append(delay.astype(np.int32, copy=False))
        receptor_all.append(receptor.astype(np.int32, copy=False))
        dist_all.append(dist_out.astype(np.float32, copy=False))
        meta.update(
            {
                "query_k": int(query_k),
                "target_chunk_size": int(target_chunk_size),
                "candidates_before_existing_filter": candidate_count_before_existing,
                "candidates_after_pair_filter": candidate_count_after_pair_filter,
                "candidates_after_existing_filter": candidate_count_after_existing,
                "added_edges": int(data.size),
                "selected_annulus_edges": int(selected_annulus_edges),
                "selected_annulus_fraction": float(selected_annulus_edges / max(int(data.size), 1)),
                "unique_sources": int(np.unique(source).size) if source.size else 0,
                "unique_targets": int(np.unique(target).size) if target.size else 0,
                "delay_counts": {str(int(d)): int(np.count_nonzero(delay == int(d))) for d in np.unique(delay).tolist()} if delay.size else {},
                "mean_distance_um": float(np.mean(dist_out)) if dist_out.size else float("nan"),
                "weighted_mean_distance_um": float(
                    np.sum(np.abs(data.astype(np.float64)) * dist_out.astype(np.float64))
                    / max(np.sum(np.abs(data.astype(np.float64))), 1.0e-12)
                )
                if data.size
                else float("nan"),
            }
        )
        group_meta[group_name] = meta

    add_source_group(
        group_name="excitatory",
        source_mask=is_exc,
        source_is_exc=True,
        fan_in=fan_in_e,
        radius_um=float(args.local_exc_radius_um),
        sigma_um=float(args.local_exc_sigma_um),
        sign=1.0,
    )
    add_source_group(
        group_name="inhibitory",
        source_mask=~is_exc,
        source_is_exc=False,
        fan_in=fan_in_i,
        radius_um=float(args.local_inh_radius_um),
        sigma_um=float(args.local_inh_sigma_um),
        sign=-1.0,
    )

    if not data_all:
        return empty_result("all recurrent candidate groups empty", group_meta)

    rows = np.concatenate(rows_all).astype(np.int32, copy=False)
    cols = np.concatenate(cols_all).astype(np.int32, copy=False)
    data = np.concatenate(data_all).astype(np.float32, copy=False)
    source = np.concatenate(source_all).astype(np.int32, copy=False)
    target = np.concatenate(target_all).astype(np.int32, copy=False)
    delay = np.concatenate(delay_all).astype(np.int32, copy=False)
    receptor = np.concatenate(receptor_all).astype(np.int32, copy=False)
    dist_out = np.concatenate(dist_all).astype(np.float32, copy=False)
    if float(args.candidate_recurrent_input_budget_fraction) >= 0.0 and data.size:
        data = scale_added_edges_to_input_budget(
            data,
            source,
            target,
            base=base,
            is_excitatory=is_exc,
            fraction=float(args.candidate_recurrent_input_budget_fraction),
        )
    added = CsrEdgeTable(
        rows=np.asarray(rows, dtype=np.int32),
        cols=np.asarray(cols, dtype=np.int32),
        data=np.asarray(data, dtype=np.float32),
        source=np.asarray(source, dtype=np.int32),
        target=np.asarray(target, dtype=np.int32),
        delay=np.asarray(delay, dtype=np.int32),
        receptor=np.asarray(receptor, dtype=np.int32),
        distance_um=np.asarray(dist_out, dtype=np.float32),
        is_added=np.ones((len(rows),), dtype=bool),
        shape=tuple(int(v) for v in base.shape),
    )
    meta = {
        "added_edges": int(added.data.size),
        "fan_in_e": fan_in_e,
        "fan_in_i": fan_in_i,
        "local_exc_radius_um": float(args.local_exc_radius_um),
        "local_inh_radius_um": float(args.local_inh_radius_um),
        "local_exc_sigma_um": float(args.local_exc_sigma_um),
        "local_inh_sigma_um": float(args.local_inh_sigma_um),
        "inh_annulus_inner_um": float(args.candidate_inh_annulus_inner_um),
        "inh_annulus_outer_um": float(args.candidate_inh_annulus_outer_um),
        "inh_annulus_fraction": float(args.candidate_inh_annulus_fraction),
        "inh_annulus_query_k": int(args.candidate_inh_annulus_query_k),
        "angular_sectors": int(args.candidate_recurrent_angular_sectors),
        "radial_bins_e": int(args.candidate_recurrent_radial_bins_e),
        "radial_bins_i": int(args.candidate_recurrent_radial_bins_i),
        "spatial_quota_mode": str(args.candidate_recurrent_spatial_quota_mode),
        "init_scale": float(args.candidate_recurrent_init_scale),
        "weight_init_mode": "signed_mexican_hat_wiring",
        "input_budget_fraction": float(args.candidate_recurrent_input_budget_fraction),
        "delay_mode": str(args.candidate_delay_mode),
        "use_existing_delays": bool(args.candidate_use_existing_delays),
        "allen_prior": {
            "mode": str(args.candidate_recurrent_prior_mode),
            "power": float(args.candidate_recurrent_prior_power),
            "distance_power_e": float(args.candidate_recurrent_distance_power_e),
            "distance_power_i": float(args.candidate_recurrent_distance_power_i),
            "distance_bin_um": float(prior.distance_bin_um),
            "num_distance_bins": int(prior.num_distance_bins),
            "min_samples": int(args.candidate_recurrent_prior_min_samples),
            "pseudocount": float(args.candidate_recurrent_prior_pseudocount),
            "layer_names": list(prior.layer_names),
        },
        "duplicate_policy": str(args.candidate_recurrent_duplicate_policy),
        "groups": group_meta,
        "unique_sources": int(np.unique(added.source).size) if added.data.size else 0,
        "unique_targets": int(np.unique(added.target).size) if added.data.size else 0,
        "mean_distance_um": float(np.mean(added.distance_um)) if added.data.size else float("nan"),
        "weighted_mean_distance_um": float(np.sum(np.abs(added.data.astype(np.float64)) * added.distance_um.astype(np.float64)) / max(np.sum(np.abs(added.data.astype(np.float64))), 1.0e-12)) if added.data.size else float("nan"),
        "added_e_source_edges": int(np.count_nonzero(is_exc[added.source])) if added.data.size else 0,
        "added_i_source_edges": int(np.count_nonzero(~is_exc[added.source])) if added.data.size else 0,
        "added_receptor_counts": {
            str(int(r)): int(np.count_nonzero(added.receptor == int(r))) for r in np.unique(added.receptor).tolist()
        }
        if added.data.size
        else {},
        "added_delay_counts": {
            str(int(d)): int(np.count_nonzero(added.delay == int(d))) for d in np.unique(added.delay).tolist()
        }
        if added.data.size
        else {},
    }
    return added, meta


def build_lissom_virtual_candidate_edges(
    base: VirtualEdgeTable,
    bundle: Any,
    coords_xz: np.ndarray,
    args: argparse.Namespace,
    lgn_rf: LgnRfCoords,
) -> Tuple[VirtualEdgeTable, np.ndarray, Dict[str, Any]]:
    fan_in = int(args.candidate_virtual_fan_in)
    radius = float(args.candidate_virtual_retinotopic_radius_px)
    if radius <= 0.0:
        radius = float(args.retinotopic_radius_px)
    if fan_in <= 0 or radius <= 0.0:
        empty = VirtualEdgeTable(
            rows=np.zeros((0,), dtype=np.int32),
            cols=np.zeros((0,), dtype=np.int32),
            data=np.zeros((0,), dtype=np.float32),
            source=np.zeros((0,), dtype=np.int32),
            target=np.zeros((0,), dtype=np.int32),
            delay=np.zeros((0,), dtype=np.int32),
            receptor=np.zeros((0,), dtype=np.int32),
            virtual_id=np.zeros((0,), dtype=np.int64),
            is_added=np.zeros((0,), dtype=bool),
            shape=tuple(int(v) for v in base.shape),
        )
        return empty, np.zeros((0,), dtype=np.float32), {"added_edges": 0, "reason": "candidate virtual disabled"}

    target_scope = str(args.plastic_scope) if str(args.candidate_virtual_target_scope) == "plastic" else str(args.candidate_virtual_target_scope)
    allowed_target = layer_scope_mask(bundle, target_scope)
    targets = np.flatnonzero(allowed_target).astype(np.int32)
    if targets.size == 0:
        raise ValueError("Cannot build virtual LISSOM candidates without allowed targets")
    virtual_ids = np.asarray(bundle.processed_data.connectivity.virtual_id_list, dtype=np.int64)
    lgn_internal_ids = np.asarray(bundle.sparse_virtual_ids, dtype=np.int64)
    source_cols = np.flatnonzero(np.isin(virtual_ids, lgn_internal_ids)).astype(np.int32, copy=False)
    lgn_node_ids = (-virtual_ids[source_cols].astype(np.int64) - 1).astype(np.int64, copy=False)
    valid = (lgn_node_ids >= 0) & (lgn_node_ids < lgn_rf.valid_by_node_id.shape[0])
    if np.any(valid):
        valid_pos = np.flatnonzero(valid)
        valid[valid_pos] = lgn_rf.valid_by_node_id[lgn_node_ids[valid_pos]]
    source_cols = source_cols[valid]
    lgn_node_ids = lgn_node_ids[valid]
    if source_cols.size == 0:
        raise ValueError("No LGN virtual sources with valid RF coordinates found")
    lgn_coords = np.stack([lgn_rf.x_by_node_id[lgn_node_ids], lgn_rf.y_by_node_id[lgn_node_ids]], axis=1).astype(np.float32)
    tree = cKDTree(lgn_coords)
    visual_coords = v1_patch_visual_coords(coords_xz, width=float(args.width), height=float(args.height))
    n_cols = int(base.shape[1])
    existing_keys = np.sort(_packed_edge_keys(base.rows, base.cols, n_cols))
    rng = np.random.default_rng(int(args.plastic_seed) + 211)
    sigma_arg = float(args.candidate_virtual_retinotopic_sigma_px)
    sigma = max(sigma_arg if sigma_arg > 0.0 else float(args.retinotopic_sigma_px), 1.0)
    is_exc = np.asarray(bundle.is_excitatory, dtype=bool)
    query_k = _candidate_query_k(int(source_cols.size), fan_in, args)
    dist, pos = tree.query(visual_coords[targets], k=query_k, distance_upper_bound=radius)
    dist = np.asarray(dist, dtype=np.float32)
    pos = np.asarray(pos, dtype=np.int64)
    if dist.ndim == 1:
        dist = dist[:, None]
        pos = pos[:, None]
    target_pos_mat = np.broadcast_to(np.arange(targets.size, dtype=np.int32)[:, None], pos.shape)
    valid = np.isfinite(dist) & (pos >= 0) & (pos < int(source_cols.size))
    src_mat = np.full(pos.shape, -1, dtype=np.int32)
    src_mat[valid] = source_cols[pos[valid]]
    tgt_mat = np.broadcast_to(targets[:, None], pos.shape).astype(np.int32, copy=False)
    receptor_by_target = np.where(is_exc[targets], 0, 2).astype(np.int32, copy=False)
    rec_mat = np.broadcast_to(receptor_by_target[:, None], pos.shape).astype(np.int32, copy=False)

    rows = src_mat[valid].astype(np.int32, copy=False)
    target = tgt_mat[valid].astype(np.int32, copy=False)
    receptor = rec_mat[valid].astype(np.int32, copy=False)
    dist_arr = dist[valid].astype(np.float32, copy=False)
    target_pos = target_pos_mat[valid].astype(np.int64, copy=False)
    cols = (receptor.astype(np.int64) * int(is_exc.size) + target.astype(np.int64)).astype(np.int32, copy=False)
    candidate_count_before_existing = int(rows.size)
    if rows.size:
        keep = ~_existing_edge_mask(rows.astype(np.int64), cols.astype(np.int64), existing_keys, n_cols)
        rows = rows[keep]
        target = target[keep]
        receptor = receptor[keep]
        dist_arr = dist_arr[keep]
        target_pos = target_pos[keep]
        cols = cols[keep]
    candidate_count_after_existing = int(rows.size)
    if rows.size:
        keys = _packed_edge_keys(rows, cols, n_cols)
        _, unique_pos = np.unique(keys, return_index=True)
        unique_pos = np.sort(unique_pos.astype(np.int64, copy=False))
        rows = rows[unique_pos]
        target = target[unique_pos]
        receptor = receptor[unique_pos]
        dist_arr = dist_arr[unique_pos]
        target_pos = target_pos[unique_pos]
        cols = cols[unique_pos]
        candidate_weight = np.exp(-np.square(dist_arr.astype(np.float64)) / (2.0 * sigma * sigma))
        keep_pos = _weighted_k_positions_by_group(target_pos, candidate_weight, fan_in, rng)
        rows = rows[keep_pos]
        target = target[keep_pos]
        receptor = receptor[keep_pos]
        dist_arr = dist_arr[keep_pos]
        cols = cols[keep_pos]
    data = (
        float(args.candidate_virtual_init_scale)
        * np.exp(-np.square(dist_arr.astype(np.float64)) / (2.0 * sigma * sigma))
        * rng.uniform(0.8, 1.2, size=dist_arr.shape[0])
    ).astype(np.float32, copy=False)
    added = VirtualEdgeTable(
        rows=np.asarray(rows, dtype=np.int32),
        cols=np.asarray(cols, dtype=np.int32),
        data=np.asarray(data, dtype=np.float32),
        source=np.asarray(rows, dtype=np.int32),
        target=np.asarray(target, dtype=np.int32),
        delay=np.ones((len(rows),), dtype=np.int32),
        receptor=np.asarray(receptor, dtype=np.int32),
        virtual_id=virtual_ids[np.asarray(rows, dtype=np.int64)].astype(np.int64, copy=False),
        is_added=np.ones((len(rows),), dtype=bool),
        shape=tuple(int(v) for v in base.shape),
    )
    meta = {
        "added_edges": int(added.data.size),
        "fan_in": fan_in,
        "query_k": int(query_k),
        "candidates_before_existing_filter": candidate_count_before_existing,
        "candidates_after_existing_filter": candidate_count_after_existing,
        "radius_px": radius,
        "sigma_px": sigma,
        "target_scope": target_scope,
        "init_scale": float(args.candidate_virtual_init_scale),
        "unique_sources": int(np.unique(added.source).size) if added.data.size else 0,
        "unique_targets": int(np.unique(added.target).size) if added.data.size else 0,
        "mean_distance_px": float(np.mean(dist_arr)) if dist_arr.size else float("nan"),
        "weighted_mean_distance_px": float(np.sum(np.abs(added.data.astype(np.float64)) * dist_arr.astype(np.float64)) / max(np.sum(np.abs(added.data.astype(np.float64))), 1.0e-12)) if dist_arr.size else float("nan"),
    }
    return added, dist_arr, meta


def select_plastic_recurrent_edges(
    table: CsrEdgeTable,
    bundle: Any,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    allowed = layer_scope_mask(bundle, str(args.plastic_scope))
    is_exc = np.asarray(bundle.is_excitatory, dtype=bool)
    mask = allowed[table.source] & allowed[table.target] & np.isfinite(table.distance_um)
    classes = str(args.plastic_recurrent_classes)
    if classes == "exc_only":
        mask &= is_exc[table.source]
    elif classes == "inh_only":
        mask &= ~is_exc[table.source]
    elif classes == "ee_ei_ie":
        mask &= (table.receptor == 0) | (table.receptor == 1) | (table.receptor == 2)
    if bool(args.plastic_added_only):
        mask &= np.asarray(table.is_added, dtype=bool)

    source_exc = is_exc[table.source]
    mode = str(args.recurrent_selection_mode)
    if mode == "local_lissom":
        exc_radius = float(args.local_exc_radius_um)
        inh_radius = float(args.local_inh_radius_um)
        local = np.zeros(mask.shape, dtype=bool)
        if exc_radius > 0.0:
            local |= source_exc & (table.distance_um <= exc_radius)
        if inh_radius > 0.0:
            local |= (~source_exc) & (table.distance_um <= inh_radius)
        mask &= local
    elif float(args.plastic_max_distance_um) > 0.0:
        mask &= table.distance_um <= float(args.plastic_max_distance_um)

    idx = np.flatnonzero(mask).astype(np.int64)
    total = int(idx.size)
    cap_mode = "none"
    cap_input_edges = int(idx.size)
    cap_input_e_edges = int(np.count_nonzero(is_exc[table.source[idx]])) if idx.size else 0
    cap_input_i_edges = int(idx.size - cap_input_e_edges)
    if idx.size:
        if mode == "local_lissom":
            sigma = np.where(
                source_exc[idx],
                max(float(args.local_exc_sigma_um), 1.0),
                max(float(args.local_inh_sigma_um), 1.0),
            )
        else:
            sigma = np.full((idx.size,), max(float(args.plastic_max_distance_um), 1.0), dtype=np.float64)
        score = np.exp(-table.distance_um[idx].astype(np.float64) / sigma) * np.maximum(np.abs(table.data[idx].astype(np.float64)), 1.0e-12)
        if int(args.recurrent_target_topk) > 0:
            keep_pos = _topk_positions_by_group(table.target[idx], score, int(args.recurrent_target_topk))
            idx = idx[keep_pos]
            score = score[keep_pos]
        cap_input_edges = int(idx.size)
        cap_input_e_edges = int(np.count_nonzero(is_exc[table.source[idx]])) if idx.size else 0
        cap_input_i_edges = int(idx.size - cap_input_e_edges)
        if int(args.max_plastic_recurrent_edges) > 0 and idx.size > int(args.max_plastic_recurrent_edges):
            if bool(args.recurrent_cap_preserve_source_class_ratio):
                cap_mode = "source_class_ratio_target_balanced"
                keep_pos = _cap_positions_preserve_class_ratio_by_group(
                    table.target[idx],
                    is_exc[table.source[idx]].astype(np.int64),
                    score,
                    int(args.max_plastic_recurrent_edges),
                    seed=int(args.plastic_seed),
                )
            else:
                cap_mode = "target_balanced"
                keep_pos = _cap_positions_balanced_by_group(
                    table.target[idx],
                    score,
                    int(args.max_plastic_recurrent_edges),
                    seed=int(args.plastic_seed),
                )
            idx = idx[keep_pos]
    meta = {
        "eligible_edges": int(total),
        "selected_edges": int(idx.size),
        "scope": str(args.plastic_scope),
        "classes": classes,
        "selection_mode": mode,
        "max_distance_um": float(args.plastic_max_distance_um),
        "local_exc_radius_um": float(args.local_exc_radius_um),
        "local_inh_radius_um": float(args.local_inh_radius_um),
        "plastic_added_only": bool(args.plastic_added_only),
        "recurrent_target_topk": int(args.recurrent_target_topk),
        "recurrent_cap_mode": cap_mode,
        "cap_input_edges": int(cap_input_edges),
        "cap_input_e_source_edges": int(cap_input_e_edges),
        "cap_input_i_source_edges": int(cap_input_i_edges),
        "mean_distance_um": float(np.mean(table.distance_um[idx])) if idx.size else float("nan"),
        "weighted_mean_distance_um": float(np.sum(np.abs(table.data[idx]) * table.distance_um[idx]) / max(np.sum(np.abs(table.data[idx])), 1.0e-12)) if idx.size else float("nan"),
        "e_source_edges": int(np.count_nonzero(is_exc[table.source[idx]])) if idx.size else 0,
        "i_source_edges": int(np.count_nonzero(~is_exc[table.source[idx]])) if idx.size else 0,
        "unique_sources": int(np.unique(table.source[idx]).size) if idx.size else 0,
        "unique_targets": int(np.unique(table.target[idx]).size) if idx.size else 0,
    }
    return idx.astype(np.int32), meta


def select_plastic_virtual_edges(
    table: VirtualEdgeTable,
    bundle: Any,
    args: argparse.Namespace,
    coords_xz: np.ndarray,
    lgn_rf: Optional[LgnRfCoords],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if str(args.virtual_plastic_population) == "none" or int(args.max_plastic_virtual_edges) == 0:
        return np.zeros((0,), dtype=np.int32), {"selected_edges": 0, "reason": "disabled"}
    allowed_target = layer_scope_mask(bundle, str(args.plastic_scope))
    mask = allowed_target[table.target]
    if str(args.virtual_plastic_population) == "lgn":
        lgn_ids = set(int(v) for v in bundle.sparse_virtual_ids)
        mask &= np.asarray([int(v) in lgn_ids for v in table.virtual_id], dtype=bool)
    if bool(args.plastic_added_only):
        mask &= np.asarray(table.is_added, dtype=bool)
    idx = np.flatnonzero(mask).astype(np.int64)
    total = int(idx.size)
    rf_distance = None
    retino_valid = 0
    retino_within_radius = 0
    if str(args.virtual_selection_mode) == "retinotopic":
        if lgn_rf is None:
            raise ValueError("retinotopic virtual selection requires LGN RF coordinates")
        rf_distance = virtual_lgn_rf_distances_px(table, idx, coords_xz, args, lgn_rf)
        valid_lgn = np.isfinite(rf_distance)
        retino_valid = int(np.count_nonzero(valid_lgn))
        keep = rf_distance <= float(args.retinotopic_radius_px)
        retino_within_radius = int(np.count_nonzero(keep))
        idx = idx[keep]
        rf_distance = rf_distance[keep]
    if idx.size:
        if rf_distance is not None:
            sigma_px = max(float(args.retinotopic_sigma_px), 1.0)
            score = np.exp(-np.square(rf_distance.astype(np.float64)) / (2.0 * sigma_px * sigma_px))
        else:
            score = np.ones((idx.size,), dtype=np.float64)
        score = score * np.maximum(np.abs(table.data[idx].astype(np.float64)), 1.0e-12)
        if int(args.retinotopic_target_topk) > 0:
            keep_pos = _topk_positions_by_group(table.target[idx], score, int(args.retinotopic_target_topk))
            idx = idx[keep_pos]
            score = score[keep_pos]
            if rf_distance is not None:
                rf_distance = rf_distance[keep_pos]
        if int(args.max_plastic_virtual_edges) > 0 and idx.size > int(args.max_plastic_virtual_edges):
            keep_pos = _cap_positions_balanced_by_group(
                table.target[idx],
                score,
                int(args.max_plastic_virtual_edges),
                seed=int(args.plastic_seed) + 17,
            )
            idx = idx[keep_pos]
            if rf_distance is not None:
                rf_distance = rf_distance[keep_pos]
    meta = {
        "eligible_edges": int(total),
        "selected_edges": int(idx.size),
        "population": str(args.virtual_plastic_population),
        "target_scope": str(args.plastic_scope),
        "selection_mode": str(args.virtual_selection_mode),
        "plastic_added_only": bool(args.plastic_added_only),
        "retinotopic_radius_px": float(args.retinotopic_radius_px),
        "retinotopic_sigma_px": float(args.retinotopic_sigma_px),
        "retinotopic_target_topk": int(args.retinotopic_target_topk),
        "retinotopic_valid_edges_before_radius": int(retino_valid),
        "retinotopic_edges_within_radius": int(retino_within_radius),
        "retinotopic_mean_distance_px": float(np.mean(rf_distance)) if rf_distance is not None and rf_distance.size else float("nan"),
        "retinotopic_p95_distance_px": float(np.percentile(rf_distance, 95.0)) if rf_distance is not None and rf_distance.size else float("nan"),
        "lgn_rf_path": str(lgn_rf.path) if lgn_rf is not None else "",
        "unique_sources": int(np.unique(table.source[idx]).size) if idx.size else 0,
        "unique_targets": int(np.unique(table.target[idx]).size) if idx.size else 0,
    }
    return idx.astype(np.int32), meta


def _group_segments(keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keys = np.asarray(keys, dtype=np.int64)
    if keys.size == 0:
        empty_i32 = np.zeros((0,), dtype=np.int32)
        return empty_i32, np.zeros((0,), dtype=np.int64), empty_i32, empty_i32
    order = np.argsort(keys, kind="stable").astype(np.int32, copy=False)
    sorted_keys = keys[order]
    group_keys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    return order, group_keys.astype(np.int64, copy=False), starts.astype(np.int32, copy=False), counts.astype(np.int32, copy=False)


def _reduce_group_sum(values: np.ndarray, order: np.ndarray, starts: np.ndarray) -> np.ndarray:
    if starts.size == 0:
        return np.zeros((0,), dtype=np.float64)
    sorted_values = np.asarray(values, dtype=np.float64)[np.asarray(order, dtype=np.int64)]
    return np.add.reduceat(sorted_values, np.asarray(starts, dtype=np.int64)).astype(np.float64, copy=False)


def added_inh_annulus_projection_mask(rec_table: CsrEdgeTable, rec_idx: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    rec_idx = np.asarray(rec_idx, dtype=np.int64)
    if rec_idx.size == 0 or not bool(args.projection_split_added_inh_annulus):
        return np.zeros((rec_idx.size,), dtype=bool)
    inner = float(args.projection_added_inh_annulus_inner_um)
    if inner < 0.0:
        inner = float(args.candidate_inh_annulus_inner_um)
    outer = float(args.projection_added_inh_annulus_outer_um)
    if outer < 0.0:
        outer = float(args.candidate_inh_annulus_outer_um)
    inner = max(inner, 0.0)
    outer = max(outer, inner)
    dist = np.asarray(rec_table.distance_um[rec_idx], dtype=np.float32)
    return (
        np.asarray(rec_table.is_added[rec_idx], dtype=bool)
        & (np.asarray(rec_table.data[rec_idx], dtype=np.float32) < np.float32(0.0))
        & (dist >= np.float32(inner))
        & (dist <= np.float32(outer))
    )


def build_projection_budgets(
    rec_weights: np.ndarray,
    rec_table: CsrEdgeTable,
    rec_idx: np.ndarray,
    virt_weights: np.ndarray,
    virt_table: VirtualEdgeTable,
    virt_idx: np.ndarray,
    args: argparse.Namespace,
    virt_wire_values: Optional[np.ndarray] = None,
) -> ProjectionBudgets:
    rec_idx = np.asarray(rec_idx, dtype=np.int64)
    virt_idx = np.asarray(virt_idx, dtype=np.int64)
    if virt_wire_values is not None:
        virt_wire_values = np.asarray(virt_wire_values, dtype=np.float32)
        if virt_wire_values.shape[0] != virt_idx.shape[0]:
            raise ValueError("virt_wire_values must be aligned with virt_idx")
    rec_keys = (rec_table.target[rec_idx].astype(np.int64) * 4 + rec_table.receptor[rec_idx].astype(np.int64)).astype(np.int64)
    protected_added_inh = added_inh_annulus_projection_mask(rec_table, rec_idx, args)
    if bool(args.projection_split_added_inh_annulus):
        rec_keys = (rec_keys * 2 + protected_added_inh.astype(np.int64)).astype(np.int64, copy=False)
    rec_order, rec_group_keys, rec_group_starts, rec_group_counts = _group_segments(rec_keys)
    rec_mag = np.abs(rec_weights[rec_idx].astype(np.float64))
    rec_weight_budget_values = _reduce_group_sum(rec_mag, rec_order, rec_group_starts) * float(args.weight_budget_factor)
    rec_wire_terms = rec_mag * rec_table.distance_um[rec_idx].astype(np.float64)
    rec_wire_budget_values = _reduce_group_sum(rec_wire_terms, rec_order, rec_group_starts) * float(args.wire_budget_factor)
    if bool(args.projection_split_added_inh_annulus) and rec_group_keys.size:
        protected_groups = (rec_group_keys.astype(np.int64) % 2) == 1
        if np.any(protected_groups):
            rec_weight_budget_values[protected_groups] *= max(float(args.projection_added_inh_annulus_weight_budget_factor), 0.0)
            rec_wire_budget_values[protected_groups] *= max(float(args.projection_added_inh_annulus_wire_budget_factor), 0.0)
    rec_weight_budget = {int(key): float(value) for key, value in zip(rec_group_keys.tolist(), rec_weight_budget_values.tolist())}
    rec_wire_budget = {int(key): float(value) for key, value in zip(rec_group_keys.tolist(), rec_wire_budget_values.tolist())}

    virt_keys = virt_table.target[virt_idx].astype(np.int64)
    virt_order, virt_group_keys, virt_group_starts, virt_group_counts = _group_segments(virt_keys)
    virt_mag = np.abs(virt_weights[virt_idx].astype(np.float64))
    virt_weight_budget_values = _reduce_group_sum(virt_mag, virt_order, virt_group_starts) * float(args.virtual_weight_budget_factor)
    virt_wire_budget_values = None
    virt_wire_budget: Dict[int, float] = {}
    if virt_wire_values is not None:
        dist = np.asarray(virt_wire_values, dtype=np.float64)
        virt_wire_terms = virt_mag * np.where(np.isfinite(dist), dist, 0.0)
        virt_wire_budget_values = _reduce_group_sum(virt_wire_terms, virt_order, virt_group_starts) * float(args.virtual_wire_budget_factor)
        virt_wire_budget = {int(key): float(value) for key, value in zip(virt_group_keys.tolist(), virt_wire_budget_values.tolist())}
    virt_weight_budget = {int(key): float(value) for key, value in zip(virt_group_keys.tolist(), virt_weight_budget_values.tolist())}
    return ProjectionBudgets(
        rec_keys=rec_keys.astype(np.int64, copy=False),
        rec_order=rec_order.astype(np.int32, copy=False),
        rec_group_keys=rec_group_keys.astype(np.int64, copy=False),
        rec_group_starts=rec_group_starts.astype(np.int32, copy=False),
        rec_group_counts=rec_group_counts.astype(np.int32, copy=False),
        rec_weight_budget=rec_weight_budget,
        rec_weight_budget_values=rec_weight_budget_values.astype(np.float64, copy=False),
        rec_wire_budget=rec_wire_budget,
        rec_wire_budget_values=rec_wire_budget_values.astype(np.float64, copy=False),
        virt_keys=virt_keys.astype(np.int64, copy=False),
        virt_order=virt_order.astype(np.int32, copy=False),
        virt_group_keys=virt_group_keys.astype(np.int64, copy=False),
        virt_group_starts=virt_group_starts.astype(np.int32, copy=False),
        virt_group_counts=virt_group_counts.astype(np.int32, copy=False),
        virt_weight_budget=virt_weight_budget,
        virt_weight_budget_values=virt_weight_budget_values.astype(np.float64, copy=False),
        virt_wire_budget=virt_wire_budget,
        virt_wire_budget_values=virt_wire_budget_values.astype(np.float64, copy=False) if virt_wire_budget_values is not None else None,
        virt_wire_values=virt_wire_values.astype(np.float32, copy=False) if virt_wire_values is not None else None,
    )


def _developmental_interp(start: float, final: float, progress: float, mode: str) -> float:
    if str(mode) == "none":
        return 1.0
    p = float(np.clip(float(progress), 0.0, 1.0))
    if str(mode) == "cosine":
        p = 0.5 - 0.5 * math.cos(math.pi * p)
    return float(start) + (float(final) - float(start)) * p


def developmental_control(global_step: int, total_steps: int, args: argparse.Namespace) -> DevelopmentalControl:
    mode = str(args.developmental_schedule)
    if mode == "none":
        return DevelopmentalControl(
            progress=1.0,
            lr_recurrent_scale=1.0,
            lr_virtual_scale=1.0,
            recurrent_weight_budget_scale=1.0,
            recurrent_wire_budget_scale=1.0,
            virtual_weight_budget_scale=1.0,
            virtual_wire_budget_scale=1.0,
        )
    denom = max(int(total_steps) - 1, 1)
    progress = float(np.clip(float(global_step) / float(denom), 0.0, 1.0))
    lr_scale = _developmental_interp(
        float(args.developmental_lr_start_factor),
        float(args.developmental_lr_final_factor),
        progress,
        mode,
    )
    return DevelopmentalControl(
        progress=float(progress),
        lr_recurrent_scale=float(lr_scale),
        lr_virtual_scale=float(lr_scale),
        recurrent_weight_budget_scale=_developmental_interp(
            float(args.developmental_recurrent_weight_budget_start_factor),
            float(args.developmental_recurrent_weight_budget_final_factor),
            progress,
            mode,
        ),
        recurrent_wire_budget_scale=_developmental_interp(
            float(args.developmental_recurrent_wire_budget_start_factor),
            float(args.developmental_recurrent_wire_budget_final_factor),
            progress,
            mode,
        ),
        virtual_weight_budget_scale=_developmental_interp(
            float(args.developmental_virtual_weight_budget_start_factor),
            float(args.developmental_virtual_weight_budget_final_factor),
            progress,
            mode,
        ),
        virtual_wire_budget_scale=_developmental_interp(
            float(args.developmental_virtual_wire_budget_start_factor),
            float(args.developmental_virtual_wire_budget_final_factor),
            progress,
            mode,
        ),
    )


def _scheduled_arg_float(
    args: argparse.Namespace,
    control: Optional[DevelopmentalControl],
    base_name: str,
    start_name: Optional[str] = None,
    final_name: Optional[str] = None,
) -> float:
    base = float(getattr(args, base_name))
    if control is None or str(args.developmental_schedule) == "none":
        return base
    start_value = getattr(args, start_name, None) if start_name is not None else None
    final_value = getattr(args, final_name, None) if final_name is not None else None
    if start_value is None and final_value is None:
        return base
    start = base if start_value is None else float(start_value)
    final = base if final_value is None else float(final_value)
    return _developmental_interp(start, final, float(control.progress), str(args.developmental_schedule))


def _scale_budget_dict(values: Dict[int, float], scale: float) -> Dict[int, float]:
    return {int(key): float(value) * float(scale) for key, value in values.items()}


def scaled_projection_budgets(
    budgets: ProjectionBudgets,
    control: DevelopmentalControl,
) -> ProjectionBudgets:
    rec_weight_scale = max(float(control.recurrent_weight_budget_scale), 0.0)
    rec_wire_scale = max(float(control.recurrent_wire_budget_scale), 0.0)
    virt_weight_scale = max(float(control.virtual_weight_budget_scale), 0.0)
    virt_wire_scale = max(float(control.virtual_wire_budget_scale), 0.0)
    return replace(
        budgets,
        rec_weight_budget=_scale_budget_dict(budgets.rec_weight_budget, rec_weight_scale),
        rec_weight_budget_values=np.asarray(budgets.rec_weight_budget_values, dtype=np.float64) * rec_weight_scale,
        rec_wire_budget=_scale_budget_dict(budgets.rec_wire_budget, rec_wire_scale),
        rec_wire_budget_values=np.asarray(budgets.rec_wire_budget_values, dtype=np.float64) * rec_wire_scale,
        virt_weight_budget=_scale_budget_dict(budgets.virt_weight_budget, virt_weight_scale),
        virt_weight_budget_values=np.asarray(budgets.virt_weight_budget_values, dtype=np.float64) * virt_weight_scale,
        virt_wire_budget=_scale_budget_dict(budgets.virt_wire_budget, virt_wire_scale),
        virt_wire_budget_values=(
            np.asarray(budgets.virt_wire_budget_values, dtype=np.float64) * virt_wire_scale
            if budgets.virt_wire_budget_values is not None
            else None
        ),
    )


def _project_magnitudes_by_segments(
    values: np.ndarray,
    order: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    weight_budget_values: np.ndarray,
    wire_values: Optional[np.ndarray],
    wire_budget_values: Optional[np.ndarray],
    *,
    renormalize_budget: bool,
    max_values: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32).copy()
    values[~np.isfinite(values)] = 0.0
    values = np.maximum(values, 0.0)
    if max_values is not None:
        max_values = np.asarray(max_values, dtype=np.float32)
        values = np.minimum(values, max_values)
    if values.size == 0 or starts.size == 0:
        return values, np.ones((0,), dtype=np.float32)

    order_i = np.asarray(order, dtype=np.int64)
    starts_i = np.asarray(starts, dtype=np.int64)
    counts_i = np.asarray(counts, dtype=np.int64)
    sorted_values = values[order_i].astype(np.float64, copy=False)
    weight_sum = np.add.reduceat(sorted_values, starts_i)
    weight_budget = np.maximum(np.asarray(weight_budget_values, dtype=np.float64), 0.0)
    scales = np.ones(weight_sum.shape, dtype=np.float64)
    if bool(renormalize_budget):
        valid = weight_sum > 0.0
        scales[valid] = weight_budget[valid] / weight_sum[valid]
    else:
        over = weight_sum > weight_budget
        scales[over] = weight_budget[over] / weight_sum[over]

    if wire_values is not None and wire_budget_values is not None:
        sorted_wire = np.asarray(wire_values, dtype=np.float64)[order_i]
        wire_sum = np.add.reduceat(sorted_values * np.where(np.isfinite(sorted_wire), sorted_wire, 0.0), starts_i)
        wire_budget = np.maximum(np.asarray(wire_budget_values, dtype=np.float64), 0.0)
        if bool(renormalize_budget):
            valid = wire_sum > 0.0
            scales[valid] = np.minimum(scales[valid], wire_budget[valid] / wire_sum[valid])
        else:
            over = wire_sum > wire_budget
            scales[over] = np.minimum(scales[over], wire_budget[over] / wire_sum[over])

    scales_to_apply = np.where(np.isfinite(scales) & (scales >= 0.0), scales, 1.0).astype(np.float32, copy=False)
    repeated = np.repeat(scales_to_apply, counts_i)
    values[order_i] = values[order_i] * repeated
    if max_values is not None:
        values = np.minimum(values, max_values)
    return values.astype(np.float32, copy=False), scales_to_apply.astype(np.float32, copy=False)


def project_weights_hard(
    rec_weights: np.ndarray,
    virt_weights: np.ndarray,
    rec_base_abs: np.ndarray,
    virt_base_abs: np.ndarray,
    rec_table: CsrEdgeTable,
    virt_table: VirtualEdgeTable,
    selection: PlasticSelection,
    budgets: ProjectionBudgets,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    rec_out = np.asarray(rec_weights, dtype=np.float32).copy()
    virt_out = np.asarray(virt_weights, dtype=np.float32).copy()
    rec_idx = np.asarray(selection.recurrent_idx, dtype=np.int64)
    virt_idx = np.asarray(selection.virtual_idx, dtype=np.int64)
    rec_scales: List[float] = []
    virt_scales: List[float] = []
    if rec_idx.size:
        rec_mag = np.abs(rec_out[rec_idx].astype(np.float32))
        low = float(args.min_weight_scale) * rec_base_abs
        high = float(args.max_weight_scale) * np.maximum(rec_base_abs, 1.0e-12)
        rec_mag = np.clip(rec_mag, low, high).astype(np.float32, copy=False)
        if int(args.projection_topk_per_target_class) > 0:
            order = np.asarray(budgets.rec_order, dtype=np.int64)
            starts = np.asarray(budgets.rec_group_starts, dtype=np.int64)
            counts = np.asarray(budgets.rec_group_counts, dtype=np.int64)
            for start_g, count_g in zip(starts.tolist(), counts.tolist()):
                pos = order[int(start_g) : int(start_g) + int(count_g)]
                if pos.size > int(args.projection_topk_per_target_class):
                    local_idx = rec_idx[pos]
                    score = rec_mag[pos].astype(np.float64) / (1.0 + rec_table.distance_um[local_idx].astype(np.float64))
                    kill = pos[np.argsort(score, kind="stable")[: pos.size - int(args.projection_topk_per_target_class)]]
                    rec_mag[kill] = 0.0
        rec_distance = rec_table.distance_um[rec_idx].astype(np.float32, copy=False)
        rec_mag, rec_scale_arr = _project_magnitudes_by_segments(
            rec_mag,
            budgets.rec_order,
            budgets.rec_group_starts,
            budgets.rec_group_counts,
            budgets.rec_weight_budget_values,
            rec_distance,
            budgets.rec_wire_budget_values,
            renormalize_budget=bool(args.projection_renormalize_budget),
            max_values=high,
        )
        rec_scales.extend(rec_scale_arr.tolist())
        sign = np.sign(rec_out[rec_idx]).astype(np.float32)
        sign = np.where(sign == 0.0, np.sign(rec_table.data[rec_idx]).astype(np.float32), sign)
        rec_out[rec_idx] = sign * rec_mag
    if virt_idx.size:
        virt_mag = np.abs(virt_out[virt_idx].astype(np.float32))
        low = float(args.min_weight_scale) * virt_base_abs
        high = float(args.max_weight_scale) * np.maximum(virt_base_abs, 1.0e-12)
        virt_mag = np.clip(virt_mag, low, high).astype(np.float32, copy=False)
        virt_mag, virt_scale_arr = _project_magnitudes_by_segments(
            virt_mag,
            budgets.virt_order,
            budgets.virt_group_starts,
            budgets.virt_group_counts,
            budgets.virt_weight_budget_values,
            budgets.virt_wire_values,
            budgets.virt_wire_budget_values,
            renormalize_budget=bool(args.projection_renormalize_budget),
            max_values=high,
        )
        virt_scales.extend(virt_scale_arr.tolist())
        virt_out[virt_idx] = np.maximum(virt_mag, 0.0)
    rec_wire = float(np.sum(np.abs(rec_out[rec_idx].astype(np.float64)) * rec_table.distance_um[rec_idx].astype(np.float64))) if rec_idx.size else 0.0
    rec_wire_budget = float(sum(budgets.rec_wire_budget.values())) if budgets.rec_wire_budget else 0.0
    protected_mask = added_inh_annulus_projection_mask(rec_table, rec_idx, args)
    protected_abs = (
        float(np.sum(np.abs(rec_out[rec_idx[protected_mask]].astype(np.float64))))
        if rec_idx.size and np.any(protected_mask)
        else 0.0
    )
    protected_wire = (
        float(
            np.sum(
                np.abs(rec_out[rec_idx[protected_mask]].astype(np.float64))
                * rec_table.distance_um[rec_idx[protected_mask]].astype(np.float64)
            )
        )
        if rec_idx.size and np.any(protected_mask)
        else 0.0
    )
    virt_wire = (
        float(np.sum(np.abs(virt_out[virt_idx].astype(np.float64)) * np.asarray(budgets.virt_wire_values, dtype=np.float64)))
        if virt_idx.size and budgets.virt_wire_values is not None
        else 0.0
    )
    virt_wire_budget = float(sum(budgets.virt_wire_budget.values())) if budgets.virt_wire_budget else 0.0
    stats = {
        "recurrent_projection_groups": int(len(budgets.rec_weight_budget)),
        "virtual_projection_groups": int(len(budgets.virt_weight_budget)),
        "recurrent_scale_min": float(np.min(rec_scales)) if rec_scales else 1.0,
        "virtual_scale_min": float(np.min(virt_scales)) if virt_scales else 1.0,
        "plastic_recurrent_wire_cost": float(rec_wire),
        "plastic_recurrent_wire_budget": float(rec_wire_budget),
        "plastic_recurrent_wire_over": float(max(0.0, rec_wire - rec_wire_budget)),
        "plastic_recurrent_added_inh_annulus_edges": float(np.count_nonzero(protected_mask)) if rec_idx.size else 0.0,
        "plastic_recurrent_added_inh_annulus_abs_weight": float(protected_abs),
        "plastic_recurrent_added_inh_annulus_wire_cost": float(protected_wire),
        "plastic_virtual_wire_cost": float(virt_wire),
        "plastic_virtual_wire_budget": float(virt_wire_budget),
        "plastic_virtual_wire_over": float(max(0.0, virt_wire - virt_wire_budget)),
    }
    return rec_out, virt_out, stats


def _homeostatic_factor(log_error: np.ndarray, strength: float, max_step_scale: float) -> np.ndarray:
    if float(strength) <= 0.0 or log_error.size == 0:
        return np.ones(log_error.shape, dtype=np.float32)
    max_scale = max(float(max_step_scale), 1.0)
    if max_scale <= 1.0:
        return np.ones(log_error.shape, dtype=np.float32)
    log_limit = math.log(max_scale)
    step = np.clip(float(strength) * np.asarray(log_error, dtype=np.float32), -log_limit, log_limit)
    return np.exp(step).astype(np.float32, copy=False)


def apply_rate_homeostatic_projection(
    rec_weights: np.ndarray,
    virt_weights: np.ndarray,
    rec_table: CsrEdgeTable,
    virt_table: VirtualEdgeTable,
    selection: PlasticSelection,
    activity: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if not bool(args.homeostatic_projection):
        return rec_weights, virt_weights, {
            "homeostatic_enabled": 0.0,
            "homeostatic_rate_mean_hz": float("nan"),
            "homeostatic_rate_median_hz": float("nan"),
            "homeostatic_low_fraction": float("nan"),
            "homeostatic_high_fraction": float("nan"),
            "homeostatic_rec_e_factor_mean": 1.0,
            "homeostatic_rec_i_factor_mean": 1.0,
            "homeostatic_virtual_factor_mean": 1.0,
        }
    response_spikes_by_neuron, _virtual_response_spikes, response_duration_s = activity
    spikes = np.asarray(jax.device_get(response_spikes_by_neuron), dtype=np.float32)
    duration = float(np.asarray(jax.device_get(response_duration_s), dtype=np.float32))
    duration = max(duration, 1.0e-6)
    rates = np.mean(spikes, axis=0).astype(np.float32, copy=False) / np.float32(duration)
    target = max(float(args.homeostatic_target_rate_hz), 1.0e-6)
    floor = max(float(args.homeostatic_rate_floor_hz), 1.0e-6)
    log_error = np.log(np.float32(target) / np.maximum(rates, np.float32(floor))).astype(np.float32, copy=False)

    rec_out = np.asarray(rec_weights, dtype=np.float32).copy()
    virt_out = np.asarray(virt_weights, dtype=np.float32).copy()
    rec_idx = np.asarray(selection.recurrent_idx, dtype=np.int64)
    virt_idx = np.asarray(selection.virtual_idx, dtype=np.int64)
    rec_e_factor_mean = 1.0
    rec_i_factor_mean = 1.0
    virt_factor_mean = 1.0
    if rec_idx.size:
        target_error = log_error[np.asarray(rec_table.target[rec_idx], dtype=np.int64)]
        rec_is_exc = np.asarray(rec_table.data[rec_idx] >= 0.0, dtype=bool)
        factor = np.ones((rec_idx.size,), dtype=np.float32)
        if np.any(rec_is_exc):
            factor_e = _homeostatic_factor(
                target_error[rec_is_exc],
                float(args.homeostatic_strength_e),
                float(args.homeostatic_max_step_scale),
            )
            factor[rec_is_exc] = factor_e
            rec_e_factor_mean = float(np.mean(factor_e)) if factor_e.size else 1.0
        if np.any(~rec_is_exc):
            factor_i = _homeostatic_factor(
                -target_error[~rec_is_exc],
                float(args.homeostatic_strength_i),
                float(args.homeostatic_max_step_scale),
            )
            factor[~rec_is_exc] = factor_i
            rec_i_factor_mean = float(np.mean(factor_i)) if factor_i.size else 1.0
        rec_out[rec_idx] = rec_out[rec_idx] * factor
    if virt_idx.size:
        target_error_v = log_error[np.asarray(virt_table.target[virt_idx], dtype=np.int64)]
        factor_v = _homeostatic_factor(
            target_error_v,
            float(args.homeostatic_strength_virtual),
            float(args.homeostatic_max_step_scale),
        )
        virt_out[virt_idx] = np.maximum(virt_out[virt_idx] * factor_v, 0.0)
        virt_factor_mean = float(np.mean(factor_v)) if factor_v.size else 1.0
    stats = {
        "homeostatic_enabled": 1.0,
        "homeostatic_target_rate_hz": float(target),
        "homeostatic_rate_mean_hz": float(np.mean(rates)) if rates.size else float("nan"),
        "homeostatic_rate_median_hz": float(np.median(rates)) if rates.size else float("nan"),
        "homeostatic_low_fraction": float(np.mean(rates < target)) if rates.size else float("nan"),
        "homeostatic_high_fraction": float(np.mean(rates > target)) if rates.size else float("nan"),
        "homeostatic_rec_e_factor_mean": float(rec_e_factor_mean),
        "homeostatic_rec_i_factor_mean": float(rec_i_factor_mean),
        "homeostatic_virtual_factor_mean": float(virt_factor_mean),
    }
    return rec_out, virt_out, stats


def init_organization_state(coords_xz: np.ndarray, args: argparse.Namespace, bundle: Any) -> OrganizationState:
    coords = np.asarray(coords_xz, dtype=np.float32)
    block_um = max(float(args.organization_block_um), 1.0)
    x = coords[:, 0]
    z = coords[:, 1]
    bx = np.floor((x - float(np.min(x))) / block_um).astype(np.int32)
    bz = np.floor((z - float(np.min(z))) / block_um).astype(np.int32)
    nx = int(np.max(bx)) + 1 if bx.size else 1
    nz = int(np.max(bz)) + 1 if bz.size else 1
    block_by_neuron = (bz.astype(np.int64) * int(nx) + bx.astype(np.int64)).astype(np.int32, copy=False)
    block_count = int(nx) * int(nz)
    counts = np.bincount(block_by_neuron.astype(np.int64), minlength=block_count).astype(np.int32, copy=False)
    op_cell_mask = organization_op_cell_mask(bundle, args)
    op_counts = np.bincount(
        block_by_neuron[np.asarray(op_cell_mask, dtype=bool)].astype(np.int64),
        minlength=block_count,
    ).astype(np.int32, copy=False)
    taper_um = max(float(args.organization_boundary_taper_um), 0.0)
    if taper_um > 0.0 and nx > 0 and nz > 0:
        x_centers = (np.arange(int(nx), dtype=np.float32) + np.float32(0.5)) * np.float32(block_um)
        z_centers = (np.arange(int(nz), dtype=np.float32) + np.float32(0.5)) * np.float32(block_um)
        gx, gz = np.meshgrid(x_centers, z_centers, indexing="xy")
        width_um = np.float32(max(float(nx) * block_um, block_um))
        height_um = np.float32(max(float(nz) * block_um, block_um))
        edge_dist = np.minimum.reduce([gx, width_um - gx, gz, height_um - gz])
        block_boundary_weight = np.clip(edge_dist / np.float32(taper_um), 0.0, 1.0).reshape((block_count,)).astype(np.float32, copy=False)
    else:
        block_boundary_weight = np.ones((block_count,), dtype=np.float32)
    return OrganizationState(
        block_by_neuron=block_by_neuron,
        block_count=int(block_count),
        grid_nx=int(nx),
        grid_nz=int(nz),
        block_cell_counts=counts,
        op_cell_mask=np.asarray(op_cell_mask, dtype=bool),
        op_block_cell_counts=op_counts,
        op_real=np.zeros((int(block_count),), dtype=np.float32),
        op_imag=np.zeros((int(block_count),), dtype=np.float32),
        smooth_op_real=np.zeros((int(block_count),), dtype=np.float32),
        smooth_op_imag=np.zeros((int(block_count),), dtype=np.float32),
        smooth_confidence=np.zeros((int(block_count),), dtype=np.float32),
        filtered_op_real=np.zeros((int(block_count),), dtype=np.float32),
        filtered_op_imag=np.zeros((int(block_count),), dtype=np.float32),
        filtered_confidence=np.zeros((int(block_count),), dtype=np.float32),
        confidence=np.zeros((int(block_count),), dtype=np.float32),
        block_boundary_weight=block_boundary_weight,
        updates=0,
    )


def _organization_disabled_stats(state: Optional[OrganizationState], *, enabled: bool, applied: bool = False) -> Dict[str, float]:
    return {
        "organization_enabled": 1.0 if bool(enabled) else 0.0,
        "organization_update_applied": 1.0 if bool(applied) else 0.0,
        "organization_state_updates": float(state.updates if state is not None else 0),
        "organization_schedule_progress": float("nan"),
        "organization_op_cell_fraction": float("nan"),
        "organization_op_valid_cell_fraction": float("nan"),
        "organization_op_cell_conf_mean": float("nan"),
        "organization_op_ema_effective": float("nan"),
        "organization_blocks_active_fraction": float("nan"),
        "organization_block_confidence_mean": float("nan"),
        "organization_boundary_taper_um": float("nan"),
        "organization_boundary_weight_mean": float("nan"),
        "organization_boundary_weight_min": float("nan"),
        "organization_boundary_full_weight_fraction": float("nan"),
        "organization_filtered_blocks_active_fraction": float("nan"),
        "organization_filtered_confidence_mean": float("nan"),
        "organization_smooth_blocks_active_fraction": float("nan"),
        "organization_smooth_confidence_mean": float("nan"),
        "organization_raw_op_norm_mean": float("nan"),
        "organization_smooth_op_norm_mean": float("nan"),
        "organization_filtered_op_norm_mean": float("nan"),
        "organization_similarity_mean": float("nan"),
        "organization_local_e_field_source_code": float("nan"),
        "organization_remote_i_field_source_code": float("nan"),
        "organization_target_competition_enabled": float("nan"),
        "organization_competition_granularity_code": float("nan"),
        "organization_competition_stratify_receptor_enabled": float("nan"),
        "organization_competition_distance_bin_um": float("nan"),
        "organization_competition_distance_bins": float("nan"),
        "organization_field_local_sigma_blocks_effective": float("nan"),
        "organization_field_broad_sigma_blocks_effective": float("nan"),
        "organization_field_broad_strength_effective": float("nan"),
        "organization_field_contrast_gain_effective": float("nan"),
        "organization_smooth_field_sigma_blocks_effective": float("nan"),
        "organization_local_e_radius_um_effective": float("nan"),
        "organization_local_e_sigma_um_effective": float("nan"),
        "organization_local_e_strength_effective": float("nan"),
        "organization_remote_i_inner_um_effective": float("nan"),
        "organization_remote_i_outer_um_effective": float("nan"),
        "organization_remote_i_sigma_um_effective": float("nan"),
        "organization_remote_i_strength_effective": float("nan"),
        "organization_local_e_edges": 0.0,
        "organization_remote_i_edges": 0.0,
        "organization_local_e_factor_mean": 1.0,
        "organization_remote_i_factor_mean": 1.0,
        "organization_local_e_step_mean": 0.0,
        "organization_remote_i_step_mean": 0.0,
        "organization_local_e_centered_abs_mean": 0.0,
        "organization_remote_i_centered_abs_mean": 0.0,
        "organization_target_competition_normalize_enabled": 0.0,
        "organization_local_e_norm_denom_mean": 0.0,
        "organization_remote_i_norm_denom_mean": 0.0,
        "organization_local_e_potentiated_fraction": 0.0,
        "organization_local_e_depressed_fraction": 0.0,
        "organization_remote_i_potentiated_fraction": 0.0,
        "organization_remote_i_depressed_fraction": 0.0,
        "organization_local_e_target_count": 0.0,
        "organization_remote_i_target_count": 0.0,
    }


def _organization_gaussian_blur_grid(field: np.ndarray, sigma_blocks: float) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float32)
    sigma = float(sigma_blocks)
    if sigma <= 1.0e-6:
        return arr.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * np.square(offsets / sigma))
    kernel = kernel / max(float(np.sum(kernel)), 1.0e-12)

    work = arr.astype(np.float64, copy=False)
    padded_z = np.pad(work, ((radius, radius), (0, 0)), mode="constant", constant_values=0.0)
    tmp = np.empty_like(work)
    for zi in range(work.shape[0]):
        tmp[zi, :] = np.sum(padded_z[zi : zi + 2 * radius + 1, :] * kernel[:, None], axis=0)
    padded_x = np.pad(tmp, ((0, 0), (radius, radius)), mode="constant", constant_values=0.0)
    out = np.empty_like(tmp)
    for xi in range(work.shape[1]):
        out[:, xi] = np.sum(padded_x[:, xi : xi + 2 * radius + 1] * kernel[None, :], axis=1)
    return out.astype(np.float32, copy=False)


def _filtered_organization_field(
    op_real: np.ndarray,
    op_imag: np.ndarray,
    confidence: np.ndarray,
    state: OrganizationState,
    args: argparse.Namespace,
    control: Optional[DevelopmentalControl] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    raw_r = np.asarray(op_real, dtype=np.float32)
    raw_i = np.asarray(op_imag, dtype=np.float32)
    raw_conf = np.asarray(confidence, dtype=np.float32)
    raw_norm = np.sqrt(raw_r * raw_r + raw_i * raw_i + np.float32(1.0e-8))
    field_min_conf = float(args.organization_field_min_confidence)
    if field_min_conf < 0.0:
        field_min_conf = float(args.organization_min_confidence)
    op_counts = np.asarray(state.op_block_cell_counts, dtype=np.int32)
    if op_counts.shape != np.asarray(state.block_cell_counts).shape:
        op_counts = np.asarray(state.block_cell_counts, dtype=np.int32)
    count_valid = op_counts >= int(args.organization_min_block_cells)
    raw_valid = (
        count_valid
        & (raw_conf >= np.float32(float(args.organization_min_confidence)))
        & (raw_norm > np.float32(1.0e-5))
    )

    stats = {
        "organization_filtered_blocks_active_fraction": float(np.mean(raw_valid)) if raw_valid.size else float("nan"),
        "organization_filtered_confidence_mean": float(np.mean(raw_conf[raw_valid])) if np.any(raw_valid) else 0.0,
        "organization_smooth_blocks_active_fraction": float(np.mean(raw_valid)) if raw_valid.size else float("nan"),
        "organization_smooth_confidence_mean": float(np.mean(raw_conf[raw_valid])) if np.any(raw_valid) else 0.0,
        "organization_raw_op_norm_mean": float(np.mean(raw_norm[raw_valid])) if np.any(raw_valid) else 0.0,
        "organization_smooth_op_norm_mean": float(np.mean(raw_norm[raw_valid])) if np.any(raw_valid) else 0.0,
        "organization_filtered_op_norm_mean": float(np.mean(raw_norm[raw_valid])) if np.any(raw_valid) else 0.0,
        "organization_field_local_sigma_blocks_effective": float(args.organization_field_local_sigma_blocks),
        "organization_field_broad_sigma_blocks_effective": float(args.organization_field_broad_sigma_blocks),
        "organization_field_broad_strength_effective": float(args.organization_field_broad_strength),
        "organization_field_contrast_gain_effective": float(args.organization_field_contrast_gain),
        "organization_smooth_field_sigma_blocks_effective": float(args.organization_smooth_field_sigma_blocks),
    }
    if str(args.organization_field_filter) != "mexican_hat":
        return raw_r.copy(), raw_i.copy(), raw_conf.copy(), raw_r.copy(), raw_i.copy(), raw_conf.copy(), stats

    nx = int(state.grid_nx)
    nz = int(state.grid_nz)
    block_count = int(state.block_count)
    if nx <= 0 or nz <= 0 or nx * nz != block_count:
        return raw_r.copy(), raw_i.copy(), raw_conf.copy(), raw_r.copy(), raw_i.copy(), raw_conf.copy(), stats

    shape = (nz, nx)
    valid_weight = np.where(raw_valid, raw_conf, 0.0).astype(np.float32, copy=False)
    signal_r = (raw_r * valid_weight).reshape(shape)
    signal_i = (raw_i * valid_weight).reshape(shape)
    weight = valid_weight.reshape(shape)

    local_sigma = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_field_local_sigma_blocks",
            "organization_field_local_sigma_start_blocks",
        ),
        0.0,
    )
    broad_sigma = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_field_broad_sigma_blocks",
            "organization_field_broad_sigma_start_blocks",
        ),
        local_sigma,
    )
    broad_strength = float(
        np.clip(
            _scheduled_arg_float(
                args,
                control,
                "organization_field_broad_strength",
                "organization_field_broad_strength_start",
            ),
            0.0,
            1.5,
        )
    )
    contrast_gain = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_field_contrast_gain",
            "organization_field_contrast_gain_start",
        ),
        0.0,
    )

    local_den = _organization_gaussian_blur_grid(weight, local_sigma)
    local_r = _organization_gaussian_blur_grid(signal_r, local_sigma) / np.maximum(local_den, np.float32(1.0e-6))
    local_i = _organization_gaussian_blur_grid(signal_i, local_sigma) / np.maximum(local_den, np.float32(1.0e-6))

    smooth_sigma = _scheduled_arg_float(
        args,
        control,
        "organization_smooth_field_sigma_blocks",
        "organization_smooth_field_sigma_start_blocks",
    )
    if smooth_sigma < 0.0:
        smooth_sigma = local_sigma
    smooth_sigma = max(float(smooth_sigma), 0.0)
    smooth_den = _organization_gaussian_blur_grid(weight, smooth_sigma)
    smooth_r_grid = _organization_gaussian_blur_grid(signal_r, smooth_sigma) / np.maximum(smooth_den, np.float32(1.0e-6))
    smooth_i_grid = _organization_gaussian_blur_grid(signal_i, smooth_sigma) / np.maximum(smooth_den, np.float32(1.0e-6))
    smooth_conf_grid = np.clip(smooth_den, 0.0, 1.0).astype(np.float32, copy=False)
    smooth_norm_grid = np.sqrt(smooth_r_grid * smooth_r_grid + smooth_i_grid * smooth_i_grid + np.float32(1.0e-8))

    broad_den = _organization_gaussian_blur_grid(weight, broad_sigma)
    broad_r = _organization_gaussian_blur_grid(signal_r, broad_sigma) / np.maximum(broad_den, np.float32(1.0e-6))
    broad_i = _organization_gaussian_blur_grid(signal_i, broad_sigma) / np.maximum(broad_den, np.float32(1.0e-6))

    filtered_r_grid = local_r - np.float32(broad_strength) * broad_r
    filtered_i_grid = local_i - np.float32(broad_strength) * broad_i
    filtered_norm_grid = np.sqrt(filtered_r_grid * filtered_r_grid + filtered_i_grid * filtered_i_grid + np.float32(1.0e-8))
    contrast = np.clip(
        filtered_norm_grid
        * np.float32(contrast_gain),
        0.0,
        1.0,
    )
    filtered_conf_grid = np.clip(local_den * contrast, 0.0, 1.0).astype(np.float32, copy=False)
    filtered_conf = filtered_conf_grid.reshape((block_count,)).astype(np.float32, copy=False)
    filtered_r = filtered_r_grid.reshape((block_count,)).astype(np.float32, copy=False)
    filtered_i = filtered_i_grid.reshape((block_count,)).astype(np.float32, copy=False)
    smooth_conf = smooth_conf_grid.reshape((block_count,)).astype(np.float32, copy=False)
    smooth_r = smooth_r_grid.reshape((block_count,)).astype(np.float32, copy=False)
    smooth_i = smooth_i_grid.reshape((block_count,)).astype(np.float32, copy=False)
    smooth_norm = smooth_norm_grid.reshape((block_count,)).astype(np.float32, copy=False)
    filtered_norm = filtered_norm_grid.reshape((block_count,)).astype(np.float32, copy=False)
    smooth_min_conf = float(args.organization_smooth_field_min_confidence)
    if smooth_min_conf < 0.0:
        smooth_min_conf = field_min_conf
    smooth_valid = (
        count_valid
        & (smooth_conf >= np.float32(smooth_min_conf))
        & (smooth_norm >= np.float32(max(float(args.organization_smooth_field_min_norm), 0.0)))
    )
    filtered_valid = (
        count_valid
        & (filtered_conf >= np.float32(field_min_conf))
        & (filtered_norm >= np.float32(max(float(args.organization_field_min_filtered_norm), 0.0)))
    )
    stats = {
        "organization_filtered_blocks_active_fraction": float(np.mean(filtered_valid)) if filtered_valid.size else float("nan"),
        "organization_filtered_confidence_mean": float(np.mean(filtered_conf[filtered_valid])) if np.any(filtered_valid) else 0.0,
        "organization_smooth_blocks_active_fraction": float(np.mean(smooth_valid)) if smooth_valid.size else float("nan"),
        "organization_smooth_confidence_mean": float(np.mean(smooth_conf[smooth_valid])) if np.any(smooth_valid) else 0.0,
        "organization_raw_op_norm_mean": float(np.mean(raw_norm[raw_valid])) if np.any(raw_valid) else 0.0,
        "organization_smooth_op_norm_mean": float(np.mean(smooth_norm[smooth_valid])) if np.any(smooth_valid) else 0.0,
        "organization_filtered_op_norm_mean": float(np.mean(filtered_norm[filtered_valid])) if np.any(filtered_valid) else 0.0,
        "organization_field_local_sigma_blocks_effective": float(local_sigma),
        "organization_field_broad_sigma_blocks_effective": float(broad_sigma),
        "organization_field_broad_strength_effective": float(broad_strength),
        "organization_field_contrast_gain_effective": float(contrast_gain),
        "organization_smooth_field_sigma_blocks_effective": float(smooth_sigma),
    }
    return smooth_r, smooth_i, smooth_conf, filtered_r, filtered_i, filtered_conf, stats


def update_organization_state_from_activity(
    state: OrganizationState,
    activity: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    batch_data: TrialBatchData,
    args: argparse.Namespace,
    control: Optional[DevelopmentalControl] = None,
) -> Tuple[OrganizationState, Dict[str, float]]:
    response_spikes_by_neuron, _virtual_response_spikes, response_duration_s = activity
    spikes = np.asarray(jax.device_get(response_spikes_by_neuron), dtype=np.float32)
    duration = float(np.asarray(jax.device_get(response_duration_s), dtype=np.float32))
    duration = max(duration, 1.0e-6)
    rates = spikes / np.float32(duration)
    weights = np.asarray(batch_data.orientation_weight, dtype=np.float32)
    orientations = np.asarray(batch_data.orientations_deg, dtype=np.float32)
    if rates.ndim != 2 or weights.ndim != 2 or weights.shape[1] != rates.shape[0] or orientations.size != weights.shape[0]:
        next_state = replace(state, updates=int(state.updates) + 1)
        return next_state, _organization_disabled_stats(next_state, enabled=True, applied=False)

    tuning = weights @ rates
    baseline = np.min(tuning, axis=0, keepdims=True)
    positive = np.maximum(tuning - baseline, 0.0).astype(np.float32, copy=False)
    theta = np.deg2rad(orientations.astype(np.float32))
    raw_r = np.sum(positive * np.cos(2.0 * theta)[:, None].astype(np.float32), axis=0)
    raw_i = np.sum(positive * np.sin(2.0 * theta)[:, None].astype(np.float32), axis=0)
    denom = np.sum(positive, axis=0).astype(np.float32, copy=False)
    norm = np.sqrt(raw_r * raw_r + raw_i * raw_i + np.float32(1.0e-8))
    valid = denom > np.float32(1.0e-6)
    unit_r = np.zeros_like(raw_r, dtype=np.float32)
    unit_i = np.zeros_like(raw_i, dtype=np.float32)
    unit_r[valid] = raw_r[valid] / np.maximum(norm[valid], np.float32(1.0e-6))
    unit_i[valid] = raw_i[valid] / np.maximum(norm[valid], np.float32(1.0e-6))
    osi = np.zeros_like(raw_r, dtype=np.float32)
    osi[valid] = np.clip(norm[valid] / np.maximum(denom[valid], np.float32(1.0e-6)), 0.0, 1.0)
    mean_rate = np.mean(rates, axis=0).astype(np.float32, copy=False)
    rate_conf = np.clip(mean_rate / np.float32(max(float(args.organization_conf_rate_hz), 1.0e-6)), 0.0, 1.0)
    op_cell_mask = np.asarray(state.op_cell_mask, dtype=bool)
    if op_cell_mask.shape[0] != mean_rate.shape[0]:
        op_cell_mask = np.ones(mean_rate.shape, dtype=bool)
    reliable = (
        op_cell_mask
        & valid
        & (osi >= np.float32(max(float(args.organization_op_min_osi), 0.0)))
        & (mean_rate >= np.float32(max(float(args.organization_op_min_rate_hz), 0.0)))
    )
    osi_power = max(float(args.organization_op_osi_power), 0.0)
    rate_power = max(float(args.organization_op_rate_power), 0.0)
    osi_conf = np.power(np.maximum(osi, 0.0), osi_power).astype(np.float32, copy=False)
    rate_conf = np.power(np.maximum(rate_conf, 0.0), rate_power).astype(np.float32, copy=False)
    cell_conf = (osi_conf * rate_conf).astype(np.float32, copy=False)
    cell_conf[~reliable] = 0.0

    block = np.asarray(state.block_by_neuron, dtype=np.int64)
    block_count = int(state.block_count)
    sum_conf = np.bincount(block, weights=cell_conf.astype(np.float64), minlength=block_count).astype(np.float32, copy=False)
    sum_r = np.bincount(block, weights=(cell_conf * unit_r).astype(np.float64), minlength=block_count).astype(np.float32, copy=False)
    sum_i = np.bincount(block, weights=(cell_conf * unit_i).astype(np.float64), minlength=block_count).astype(np.float32, copy=False)
    counts = np.asarray(state.op_block_cell_counts, dtype=np.int32)
    if counts.shape != np.asarray(state.block_cell_counts).shape:
        counts = np.asarray(state.block_cell_counts, dtype=np.int32)
    has_signal = (sum_conf > np.float32(1.0e-6)) & (counts >= int(args.organization_min_block_cells))
    block_r = np.zeros((block_count,), dtype=np.float32)
    block_i = np.zeros((block_count,), dtype=np.float32)
    block_r[has_signal] = sum_r[has_signal] / np.maximum(sum_conf[has_signal], np.float32(1.0e-6))
    block_i[has_signal] = sum_i[has_signal] / np.maximum(sum_conf[has_signal], np.float32(1.0e-6))
    block_conf = np.zeros((block_count,), dtype=np.float32)
    block_conf[has_signal] = sum_conf[has_signal] / np.maximum(counts[has_signal].astype(np.float32), np.float32(1.0))
    boundary_weight = np.asarray(getattr(state, "block_boundary_weight", np.ones((block_count,), dtype=np.float32)), dtype=np.float32)
    if boundary_weight.shape != block_conf.shape:
        boundary_weight = np.ones_like(block_conf, dtype=np.float32)
    block_conf = (block_conf * np.clip(boundary_weight, 0.0, 1.0)).astype(np.float32, copy=False)

    ema = float(
        np.clip(
            _scheduled_arg_float(
                args,
                control,
                "organization_op_ema",
                "organization_op_ema_start",
                "organization_op_ema_final",
            ),
            0.0,
            1.0,
        )
    )
    op_real = np.asarray(state.op_real, dtype=np.float32).copy()
    op_imag = np.asarray(state.op_imag, dtype=np.float32).copy()
    confidence = np.asarray(state.confidence, dtype=np.float32).copy()
    op_real[has_signal] = (1.0 - ema) * op_real[has_signal] + ema * block_r[has_signal]
    op_imag[has_signal] = (1.0 - ema) * op_imag[has_signal] + ema * block_i[has_signal]
    confidence[has_signal] = (1.0 - ema) * confidence[has_signal] + ema * block_conf[has_signal]
    confidence[~has_signal] = (1.0 - ema) * confidence[~has_signal]
    confidence = (confidence * np.clip(boundary_weight, 0.0, 1.0)).astype(np.float32, copy=False)
    smooth_r, smooth_i, smooth_conf, filtered_r, filtered_i, filtered_conf, filter_stats = _filtered_organization_field(
        op_real,
        op_imag,
        confidence,
        state,
        args,
        control,
    )
    next_state = replace(
        state,
        op_real=op_real.astype(np.float32, copy=False),
        op_imag=op_imag.astype(np.float32, copy=False),
        smooth_op_real=smooth_r.astype(np.float32, copy=False),
        smooth_op_imag=smooth_i.astype(np.float32, copy=False),
        smooth_confidence=smooth_conf.astype(np.float32, copy=False),
        filtered_op_real=filtered_r.astype(np.float32, copy=False),
        filtered_op_imag=filtered_i.astype(np.float32, copy=False),
        filtered_confidence=filtered_conf.astype(np.float32, copy=False),
        confidence=confidence.astype(np.float32, copy=False),
        updates=int(state.updates) + 1,
    )
    active = confidence >= float(args.organization_min_confidence)
    stats = {
        "organization_enabled": 1.0,
        "organization_update_applied": 0.0,
        "organization_state_updates": float(next_state.updates),
        "organization_schedule_progress": float(control.progress) if control is not None else float("nan"),
        "organization_op_cell_fraction": float(np.mean(op_cell_mask)) if op_cell_mask.size else float("nan"),
        "organization_op_valid_cell_fraction": float(np.mean(reliable)) if reliable.size else float("nan"),
        "organization_op_cell_conf_mean": float(np.mean(cell_conf[reliable])) if np.any(reliable) else 0.0,
        "organization_op_ema_effective": float(ema),
        "organization_blocks_active_fraction": float(np.mean(active)) if active.size else float("nan"),
        "organization_block_confidence_mean": float(np.mean(confidence[active])) if np.any(active) else 0.0,
        "organization_boundary_taper_um": float(max(float(args.organization_boundary_taper_um), 0.0)),
        "organization_boundary_weight_mean": float(np.mean(boundary_weight)) if boundary_weight.size else float("nan"),
        "organization_boundary_weight_min": float(np.min(boundary_weight)) if boundary_weight.size else float("nan"),
        "organization_boundary_full_weight_fraction": float(np.mean(boundary_weight >= np.float32(0.999))) if boundary_weight.size else float("nan"),
        **filter_stats,
        "organization_similarity_mean": float("nan"),
        "organization_local_e_field_source_code": {"raw": 0.0, "smooth": 1.0, "filtered": 2.0}.get(str(args.organization_local_e_field_source), float("nan")),
        "organization_remote_i_field_source_code": {"raw": 0.0, "smooth": 1.0, "filtered": 2.0}.get(str(args.organization_remote_i_field_source), float("nan")),
        "organization_target_competition_enabled": 1.0 if bool(args.organization_target_competition) else 0.0,
        "organization_competition_granularity_code": {"target": 0.0, "block": 1.0}.get(str(args.organization_competition_granularity), float("nan")),
        "organization_competition_stratify_receptor_enabled": 1.0 if bool(args.organization_competition_stratify_receptor) else 0.0,
        "organization_competition_distance_bin_um": float(max(float(args.organization_competition_distance_bin_um), 0.0)),
        "organization_target_competition_normalize_enabled": 1.0 if str(args.organization_target_competition_normalize) == "std" else 0.0,
        "organization_local_e_edges": 0.0,
        "organization_remote_i_edges": 0.0,
        "organization_local_e_factor_mean": 1.0,
        "organization_remote_i_factor_mean": 1.0,
        "organization_local_e_step_mean": 0.0,
        "organization_remote_i_step_mean": 0.0,
        "organization_local_e_centered_abs_mean": 0.0,
        "organization_remote_i_centered_abs_mean": 0.0,
        "organization_local_e_potentiated_fraction": 0.0,
        "organization_local_e_depressed_fraction": 0.0,
        "organization_remote_i_potentiated_fraction": 0.0,
        "organization_remote_i_depressed_fraction": 0.0,
        "organization_local_e_target_count": 0.0,
        "organization_remote_i_target_count": 0.0,
    }
    return next_state, stats


def apply_op_organization_update(
    rec_weights: np.ndarray,
    virt_weights: np.ndarray,
    rec_table: CsrEdgeTable,
    selection: PlasticSelection,
    state: OrganizationState,
    global_step: int,
    control: DevelopmentalControl,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    interval = max(1, int(args.organization_update_interval))
    if (int(global_step) + 1) % interval != 0:
        return rec_weights, virt_weights, _organization_disabled_stats(state, enabled=True, applied=False)
    if float(args.organization_local_e_strength) <= 0.0 and float(args.organization_remote_i_strength) <= 0.0:
        return rec_weights, virt_weights, _organization_disabled_stats(state, enabled=True, applied=False)

    rec_idx = np.asarray(selection.recurrent_idx, dtype=np.int64)
    if rec_idx.size == 0:
        return rec_weights, virt_weights, _organization_disabled_stats(state, enabled=True, applied=False)

    raw_conf = np.asarray(state.confidence, dtype=np.float32)
    raw_real = np.asarray(state.op_real, dtype=np.float32)
    raw_imag = np.asarray(state.op_imag, dtype=np.float32)
    smooth_conf = np.asarray(state.smooth_confidence, dtype=np.float32)
    smooth_real = np.asarray(state.smooth_op_real, dtype=np.float32)
    smooth_imag = np.asarray(state.smooth_op_imag, dtype=np.float32)
    filtered_conf = np.asarray(state.filtered_confidence, dtype=np.float32)
    filtered_real = np.asarray(state.filtered_op_real, dtype=np.float32)
    filtered_imag = np.asarray(state.filtered_op_imag, dtype=np.float32)
    if smooth_conf.shape != raw_conf.shape or smooth_real.shape != raw_real.shape or smooth_imag.shape != raw_imag.shape:
        smooth_conf = raw_conf
        smooth_real = raw_real
        smooth_imag = raw_imag
    if filtered_conf.shape != raw_conf.shape or filtered_real.shape != raw_real.shape or filtered_imag.shape != raw_imag.shape:
        filtered_conf = raw_conf
        filtered_real = raw_real
        filtered_imag = raw_imag
    raw_norm = np.sqrt(raw_real * raw_real + raw_imag * raw_imag + np.float32(1.0e-8))
    smooth_norm = np.sqrt(smooth_real * smooth_real + smooth_imag * smooth_imag + np.float32(1.0e-8))
    filtered_norm = np.sqrt(filtered_real * filtered_real + filtered_imag * filtered_imag + np.float32(1.0e-8))
    field_min_conf = float(args.organization_field_min_confidence)
    if field_min_conf < 0.0:
        field_min_conf = float(args.organization_min_confidence)
    smooth_min_conf = float(args.organization_smooth_field_min_confidence)
    if smooth_min_conf < 0.0:
        smooth_min_conf = field_min_conf
    op_counts = np.asarray(state.op_block_cell_counts, dtype=np.int32)
    if op_counts.shape != np.asarray(state.block_cell_counts).shape:
        op_counts = np.asarray(state.block_cell_counts, dtype=np.int32)
    count_valid = op_counts >= int(args.organization_min_block_cells)
    raw_valid_block = (
        (raw_conf >= np.float32(float(args.organization_min_confidence)))
        & (raw_norm > np.float32(1.0e-5))
        & count_valid
    )
    smooth_valid_block = (
        (smooth_conf >= np.float32(smooth_min_conf))
        & (smooth_norm >= np.float32(max(float(args.organization_smooth_field_min_norm), 1.0e-5)))
        & count_valid
    )
    filtered_valid_block = (
        (filtered_conf >= np.float32(field_min_conf))
        & (filtered_norm >= np.float32(max(float(args.organization_field_min_filtered_norm), 1.0e-5)))
        & count_valid
    )
    source_codes = {"raw": 0.0, "smooth": 1.0, "filtered": 2.0}

    def select_field(source: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        if source == "raw":
            return raw_real, raw_imag, raw_conf, raw_norm, raw_valid_block, source_codes["raw"]
        if source == "smooth":
            return smooth_real, smooth_imag, smooth_conf, smooth_norm, smooth_valid_block, source_codes["smooth"]
        return filtered_real, filtered_imag, filtered_conf, filtered_norm, filtered_valid_block, source_codes["filtered"]

    e_source = str(args.organization_local_e_field_source)
    i_source = str(args.organization_remote_i_field_source)
    e_real, e_imag, e_conf, e_norm, e_valid_block, e_source_code = select_field(e_source)
    i_real, i_imag, i_conf, i_norm, i_valid_block, i_source_code = select_field(i_source)
    if not np.any(e_valid_block) and not np.any(i_valid_block):
        stats = _organization_disabled_stats(state, enabled=True, applied=False)
        stats["organization_blocks_active_fraction"] = float(np.mean(raw_valid_block)) if raw_valid_block.size else float("nan")
        stats["organization_block_confidence_mean"] = float(np.mean(raw_conf[raw_valid_block])) if np.any(raw_valid_block) else 0.0
        stats["organization_filtered_blocks_active_fraction"] = float(np.mean(filtered_valid_block)) if filtered_valid_block.size else float("nan")
        stats["organization_filtered_confidence_mean"] = float(np.mean(filtered_conf[filtered_valid_block])) if np.any(filtered_valid_block) else 0.0
        stats["organization_smooth_blocks_active_fraction"] = float(np.mean(smooth_valid_block)) if smooth_valid_block.size else float("nan")
        stats["organization_smooth_confidence_mean"] = float(np.mean(smooth_conf[smooth_valid_block])) if np.any(smooth_valid_block) else 0.0
        stats["organization_raw_op_norm_mean"] = float(np.mean(raw_norm[raw_valid_block])) if np.any(raw_valid_block) else 0.0
        stats["organization_smooth_op_norm_mean"] = float(np.mean(smooth_norm[smooth_valid_block])) if np.any(smooth_valid_block) else 0.0
        stats["organization_filtered_op_norm_mean"] = float(np.mean(filtered_norm[filtered_valid_block])) if np.any(filtered_valid_block) else 0.0
        stats["organization_local_e_field_source_code"] = float(e_source_code)
        stats["organization_remote_i_field_source_code"] = float(i_source_code)
        stats["organization_competition_granularity_code"] = {"target": 0.0, "block": 1.0}.get(str(args.organization_competition_granularity), float("nan"))
        stats["organization_target_competition_normalize_enabled"] = (
            1.0 if str(args.organization_target_competition_normalize) == "std" else 0.0
        )
        stats["organization_local_e_norm_denom_mean"] = 0.0
        stats["organization_remote_i_norm_denom_mean"] = 0.0
        return rec_weights, virt_weights, stats

    e_unit_r = np.zeros_like(e_real, dtype=np.float32)
    e_unit_i = np.zeros_like(e_imag, dtype=np.float32)
    i_unit_r = np.zeros_like(i_real, dtype=np.float32)
    i_unit_i = np.zeros_like(i_imag, dtype=np.float32)
    e_unit_r[e_valid_block] = e_real[e_valid_block] / np.maximum(e_norm[e_valid_block], np.float32(1.0e-6))
    e_unit_i[e_valid_block] = e_imag[e_valid_block] / np.maximum(e_norm[e_valid_block], np.float32(1.0e-6))
    i_unit_r[i_valid_block] = i_real[i_valid_block] / np.maximum(i_norm[i_valid_block], np.float32(1.0e-6))
    i_unit_i[i_valid_block] = i_imag[i_valid_block] / np.maximum(i_norm[i_valid_block], np.float32(1.0e-6))
    block_by_neuron = np.asarray(state.block_by_neuron, dtype=np.int64)
    rec_out = np.asarray(rec_weights, dtype=np.float32).copy()
    block_size = max(1, int(args.organization_edge_block_size))
    max_scale = max(float(args.organization_max_step_scale), 1.0)
    log_limit = math.log(max_scale) if max_scale > 1.0 else 0.0
    lr_scale = float(control.lr_recurrent_scale)
    e_strength_base = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_local_e_strength",
            "organization_local_e_strength_start",
        ),
        0.0,
    )
    i_strength_base = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_remote_i_strength",
            "organization_remote_i_strength_start",
        ),
        0.0,
    )
    e_strength = e_strength_base * lr_scale
    i_strength = i_strength_base * lr_scale
    local_e_radius = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_local_e_radius_um",
            "organization_local_e_radius_start_um",
        ),
        0.0,
    )
    local_e_sigma = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_local_e_sigma_um",
            "organization_local_e_sigma_start_um",
        ),
        1.0,
    )
    remote_i_inner = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_remote_i_inner_um",
            "organization_remote_i_inner_start_um",
        ),
        0.0,
    )
    remote_i_outer = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_remote_i_outer_um",
            "organization_remote_i_outer_start_um",
        ),
        remote_i_inner,
    )
    remote_i_center = 0.5 * (remote_i_inner + remote_i_outer)
    remote_i_sigma = max(
        _scheduled_arg_float(
            args,
            control,
            "organization_remote_i_sigma_um",
            "organization_remote_i_sigma_start_um",
        ),
        1.0,
    )
    e_threshold = float(args.organization_local_e_sim_threshold)
    i_threshold = float(args.organization_remote_i_dissim_threshold)
    target_competition = bool(args.organization_target_competition)
    target_competition_min_edges = max(1, int(args.organization_target_competition_min_edges))
    target_norm_mode = str(args.organization_target_competition_normalize)
    target_std_floor = max(float(args.organization_target_competition_std_floor), 1.0e-6)
    target_drive_clip = max(float(args.organization_target_competition_drive_clip), 0.0)
    competition_granularity = str(args.organization_competition_granularity)
    num_neurons = int(block_by_neuron.size)
    base_competition_units = int(state.block_count) if competition_granularity == "block" else int(num_neurons)
    stratify_receptor = bool(args.organization_competition_stratify_receptor)
    receptor_units = 4 if stratify_receptor else 1
    competition_distance_bin_um = max(float(args.organization_competition_distance_bin_um), 0.0)
    if competition_distance_bin_um > 0.0:
        distance_max = float(args.organization_competition_distance_max_um)
        if distance_max <= 0.0:
            distance_max = max(float(local_e_radius), float(remote_i_outer), float(args.local_exc_radius_um), float(args.local_inh_radius_um))
        competition_distance_bins = max(1, int(math.ceil(max(float(distance_max), 1.0) / competition_distance_bin_um)) + 1)
    else:
        competition_distance_bins = 1
    competition_units = int(base_competition_units) * int(receptor_units) * int(competition_distance_bins)

    def competition_keys(target: np.ndarray, receptor: np.ndarray, dist: np.ndarray) -> np.ndarray:
        if competition_granularity == "block":
            key = block_by_neuron[np.asarray(target, dtype=np.int64)].astype(np.int64, copy=False)
        else:
            key = np.asarray(target, dtype=np.int64)
        if stratify_receptor:
            key = key * np.int64(4) + np.clip(np.asarray(receptor, dtype=np.int64), 0, 3)
        if competition_distance_bins > 1:
            dist_bin = np.floor(np.maximum(np.asarray(dist, dtype=np.float32), 0.0) / np.float32(competition_distance_bin_um)).astype(np.int64)
            dist_bin = np.clip(dist_bin, 0, int(competition_distance_bins) - 1)
            key = key * np.int64(competition_distance_bins) + dist_bin
        return key.astype(np.int64, copy=False)

    def chunk_terms(local_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        source = np.asarray(rec_table.source[local_idx], dtype=np.int64)
        target = np.asarray(rec_table.target[local_idx], dtype=np.int64)
        src_block = block_by_neuron[source]
        tgt_block = block_by_neuron[target]
        e_valid = e_valid_block[src_block] & e_valid_block[tgt_block]
        e_sim = e_unit_r[src_block] * e_unit_r[tgt_block] + e_unit_i[src_block] * e_unit_i[tgt_block]
        e_sim = np.clip(e_sim.astype(np.float32, copy=False), -1.0, 1.0)
        e_conf_pair = np.sqrt(np.maximum(e_conf[src_block] * e_conf[tgt_block], np.float32(0.0))).astype(np.float32, copy=False)
        i_valid = i_valid_block[src_block] & i_valid_block[tgt_block]
        i_sim = i_unit_r[src_block] * i_unit_r[tgt_block] + i_unit_i[src_block] * i_unit_i[tgt_block]
        i_sim = np.clip(i_sim.astype(np.float32, copy=False), -1.0, 1.0)
        i_conf_pair = np.sqrt(np.maximum(i_conf[src_block] * i_conf[tgt_block], np.float32(0.0))).astype(np.float32, copy=False)
        dist = np.asarray(rec_table.distance_um[local_idx], dtype=np.float32)
        receptor = np.asarray(rec_table.receptor[local_idx], dtype=np.int64)
        is_exc_edge = np.asarray(rec_table.data[local_idx] >= 0.0, dtype=bool)
        return target, receptor, e_valid, e_sim, e_conf_pair, i_valid, i_sim, i_conf_pair, dist, is_exc_edge

    e_target_sum: Optional[np.ndarray] = None
    e_target_sumsq: Optional[np.ndarray] = None
    e_target_count: Optional[np.ndarray] = None
    i_target_sum: Optional[np.ndarray] = None
    i_target_sumsq: Optional[np.ndarray] = None
    i_target_count: Optional[np.ndarray] = None
    if target_competition:
        if e_strength > 0.0 and local_e_radius > 0.0:
            e_target_sum = np.zeros((competition_units,), dtype=np.float64)
            e_target_sumsq = np.zeros((competition_units,), dtype=np.float64)
            e_target_count = np.zeros((competition_units,), dtype=np.int64)
        if i_strength > 0.0 and remote_i_outer > remote_i_inner:
            i_target_sum = np.zeros((competition_units,), dtype=np.float64)
            i_target_sumsq = np.zeros((competition_units,), dtype=np.float64)
            i_target_count = np.zeros((competition_units,), dtype=np.int64)
        for start_i in range(0, int(rec_idx.size), block_size):
            local_idx = rec_idx[start_i : start_i + block_size]
            target, receptor, e_valid, e_sim, e_conf_pair, i_valid, i_sim, i_conf_pair, dist, is_exc_edge = chunk_terms(local_idx)
            if not np.any(e_valid) and not np.any(i_valid):
                continue
            if e_target_sum is not None and e_target_count is not None:
                e_mask = e_valid & is_exc_edge & (dist <= np.float32(local_e_radius))
                if np.any(e_mask):
                    e_kernel = np.exp(-np.square(dist[e_mask].astype(np.float64)) / (2.0 * local_e_sigma * local_e_sigma)).astype(np.float32)
                    e_drive = (e_sim[e_mask] - np.float32(e_threshold)) * e_conf_pair[e_mask] * e_kernel
                    e_tgt = competition_keys(target[e_mask], receptor[e_mask], dist[e_mask])
                    e_target_sum += np.bincount(e_tgt, weights=e_drive.astype(np.float64), minlength=competition_units)
                    if e_target_sumsq is not None:
                        e_target_sumsq += np.bincount(e_tgt, weights=np.square(e_drive.astype(np.float64)), minlength=competition_units)
                    e_target_count += np.bincount(e_tgt, minlength=competition_units)
            if i_target_sum is not None and i_target_count is not None:
                i_mask = i_valid & (~is_exc_edge) & (dist >= np.float32(remote_i_inner)) & (dist <= np.float32(remote_i_outer))
                if np.any(i_mask):
                    i_kernel = np.exp(-np.square(dist[i_mask].astype(np.float64) - remote_i_center) / (2.0 * remote_i_sigma * remote_i_sigma)).astype(np.float32)
                    dissim = 0.5 * (1.0 - i_sim[i_mask])
                    i_drive = (dissim - np.float32(i_threshold)) * i_conf_pair[i_mask] * i_kernel
                    i_tgt = competition_keys(target[i_mask], receptor[i_mask], dist[i_mask])
                    i_target_sum += np.bincount(i_tgt, weights=i_drive.astype(np.float64), minlength=competition_units)
                    if i_target_sumsq is not None:
                        i_target_sumsq += np.bincount(i_tgt, weights=np.square(i_drive.astype(np.float64)), minlength=competition_units)
                    i_target_count += np.bincount(i_tgt, minlength=competition_units)

    e_factor_sum = 0.0
    i_factor_sum = 0.0
    e_step_sum = 0.0
    i_step_sum = 0.0
    e_centered_abs_sum = 0.0
    i_centered_abs_sum = 0.0
    e_norm_denom_sum = 0.0
    i_norm_denom_sum = 0.0
    e_norm_count = 0
    i_norm_count = 0
    e_pot_count = 0
    e_dep_count = 0
    i_pot_count = 0
    i_dep_count = 0
    e_count = 0
    i_count = 0
    sim_sum = 0.0
    sim_count = 0
    for start_i in range(0, int(rec_idx.size), block_size):
        local_idx = rec_idx[start_i : start_i + block_size]
        target, receptor, e_valid, e_sim, e_conf_pair, i_valid, i_sim, i_conf_pair, dist, is_exc_edge = chunk_terms(local_idx)
        if not np.any(e_valid) and not np.any(i_valid):
            continue
        factor = np.ones((local_idx.size,), dtype=np.float32)
        if e_strength > 0.0 and local_e_radius > 0.0:
            e_mask = e_valid & is_exc_edge & (dist <= np.float32(local_e_radius))
            if np.any(e_mask):
                e_kernel = np.exp(-np.square(dist[e_mask].astype(np.float64)) / (2.0 * local_e_sigma * local_e_sigma)).astype(np.float32)
                if target_competition and e_target_sum is not None and e_target_count is not None:
                    e_drive = (e_sim[e_mask] - np.float32(e_threshold)) * e_conf_pair[e_mask] * e_kernel
                    e_tgt = competition_keys(target[e_mask], receptor[e_mask], dist[e_mask])
                    counts = e_target_count[e_tgt]
                    good_targets = counts >= target_competition_min_edges
                    target_mean = np.zeros_like(e_drive, dtype=np.float32)
                    if np.any(good_targets):
                        target_mean[good_targets] = (
                            e_target_sum[e_tgt[good_targets]] / np.maximum(counts[good_targets].astype(np.float64), 1.0)
                        ).astype(np.float32)
                    e_drive = e_drive - target_mean
                    e_drive[~good_targets] = 0.0
                    if target_norm_mode == "std" and e_target_sumsq is not None:
                        denom = np.ones_like(e_drive, dtype=np.float32)
                        if np.any(good_targets):
                            means = target_mean[good_targets].astype(np.float64)
                            valid_counts = np.maximum(counts[good_targets].astype(np.float64), 1.0)
                            var = e_target_sumsq[e_tgt[good_targets]] / valid_counts - means * means
                            denom[good_targets] = np.sqrt(np.maximum(var, target_std_floor * target_std_floor)).astype(np.float32)
                        e_drive = e_drive / np.maximum(denom, np.float32(target_std_floor))
                        if target_drive_clip > 0.0:
                            e_drive = np.clip(e_drive, -np.float32(target_drive_clip), np.float32(target_drive_clip))
                        e_norm_denom_sum += float(np.sum(denom[good_targets].astype(np.float64))) if np.any(good_targets) else 0.0
                        e_norm_count += int(np.count_nonzero(good_targets))
                    e_centered_abs_sum += float(np.sum(np.abs(e_drive).astype(np.float64)))
                else:
                    e_drive = np.maximum(e_sim[e_mask] - np.float32(e_threshold), 0.0) * e_conf_pair[e_mask] * e_kernel
                e_step = np.clip(e_strength * e_drive, -log_limit, log_limit) if log_limit > 0.0 else np.zeros_like(e_drive)
                e_factor = np.exp(e_step).astype(np.float32, copy=False)
                factor[e_mask] *= e_factor
                e_factor_sum += float(np.sum(e_factor.astype(np.float64)))
                e_step_sum += float(np.sum(e_step.astype(np.float64)))
                e_pot_count += int(np.count_nonzero(e_step > np.float32(1.0e-8)))
                e_dep_count += int(np.count_nonzero(e_step < np.float32(-1.0e-8)))
                e_count += int(e_factor.size)
        if i_strength > 0.0 and remote_i_outer > remote_i_inner:
            i_mask = i_valid & (~is_exc_edge) & (dist >= np.float32(remote_i_inner)) & (dist <= np.float32(remote_i_outer))
            if np.any(i_mask):
                i_kernel = np.exp(-np.square(dist[i_mask].astype(np.float64) - remote_i_center) / (2.0 * remote_i_sigma * remote_i_sigma)).astype(np.float32)
                dissim = 0.5 * (1.0 - i_sim[i_mask])
                if target_competition and i_target_sum is not None and i_target_count is not None:
                    i_drive = (dissim - np.float32(i_threshold)) * i_conf_pair[i_mask] * i_kernel
                    i_tgt = competition_keys(target[i_mask], receptor[i_mask], dist[i_mask])
                    counts = i_target_count[i_tgt]
                    good_targets = counts >= target_competition_min_edges
                    target_mean = np.zeros_like(i_drive, dtype=np.float32)
                    if np.any(good_targets):
                        target_mean[good_targets] = (
                            i_target_sum[i_tgt[good_targets]] / np.maximum(counts[good_targets].astype(np.float64), 1.0)
                        ).astype(np.float32)
                    i_drive = i_drive - target_mean
                    i_drive[~good_targets] = 0.0
                    if target_norm_mode == "std" and i_target_sumsq is not None:
                        denom = np.ones_like(i_drive, dtype=np.float32)
                        if np.any(good_targets):
                            means = target_mean[good_targets].astype(np.float64)
                            valid_counts = np.maximum(counts[good_targets].astype(np.float64), 1.0)
                            var = i_target_sumsq[i_tgt[good_targets]] / valid_counts - means * means
                            denom[good_targets] = np.sqrt(np.maximum(var, target_std_floor * target_std_floor)).astype(np.float32)
                        i_drive = i_drive / np.maximum(denom, np.float32(target_std_floor))
                        if target_drive_clip > 0.0:
                            i_drive = np.clip(i_drive, -np.float32(target_drive_clip), np.float32(target_drive_clip))
                        i_norm_denom_sum += float(np.sum(denom[good_targets].astype(np.float64))) if np.any(good_targets) else 0.0
                        i_norm_count += int(np.count_nonzero(good_targets))
                    i_centered_abs_sum += float(np.sum(np.abs(i_drive).astype(np.float64)))
                else:
                    i_drive = np.maximum(dissim - np.float32(i_threshold), 0.0) * i_conf_pair[i_mask] * i_kernel
                i_step = np.clip(i_strength * i_drive, -log_limit, log_limit) if log_limit > 0.0 else np.zeros_like(i_drive)
                i_factor = np.exp(i_step).astype(np.float32, copy=False)
                factor[i_mask] *= i_factor
                i_factor_sum += float(np.sum(i_factor.astype(np.float64)))
                i_step_sum += float(np.sum(i_step.astype(np.float64)))
                i_pot_count += int(np.count_nonzero(i_step > np.float32(1.0e-8)))
                i_dep_count += int(np.count_nonzero(i_step < np.float32(-1.0e-8)))
                i_count += int(i_factor.size)
        changed = factor != 1.0
        if np.any(changed):
            rec_out[local_idx[changed]] = rec_out[local_idx[changed]] * factor[changed]
        sim_sum += float(np.sum(e_sim[e_valid].astype(np.float64)) + np.sum(i_sim[i_valid].astype(np.float64)))
        sim_count += int(np.count_nonzero(e_valid) + np.count_nonzero(i_valid))

    stats = {
        "organization_enabled": 1.0,
        "organization_update_applied": 1.0,
        "organization_state_updates": float(state.updates),
        "organization_schedule_progress": float(control.progress),
        "organization_blocks_active_fraction": float(np.mean(raw_valid_block)) if raw_valid_block.size else float("nan"),
        "organization_block_confidence_mean": float(np.mean(raw_conf[raw_valid_block])) if np.any(raw_valid_block) else 0.0,
        "organization_filtered_blocks_active_fraction": float(np.mean(filtered_valid_block)) if filtered_valid_block.size else float("nan"),
        "organization_filtered_confidence_mean": float(np.mean(filtered_conf[filtered_valid_block])) if np.any(filtered_valid_block) else 0.0,
        "organization_smooth_blocks_active_fraction": float(np.mean(smooth_valid_block)) if smooth_valid_block.size else float("nan"),
        "organization_smooth_confidence_mean": float(np.mean(smooth_conf[smooth_valid_block])) if np.any(smooth_valid_block) else 0.0,
        "organization_raw_op_norm_mean": float(np.mean(raw_norm[raw_valid_block])) if np.any(raw_valid_block) else 0.0,
        "organization_smooth_op_norm_mean": float(np.mean(smooth_norm[smooth_valid_block])) if np.any(smooth_valid_block) else 0.0,
        "organization_filtered_op_norm_mean": float(np.mean(filtered_norm[filtered_valid_block])) if np.any(filtered_valid_block) else 0.0,
        "organization_similarity_mean": float(sim_sum / max(sim_count, 1)),
        "organization_local_e_field_source_code": float(e_source_code),
        "organization_remote_i_field_source_code": float(i_source_code),
        "organization_target_competition_enabled": 1.0 if target_competition else 0.0,
        "organization_competition_granularity_code": {"target": 0.0, "block": 1.0}.get(competition_granularity, float("nan")),
        "organization_competition_stratify_receptor_enabled": 1.0 if stratify_receptor else 0.0,
        "organization_competition_distance_bin_um": float(competition_distance_bin_um),
        "organization_competition_distance_bins": float(competition_distance_bins),
        "organization_local_e_radius_um_effective": float(local_e_radius),
        "organization_local_e_sigma_um_effective": float(local_e_sigma),
        "organization_local_e_strength_effective": float(e_strength_base),
        "organization_remote_i_inner_um_effective": float(remote_i_inner),
        "organization_remote_i_outer_um_effective": float(remote_i_outer),
        "organization_remote_i_sigma_um_effective": float(remote_i_sigma),
        "organization_remote_i_strength_effective": float(i_strength_base),
        "organization_local_e_edges": float(e_count),
        "organization_remote_i_edges": float(i_count),
        "organization_local_e_factor_mean": float(e_factor_sum / max(e_count, 1)),
        "organization_remote_i_factor_mean": float(i_factor_sum / max(i_count, 1)),
        "organization_local_e_step_mean": float(e_step_sum / max(e_count, 1)),
        "organization_remote_i_step_mean": float(i_step_sum / max(i_count, 1)),
        "organization_local_e_centered_abs_mean": float(e_centered_abs_sum / max(e_count, 1)),
        "organization_remote_i_centered_abs_mean": float(i_centered_abs_sum / max(i_count, 1)),
        "organization_target_competition_normalize_enabled": 1.0 if target_norm_mode == "std" else 0.0,
        "organization_local_e_norm_denom_mean": float(e_norm_denom_sum / max(e_norm_count, 1)),
        "organization_remote_i_norm_denom_mean": float(i_norm_denom_sum / max(i_norm_count, 1)),
        "organization_local_e_potentiated_fraction": float(e_pot_count / max(e_count, 1)),
        "organization_local_e_depressed_fraction": float(e_dep_count / max(e_count, 1)),
        "organization_remote_i_potentiated_fraction": float(i_pot_count / max(i_count, 1)),
        "organization_remote_i_depressed_fraction": float(i_dep_count / max(i_count, 1)),
        "organization_local_e_target_count": float(np.count_nonzero(e_target_count >= target_competition_min_edges)) if e_target_count is not None else 0.0,
        "organization_remote_i_target_count": float(np.count_nonzero(i_target_count >= target_competition_min_edges)) if i_target_count is not None else 0.0,
    }
    return rec_out, virt_weights, stats


def orientation_from_responses(
    response_rates: jnp.ndarray,
    orientation_weight: jnp.ndarray,
    orientations_deg: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
    tuning = orientation_weight @ response_rates
    baseline = jnp.min(tuning, axis=0, keepdims=True)
    positive = jax.nn.relu(tuning - baseline)
    theta_rad = jnp.deg2rad(orientations_deg)
    raw_r = jnp.sum(positive * jnp.cos(2.0 * theta_rad)[:, None], axis=0)
    raw_i = jnp.sum(positive * jnp.sin(2.0 * theta_rad)[:, None], axis=0)
    denom = jnp.sum(positive, axis=0) + 1.0e-6
    mag = jnp.sqrt(raw_r * raw_r + raw_i * raw_i + 1.0e-8)
    osi = jnp.clip(mag / denom, 0.0, 1.0)
    pref = (0.5 * jnp.rad2deg(jnp.arctan2(raw_i, raw_r)) + 180.0) % 180.0
    valid = (denom > 1.0e-5).astype(jnp.float32)
    valid_n = jnp.maximum(jnp.sum(valid), 1.0)
    terms = {
        "mean_osi": jnp.sum(valid * osi) / valid_n,
        "valid_fraction": jnp.mean(valid),
        "mean_response_rate_hz": jnp.mean(response_rates),
        "silent_fraction": jnp.mean((response_rates < 0.1).astype(jnp.float32)),
    }
    return tuning, pref, osi, valid, terms


def simulate_response_rates_fixed(
    recurrent_weights: jnp.ndarray,
    virtual_weights: jnp.ndarray,
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    window_batch: WindowBatch,
    response_mask: jnp.ndarray,
    *,
    response_rate_mode: str,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    batch_size = int(window_batch.event_indices.shape[0])
    sampled_count = int(spec.sample_neuron_indices.shape[0])
    params = SynapseParams(weights=jnp.concatenate([recurrent_weights, virtual_weights], axis=0))
    state = initial_state(constants, batch_size, event_capacity=int(spec.max_events))
    state["rate_trace"] = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
    sampled_response_spikes0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
    filtered_response_sum0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)

    def scan_step(carry, step_idx):
        state, sampled_response_spikes, filtered_response_sum, spike_sum, sampled_spike_sum, response_spike_sum, response_network_spike_sum, event_sum, event_max, event_overflow = carry
        event_batch, event_row, event_value, event_count = build_step_events(state, window_batch, step_idx, constants, spec)
        updates, event_count_f = apply_event_updates(
            event_batch,
            event_row,
            event_value,
            event_count,
            params,
            spec,
            (batch_size, int(spec.csr_shape[1])),
        )
        syn_updates = updates.reshape((batch_size, constants.num_receptors, constants.num_neurons))
        state, spikes = glif_step(constants, state, syn_updates)
        write_slot = state["buffer_step"]
        state = dict(state)
        spike_batch, spike_row, spike_value, spike_count = build_events(spikes, max_events=int(spec.max_events))
        state["event_batch_ring"] = state["event_batch_ring"].at[write_slot].set(spike_batch)
        state["event_row_ring"] = state["event_row_ring"].at[write_slot].set(spike_row)
        state["event_value_ring"] = state["event_value_ring"].at[write_slot].set(spike_value)
        state["event_count_ring"] = state["event_count_ring"].at[write_slot].set(spike_count)
        state["buffer_step"] = (state["buffer_step"] + 1) % (constants.recurrent_max_delay + 1)
        sampled_spikes = spikes[:, spec.sample_neuron_indices]
        spike_rates = sampled_spikes / spec.dt_sec
        rate_trace = spec.rate_filter_alpha * state["rate_trace"] + (1.0 - spec.rate_filter_alpha) * spike_rates
        state["rate_trace"] = rate_trace
        active_f = response_mask[step_idx].astype(jnp.float32)
        sampled_response_spikes = sampled_response_spikes + active_f * sampled_spikes
        filtered_response_sum = filtered_response_sum + active_f * rate_trace
        spike_sum = spike_sum + jnp.sum(spikes)
        sampled_spike_sum = sampled_spike_sum + jnp.sum(sampled_spikes)
        response_spike_sum = response_spike_sum + active_f * jnp.sum(sampled_spikes)
        response_network_spike_sum = response_network_spike_sum + active_f * jnp.sum(spikes)
        event_sum = event_sum + event_count_f
        event_max = jnp.maximum(event_max, event_count_f)
        event_overflow = event_overflow + (event_count_f > float(spec.max_events)).astype(jnp.float32)
        return (
            state,
            sampled_response_spikes,
            filtered_response_sum,
            spike_sum,
            sampled_spike_sum,
            response_spike_sum,
            response_network_spike_sum,
            event_sum,
            event_max,
            event_overflow,
        ), None

    final, _ = jax.lax.scan(
        jax.checkpoint(scan_step),
        (
            state,
            sampled_response_spikes0,
            filtered_response_sum0,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        ),
        jnp.arange(int(spec.total_steps), dtype=jnp.int32),
    )
    _, sampled_response_spikes, filtered_response_sum, spike_sum, sampled_spike_sum, response_spike_sum, response_network_spike_sum, event_sum, event_max, event_overflow = final
    response_steps = jnp.maximum(jnp.sum(response_mask.astype(jnp.float32)), 1.0)
    response_duration_s = response_steps * spec.dt_sec
    if str(response_rate_mode) == "filtered":
        response_rates = filtered_response_sum / response_steps / max(float(spec.rate_scale), 1.0e-6)
    else:
        response_rates = sampled_response_spikes / response_duration_s
    stats = {
        "spike_sum": spike_sum,
        "sampled_spike_sum": sampled_spike_sum,
        "response_spike_sum": response_spike_sum,
        "response_network_spike_sum": response_network_spike_sum,
        "event_sum": event_sum,
        "event_max": event_max,
        "event_overflow": event_overflow,
        "response_duration_s": response_duration_s,
    }
    return response_rates, stats


def make_host_activity_epoch_fn(
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    response_mask: np.ndarray,
    args: argparse.Namespace,
):
    """Simulate Allen V1 and return activity for host-side learning."""

    n = int(constants.num_neurons)
    batch_response_mask = jnp.asarray(response_mask, dtype=bool)
    num_virtual = int(spec.num_virtual_sources)
    virtual_source_base = int(constants.recurrent_max_delay) * n
    virtual_delay_rows = max(1, int(constants.virtual_max_delay) * max(num_virtual, 1))
    pos = jnp.arange(int(spec.max_events), dtype=jnp.int32)

    def dense_virtual_delay_arrivals(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, event_count: jnp.ndarray, batch_size: int) -> jnp.ndarray:
        source_row = event_row - jnp.asarray(virtual_source_base, dtype=jnp.int32)
        valid = (
            (pos < event_count)
            & (event_batch >= 0)
            & (event_row >= virtual_source_base)
            & (source_row >= 0)
            & (source_row < int(virtual_delay_rows))
        )
        safe_batch = jnp.maximum(event_batch, 0)
        safe_src = jnp.clip(source_row, 0, int(virtual_delay_rows) - 1)
        values = jnp.where(valid, jnp.minimum(event_value, 1.0), jnp.zeros_like(event_value))
        dense = jnp.zeros((int(batch_size), int(virtual_delay_rows)), dtype=jnp.float32)
        return jnp.clip(dense.at[safe_batch, safe_src].add(values), 0.0, 1.0)

    @jax.jit
    def host_activity_epoch(
        recurrent_weights: jnp.ndarray,
        virtual_weights: jnp.ndarray,
        batch: WindowBatch,
        lr_recurrent_scale: jnp.ndarray,
        lr_virtual_scale: jnp.ndarray,
    ):
        batch_size = int(batch.event_indices.shape[0])
        sampled_count = int(spec.sample_neuron_indices.shape[0])
        params = SynapseParams(weights=jnp.concatenate([recurrent_weights, virtual_weights], axis=0))
        state = initial_state(constants, batch_size, event_capacity=int(spec.max_events))
        state["rate_trace"] = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
        sampled_response_spikes0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
        filtered_response_sum0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
        response_spikes_by_neuron0 = jnp.zeros((batch_size, n), dtype=jnp.float32)
        virtual_response_spikes0 = jnp.zeros((batch_size, int(virtual_delay_rows)), dtype=jnp.float32)

        def scan_step(carry, step_idx):
            (
                state,
                sampled_response_spikes,
                filtered_response_sum,
                response_spikes_by_neuron,
                virtual_response_spikes,
                spike_sum,
                sampled_spike_sum,
                response_spike_sum,
                response_network_spike_sum,
                event_sum,
                event_max,
                event_overflow,
            ) = carry
            event_batch, event_row, event_value, event_count = build_step_events(state, batch, step_idx, constants, spec)
            virtual_delay_now = dense_virtual_delay_arrivals(event_batch, event_row, event_value, event_count, batch_size)
            updates, event_count_f = apply_event_updates(
                event_batch,
                event_row,
                event_value,
                event_count,
                params,
                spec,
                (batch_size, int(spec.csr_shape[1])),
            )
            syn_updates = updates.reshape((batch_size, constants.num_receptors, constants.num_neurons))
            state, spikes = glif_step(constants, state, syn_updates)
            write_slot = state["buffer_step"]
            state = dict(state)
            spike_batch, spike_row, spike_value, spike_count = build_events(spikes, max_events=int(spec.max_events))
            state["event_batch_ring"] = state["event_batch_ring"].at[write_slot].set(spike_batch)
            state["event_row_ring"] = state["event_row_ring"].at[write_slot].set(spike_row)
            state["event_value_ring"] = state["event_value_ring"].at[write_slot].set(spike_value)
            state["event_count_ring"] = state["event_count_ring"].at[write_slot].set(spike_count)
            state["buffer_step"] = (state["buffer_step"] + 1) % (constants.recurrent_max_delay + 1)

            sampled_spikes = spikes[:, spec.sample_neuron_indices]
            spike_rates = sampled_spikes / spec.dt_sec
            rate_trace = spec.rate_filter_alpha * state["rate_trace"] + (1.0 - spec.rate_filter_alpha) * spike_rates
            state["rate_trace"] = rate_trace
            active_f = batch_response_mask[step_idx].astype(jnp.float32)
            sampled_response_spikes = sampled_response_spikes + active_f * sampled_spikes
            filtered_response_sum = filtered_response_sum + active_f * rate_trace
            response_spikes_by_neuron = response_spikes_by_neuron + active_f * spikes
            virtual_response_spikes = virtual_response_spikes + active_f * virtual_delay_now
            spike_sum = spike_sum + jnp.sum(spikes)
            sampled_spike_sum = sampled_spike_sum + jnp.sum(sampled_spikes)
            response_spike_sum = response_spike_sum + active_f * jnp.sum(sampled_spikes)
            response_network_spike_sum = response_network_spike_sum + active_f * jnp.sum(spikes)
            event_sum = event_sum + event_count_f
            event_max = jnp.maximum(event_max, event_count_f)
            event_overflow = event_overflow + (event_count_f > float(spec.max_events)).astype(jnp.float32)
            return (
                state,
                sampled_response_spikes,
                filtered_response_sum,
                response_spikes_by_neuron,
                virtual_response_spikes,
                spike_sum,
                sampled_spike_sum,
                response_spike_sum,
                response_network_spike_sum,
                event_sum,
                event_max,
                event_overflow,
            ), None

        final, _ = jax.lax.scan(
            jax.checkpoint(scan_step),
            (
                state,
                sampled_response_spikes0,
                filtered_response_sum0,
                response_spikes_by_neuron0,
                virtual_response_spikes0,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            jnp.arange(int(spec.total_steps), dtype=jnp.int32),
        )
        (
            _,
            sampled_response_spikes,
            filtered_response_sum,
            response_spikes_by_neuron,
            virtual_response_spikes,
            spike_sum,
            sampled_spike_sum,
            response_spike_sum,
            response_network_spike_sum,
            event_sum,
            event_max,
            event_overflow,
        ) = final
        response_steps = jnp.maximum(jnp.sum(batch_response_mask.astype(jnp.float32)), 1.0)
        response_duration_s = response_steps * spec.dt_sec
        if str(args.response_rate_mode) == "filtered":
            response_rates = filtered_response_sum / response_steps / max(float(args.rate_scale), 1.0e-6)
        else:
            response_rates = sampled_response_spikes / response_duration_s
        duration_s = float(spec.total_steps) * float(spec.dt_sec)
        stats = {
            "response_rate_hz": response_spike_sum / (response_duration_s * float(max(1, sampled_count)) * float(max(1, batch_size))),
            "response_network_rate_hz": response_network_spike_sum / (response_duration_s * float(max(1, n)) * float(max(1, batch_size))),
            "sampled_rate_hz_total_window": sampled_spike_sum / (duration_s * float(max(1, sampled_count)) * float(max(1, batch_size))),
            "network_rate_hz_total_window": spike_sum / (duration_s * float(max(1, n)) * float(max(1, batch_size))),
            "event_mean": event_sum / jnp.maximum(float(spec.total_steps), 1.0),
            "event_max": event_max,
            "event_overflow": event_overflow,
            "mean_response_rate_hz": jnp.mean(response_rates),
            "valid_fraction_proxy": jnp.mean((response_rates > 0.1).astype(jnp.float32)),
            "rec_delta_abs_mean": jnp.asarray(0.0, dtype=jnp.float32),
            "virt_delta_abs_mean": jnp.asarray(0.0, dtype=jnp.float32),
            "rec_coactivity_mean": jnp.asarray(0.0, dtype=jnp.float32),
            "virt_coactivity_mean": jnp.asarray(0.0, dtype=jnp.float32),
        }
        activity = (response_spikes_by_neuron, virtual_response_spikes, response_duration_s)
        return recurrent_weights, virtual_weights, response_rates, stats, activity

    return host_activity_epoch


def make_predict_step(
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    response_mask: np.ndarray,
    args: argparse.Namespace,
):
    response_mask_j = jnp.asarray(response_mask, dtype=bool)

    @jax.jit
    def predict_step(params: Dict[str, jnp.ndarray], batch: WindowBatch, orientation_weight: jnp.ndarray, orientations_deg: jnp.ndarray):
        response_rates, sim_stats = simulate_response_rates_fixed(
            params["recurrent_weights"],
            params["virtual_weights"],
            constants,
            spec,
            batch,
            response_mask_j,
            response_rate_mode=str(args.response_rate_mode),
        )
        tuning, pref, osi, valid, op_terms = orientation_from_responses(response_rates, orientation_weight, orientations_deg)
        return response_rates, tuning, pref, osi, valid, op_terms, sim_stats, params["recurrent_weights"]

    return predict_step


def make_stdp_epoch_fn(
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    selection: PlasticSelection,
    rec_table: CsrEdgeTable,
    virt_table: VirtualEdgeTable,
    response_mask: np.ndarray,
    args: argparse.Namespace,
):
    n = int(constants.num_neurons)
    batch_response_mask = jnp.asarray(response_mask, dtype=bool)
    rec_idx = np.asarray(selection.recurrent_idx, dtype=np.int64)
    virt_idx = np.asarray(selection.virtual_idx, dtype=np.int64)
    rec_src = jnp.asarray(rec_table.source[rec_idx], dtype=jnp.int32)
    rec_tgt = jnp.asarray(rec_table.target[rec_idx], dtype=jnp.int32)
    rec_delay = jnp.asarray(rec_table.delay[rec_idx], dtype=jnp.int32)
    rec_sign = jnp.asarray(np.sign(rec_table.data[rec_idx]).astype(np.float32), dtype=jnp.float32)
    rec_wmax_factor = np.where(
        np.asarray(rec_table.is_added[rec_idx], dtype=bool),
        float(args.candidate_wmax_factor),
        float(args.stdp_wmax_factor),
    ).astype(np.float32, copy=False)
    rec_wmax = jnp.asarray(
        np.maximum(np.abs(rec_table.data[rec_idx]).astype(np.float32) * rec_wmax_factor, 1.0e-12),
        dtype=jnp.float32,
    )
    virt_src = jnp.asarray(virt_table.source[virt_idx], dtype=jnp.int32)
    virt_tgt = jnp.asarray(virt_table.target[virt_idx], dtype=jnp.int32)
    virt_delay = jnp.asarray(virt_table.delay[virt_idx], dtype=jnp.int32)
    virt_wmax_factor = np.where(
        np.asarray(virt_table.is_added[virt_idx], dtype=bool),
        float(args.candidate_wmax_factor),
        float(args.stdp_wmax_factor),
    ).astype(np.float32, copy=False)
    virt_wmax = jnp.asarray(
        np.maximum(np.abs(virt_table.data[virt_idx]).astype(np.float32) * virt_wmax_factor, 1.0e-12),
        dtype=jnp.float32,
    )
    trace_pre_decay = float(math.exp(-float(args.dt_ms) / max(float(args.stdp_tau_pre_ms), 1.0e-6)))
    trace_post_decay = float(math.exp(-float(args.dt_ms) / max(float(args.stdp_tau_post_ms), 1.0e-6)))
    stdp_lambda_recurrent = float(args.stdp_lambda_recurrent)
    stdp_lambda_virtual = float(args.stdp_lambda_virtual)
    stdp_a_plus = float(args.stdp_a_plus)
    stdp_alpha = float(args.stdp_alpha)
    stdp_mu_plus = float(args.stdp_mu_plus)
    stdp_mu_minus = float(args.stdp_mu_minus)
    learning_rule = str(args.learning_rule)
    coactivity_mode = str(args.coactivity_mode)
    host_coactivity_update = bool(args.host_coactivity_update)
    coactivity_rate_scale_hz = max(float(args.coactivity_rate_scale_hz), 1.0e-6)
    num_virtual = int(spec.num_virtual_sources)
    virtual_source_base = int(constants.recurrent_max_delay) * n
    virtual_delay_rows = max(1, int(constants.virtual_max_delay) * max(num_virtual, 1))
    virt_arrival_row = (virt_delay - 1) * max(num_virtual, 1) + virt_src
    pos = jnp.arange(int(spec.max_events), dtype=jnp.int32)

    def dense_virtual_delay_arrivals(event_batch: jnp.ndarray, event_row: jnp.ndarray, event_value: jnp.ndarray, event_count: jnp.ndarray, batch_size: int) -> jnp.ndarray:
        source_row = event_row - jnp.asarray(virtual_source_base, dtype=jnp.int32)
        valid = (
            (pos < event_count)
            & (event_batch >= 0)
            & (event_row >= virtual_source_base)
            & (source_row >= 0)
            & (source_row < int(virtual_delay_rows))
        )
        safe_batch = jnp.maximum(event_batch, 0)
        safe_src = jnp.clip(source_row, 0, int(virtual_delay_rows) - 1)
        values = jnp.where(valid, jnp.minimum(event_value, 1.0), jnp.zeros_like(event_value))
        dense = jnp.zeros((int(batch_size), int(virtual_delay_rows)), dtype=jnp.float32)
        return jnp.clip(dense.at[safe_batch, safe_src].add(values), 0.0, 1.0)

    @jax.jit
    def stdp_epoch(
        recurrent_weights: jnp.ndarray,
        virtual_weights: jnp.ndarray,
        batch: WindowBatch,
        lr_recurrent_scale: jnp.ndarray,
        lr_virtual_scale: jnp.ndarray,
    ):
        batch_size = int(batch.event_indices.shape[0])
        sampled_count = int(spec.sample_neuron_indices.shape[0])
        lr_rec = jnp.asarray(stdp_lambda_recurrent, dtype=jnp.float32) * jnp.asarray(lr_recurrent_scale, dtype=jnp.float32)
        lr_virt = jnp.asarray(stdp_lambda_virtual, dtype=jnp.float32) * jnp.asarray(lr_virtual_scale, dtype=jnp.float32)
        state = initial_state(constants, batch_size, event_capacity=int(spec.max_events))
        state["rate_trace"] = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
        spike_history0 = jnp.zeros((constants.recurrent_max_delay + 1, batch_size, n), dtype=jnp.float32)
        trace_rec_count = int(rec_idx.size) if learning_rule == "stdp" else 0
        trace_virt_count = int(virt_idx.size) if learning_rule == "stdp" else 0
        rec_pre_trace0 = jnp.zeros((batch_size, trace_rec_count), dtype=jnp.float32)
        post_trace0 = jnp.zeros((batch_size, n), dtype=jnp.float32)
        virtual_trace0 = jnp.zeros((batch_size, trace_virt_count), dtype=jnp.float32)
        sampled_response_spikes0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
        filtered_response_sum0 = jnp.zeros((batch_size, sampled_count), dtype=jnp.float32)
        response_spikes_by_neuron0 = jnp.zeros((batch_size, n), dtype=jnp.float32)
        virtual_response_spikes0 = jnp.zeros((batch_size, int(virtual_delay_rows)), dtype=jnp.float32)

        def scan_step(carry, step_idx):
            (
                state,
                spike_history,
                rec_pre_trace,
                post_trace,
                virtual_trace,
                recurrent_weights,
                virtual_weights,
                rec_update_abs_sum,
                virt_update_abs_sum,
                sampled_response_spikes,
                filtered_response_sum,
                response_spikes_by_neuron,
                virtual_response_spikes,
                spike_sum,
                sampled_spike_sum,
                response_spike_sum,
                response_network_spike_sum,
                event_sum,
                event_max,
                event_overflow,
            ) = carry
            rec_pre_trace = rec_pre_trace * jnp.asarray(trace_pre_decay, dtype=jnp.float32)
            post_trace = post_trace * jnp.asarray(trace_post_decay, dtype=jnp.float32)
            virtual_trace = virtual_trace * jnp.asarray(trace_pre_decay, dtype=jnp.float32)
            event_batch, event_row, event_value, event_count = build_step_events(state, batch, step_idx, constants, spec)
            virtual_delay_now = dense_virtual_delay_arrivals(event_batch, event_row, event_value, event_count, batch_size)

            if learning_rule == "stdp" and int(rec_idx.size) > 0:
                rec_slots = (state["buffer_step"] - rec_delay) % (constants.recurrent_max_delay + 1)
                pre_now = jnp.swapaxes(spike_history[rec_slots, :, rec_src], 0, 1)
                post_old = post_trace[:, rec_tgt]
                old_weight = recurrent_weights[rec_idx]
                sign = jnp.where(jnp.sign(old_weight) == 0.0, rec_sign, jnp.sign(old_weight))
                old_mag = jnp.clip(jnp.abs(old_weight), 0.0, rec_wmax)
                norm = jnp.clip(old_mag / rec_wmax, 0.0, 1.0)
                kminus = jnp.mean(pre_now * post_old, axis=0)
                depress = stdp_alpha * jnp.power(jnp.maximum(norm, 0.0), stdp_mu_minus) * kminus
                dep_mag = jnp.clip(old_mag - lr_rec * rec_wmax * depress, 0.0, rec_wmax)
                recurrent_weights = recurrent_weights.at[rec_idx].set(sign * dep_mag)
                rec_update_abs_sum = rec_update_abs_sum + jnp.mean(jnp.abs(dep_mag - old_mag))
            if learning_rule == "stdp" and int(virt_idx.size) > 0:
                v_pre_now = virtual_delay_now[:, virt_arrival_row]
                v_post_old = post_trace[:, virt_tgt]
                old_weight_v = virtual_weights[virt_idx]
                old_mag_v = jnp.clip(jnp.abs(old_weight_v), 0.0, virt_wmax)
                norm_v = jnp.clip(old_mag_v / virt_wmax, 0.0, 1.0)
                kminus_v = jnp.mean(v_pre_now * v_post_old, axis=0)
                depress_v = stdp_alpha * jnp.power(jnp.maximum(norm_v, 0.0), stdp_mu_minus) * kminus_v
                dep_mag_v = jnp.clip(old_mag_v - lr_virt * virt_wmax * depress_v, 0.0, virt_wmax)
                virtual_weights = virtual_weights.at[virt_idx].set(dep_mag_v)
                virt_update_abs_sum = virt_update_abs_sum + jnp.mean(jnp.abs(dep_mag_v - old_mag_v))

            params = SynapseParams(weights=jnp.concatenate([recurrent_weights, virtual_weights], axis=0))
            updates, event_count_f = apply_event_updates(
                event_batch,
                event_row,
                event_value,
                event_count,
                params,
                spec,
                (batch_size, int(spec.csr_shape[1])),
            )
            syn_updates = updates.reshape((batch_size, constants.num_receptors, constants.num_neurons))
            state, spikes = glif_step(constants, state, syn_updates)
            if learning_rule == "stdp" and int(rec_idx.size) > 0:
                post_now = spikes[:, rec_tgt]
                old_weight = recurrent_weights[rec_idx]
                sign = jnp.where(jnp.sign(old_weight) == 0.0, rec_sign, jnp.sign(old_weight))
                old_mag = jnp.clip(jnp.abs(old_weight), 0.0, rec_wmax)
                norm = jnp.clip(old_mag / rec_wmax, 0.0, 1.0)
                kplus = jnp.mean(rec_pre_trace * post_now, axis=0)
                facilitate = stdp_a_plus * jnp.power(jnp.maximum(1.0 - norm, 0.0), stdp_mu_plus) * kplus
                new_mag = jnp.clip(
                    old_mag + lr_rec * rec_wmax * facilitate,
                    0.0,
                    rec_wmax,
                )
                recurrent_weights = recurrent_weights.at[rec_idx].set(sign * new_mag)
                rec_update_abs_sum = rec_update_abs_sum + jnp.mean(jnp.abs(new_mag - old_mag))
                rec_pre_trace = rec_pre_trace + pre_now
            if learning_rule == "stdp" and int(virt_idx.size) > 0:
                v_post_now = spikes[:, virt_tgt]
                old_weight_v = virtual_weights[virt_idx]
                old_mag_v = jnp.clip(jnp.abs(old_weight_v), 0.0, virt_wmax)
                norm_v = jnp.clip(old_mag_v / virt_wmax, 0.0, 1.0)
                kplus_v = jnp.mean(virtual_trace * v_post_now, axis=0)
                facilitate_v = stdp_a_plus * jnp.power(jnp.maximum(1.0 - norm_v, 0.0), stdp_mu_plus) * kplus_v
                new_mag_v = jnp.clip(
                    old_mag_v + lr_virt * virt_wmax * facilitate_v,
                    0.0,
                    virt_wmax,
                )
                virtual_weights = virtual_weights.at[virt_idx].set(new_mag_v)
                virt_update_abs_sum = virt_update_abs_sum + jnp.mean(jnp.abs(new_mag_v - old_mag_v))
                virtual_trace = virtual_trace + v_pre_now

            post_trace = post_trace + spikes
            write_slot = state["buffer_step"]
            state = dict(state)
            spike_batch, spike_row, spike_value, spike_count = build_events(spikes, max_events=int(spec.max_events))
            state["event_batch_ring"] = state["event_batch_ring"].at[write_slot].set(spike_batch)
            state["event_row_ring"] = state["event_row_ring"].at[write_slot].set(spike_row)
            state["event_value_ring"] = state["event_value_ring"].at[write_slot].set(spike_value)
            state["event_count_ring"] = state["event_count_ring"].at[write_slot].set(spike_count)
            spike_history = spike_history.at[write_slot].set(spikes)
            state["buffer_step"] = (state["buffer_step"] + 1) % (constants.recurrent_max_delay + 1)

            sampled_spikes = spikes[:, spec.sample_neuron_indices]
            spike_rates = sampled_spikes / spec.dt_sec
            rate_trace = spec.rate_filter_alpha * state["rate_trace"] + (1.0 - spec.rate_filter_alpha) * spike_rates
            state["rate_trace"] = rate_trace
            active_f = batch_response_mask[step_idx].astype(jnp.float32)
            sampled_response_spikes = sampled_response_spikes + active_f * sampled_spikes
            filtered_response_sum = filtered_response_sum + active_f * rate_trace
            response_spikes_by_neuron = response_spikes_by_neuron + active_f * spikes
            virtual_response_spikes = virtual_response_spikes + active_f * virtual_delay_now
            spike_sum = spike_sum + jnp.sum(spikes)
            sampled_spike_sum = sampled_spike_sum + jnp.sum(sampled_spikes)
            response_spike_sum = response_spike_sum + active_f * jnp.sum(sampled_spikes)
            response_network_spike_sum = response_network_spike_sum + active_f * jnp.sum(spikes)
            event_sum = event_sum + event_count_f
            event_max = jnp.maximum(event_max, event_count_f)
            event_overflow = event_overflow + (event_count_f > float(spec.max_events)).astype(jnp.float32)
            return (
                state,
                spike_history,
                rec_pre_trace,
                post_trace,
                virtual_trace,
                recurrent_weights,
                virtual_weights,
                rec_update_abs_sum,
                virt_update_abs_sum,
                sampled_response_spikes,
                filtered_response_sum,
                response_spikes_by_neuron,
                virtual_response_spikes,
                spike_sum,
                sampled_spike_sum,
                response_spike_sum,
                response_network_spike_sum,
                event_sum,
                event_max,
                event_overflow,
            ), None

        final, _ = jax.lax.scan(
            scan_step,
            (
                state,
                spike_history0,
                rec_pre_trace0,
                post_trace0,
                virtual_trace0,
                recurrent_weights,
                virtual_weights,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                sampled_response_spikes0,
                filtered_response_sum0,
                response_spikes_by_neuron0,
                virtual_response_spikes0,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            jnp.arange(int(spec.total_steps), dtype=jnp.int32),
        )
        (
            _,
            _,
            _,
            _,
            _,
            recurrent_weights,
            virtual_weights,
            rec_update_abs_sum,
            virt_update_abs_sum,
            sampled_response_spikes,
            filtered_response_sum,
            response_spikes_by_neuron,
            virtual_response_spikes,
            spike_sum,
            sampled_spike_sum,
            response_spike_sum,
            response_network_spike_sum,
            event_sum,
            event_max,
            event_overflow,
        ) = final
        response_steps = jnp.maximum(jnp.sum(batch_response_mask.astype(jnp.float32)), 1.0)
        response_duration_s = response_steps * spec.dt_sec
        rec_coactivity_mean = jnp.asarray(0.0, dtype=jnp.float32)
        virt_coactivity_mean = jnp.asarray(0.0, dtype=jnp.float32)
        if learning_rule == "coactivity" and not host_coactivity_update:
            neuron_rate = jnp.clip(
                response_spikes_by_neuron / response_duration_s / jnp.asarray(coactivity_rate_scale_hz, dtype=jnp.float32),
                0.0,
                4.0,
            )
            if int(rec_idx.size) > 0:
                pre_rate = neuron_rate[:, rec_src]
                post_rate = neuron_rate[:, rec_tgt]
                if coactivity_mode == "covariance":
                    pre_rate = pre_rate - jnp.mean(pre_rate, axis=0, keepdims=True)
                    post_rate = post_rate - jnp.mean(post_rate, axis=0, keepdims=True)
                coactivity = jnp.mean(pre_rate * post_rate, axis=0)
                old_weight = recurrent_weights[rec_idx]
                sign = jnp.where(jnp.sign(old_weight) == 0.0, rec_sign, jnp.sign(old_weight))
                old_mag = jnp.clip(jnp.abs(old_weight), 0.0, rec_wmax)
                norm = jnp.clip(old_mag / rec_wmax, 0.0, 1.0)
                facilitate = stdp_a_plus * jnp.power(jnp.maximum(1.0 - norm, 0.0), stdp_mu_plus) * jnp.maximum(coactivity, 0.0)
                depress = stdp_alpha * jnp.power(jnp.maximum(norm, 0.0), stdp_mu_minus) * jnp.maximum(-coactivity, 0.0)
                new_mag = jnp.clip(
                    old_mag + lr_rec * rec_wmax * (facilitate - depress),
                    0.0,
                    rec_wmax,
                )
                recurrent_weights = recurrent_weights.at[rec_idx].set(sign * new_mag)
                rec_update_abs_sum = rec_update_abs_sum + jnp.mean(jnp.abs(new_mag - old_mag))
                rec_coactivity_mean = jnp.mean(coactivity)
            if int(virt_idx.size) > 0:
                virtual_rate = jnp.clip(
                    virtual_response_spikes / response_duration_s / jnp.asarray(coactivity_rate_scale_hz, dtype=jnp.float32),
                    0.0,
                    4.0,
                )
                pre_rate_v = virtual_rate[:, virt_arrival_row]
                post_rate_v = neuron_rate[:, virt_tgt]
                if coactivity_mode == "covariance":
                    pre_rate_v = pre_rate_v - jnp.mean(pre_rate_v, axis=0, keepdims=True)
                    post_rate_v = post_rate_v - jnp.mean(post_rate_v, axis=0, keepdims=True)
                coactivity_v = jnp.mean(pre_rate_v * post_rate_v, axis=0)
                old_weight_v = virtual_weights[virt_idx]
                old_mag_v = jnp.clip(jnp.abs(old_weight_v), 0.0, virt_wmax)
                norm_v = jnp.clip(old_mag_v / virt_wmax, 0.0, 1.0)
                facilitate_v = stdp_a_plus * jnp.power(jnp.maximum(1.0 - norm_v, 0.0), stdp_mu_plus) * jnp.maximum(coactivity_v, 0.0)
                depress_v = stdp_alpha * jnp.power(jnp.maximum(norm_v, 0.0), stdp_mu_minus) * jnp.maximum(-coactivity_v, 0.0)
                new_mag_v = jnp.clip(
                    old_mag_v + lr_virt * virt_wmax * (facilitate_v - depress_v),
                    0.0,
                    virt_wmax,
                )
                virtual_weights = virtual_weights.at[virt_idx].set(new_mag_v)
                virt_update_abs_sum = virt_update_abs_sum + jnp.mean(jnp.abs(new_mag_v - old_mag_v))
                virt_coactivity_mean = jnp.mean(coactivity_v)
        if str(args.response_rate_mode) == "filtered":
            response_rates = filtered_response_sum / response_steps / max(float(args.rate_scale), 1.0e-6)
        else:
            response_rates = sampled_response_spikes / response_duration_s
        duration_s = float(spec.total_steps) * float(spec.dt_sec)
        stats = {
            "response_rate_hz": response_spike_sum / (response_duration_s * float(max(1, sampled_count)) * float(max(1, batch_size))),
            "response_network_rate_hz": response_network_spike_sum / (response_duration_s * float(max(1, n)) * float(max(1, batch_size))),
            "sampled_rate_hz_total_window": sampled_spike_sum / (duration_s * float(max(1, sampled_count)) * float(max(1, batch_size))),
            "network_rate_hz_total_window": spike_sum / (duration_s * float(max(1, n)) * float(max(1, batch_size))),
            "event_mean": event_sum / jnp.maximum(float(spec.total_steps), 1.0),
            "event_max": event_max,
            "event_overflow": event_overflow,
            "mean_response_rate_hz": jnp.mean(response_rates),
            "valid_fraction_proxy": jnp.mean((response_rates > 0.1).astype(jnp.float32)),
            "rec_delta_abs_mean": rec_update_abs_sum / jnp.maximum(float(spec.total_steps), 1.0),
            "virt_delta_abs_mean": virt_update_abs_sum / jnp.maximum(float(spec.total_steps), 1.0),
            "rec_coactivity_mean": rec_coactivity_mean,
            "virt_coactivity_mean": virt_coactivity_mean,
        }
        activity = (response_spikes_by_neuron, virtual_response_spikes, response_duration_s)
        return recurrent_weights, virtual_weights, response_rates, stats, activity

    return stdp_epoch


def apply_host_coactivity_update(
    rec_weights: np.ndarray,
    virt_weights: np.ndarray,
    rec_table: CsrEdgeTable,
    virt_table: VirtualEdgeTable,
    selection: PlasticSelection,
    constants: glif3.GlifConstants,
    spec: glif3.SimulationSpec,
    activity: Tuple[Any, Any, Any],
    args: argparse.Namespace,
    lr_recurrent_scale: float = 1.0,
    lr_virtual_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    response_spikes_by_neuron, virtual_response_spikes, response_duration_s = activity
    neuron_spikes = np.asarray(jax.device_get(response_spikes_by_neuron), dtype=np.float32)
    virtual_spikes = np.asarray(jax.device_get(virtual_response_spikes), dtype=np.float32)
    duration = max(float(np.asarray(jax.device_get(response_duration_s))), 1.0e-6)
    scale_hz = max(float(args.coactivity_rate_scale_hz), 1.0e-6)
    neuron_rate = np.clip(neuron_spikes / duration / scale_hz, 0.0, 4.0).astype(np.float32, copy=False)
    virtual_rate = np.clip(virtual_spikes / duration / scale_hz, 0.0, 4.0).astype(np.float32, copy=False)
    block_size = max(1, int(args.host_update_block_size))
    mode = str(args.coactivity_mode)

    rec_idx = np.asarray(selection.recurrent_idx, dtype=np.int64)
    virt_idx = np.asarray(selection.virtual_idx, dtype=np.int64)
    rec_delta_sum = 0.0
    virt_delta_sum = 0.0
    rec_coact_sum = 0.0
    virt_coact_sum = 0.0

    rec_out = np.asarray(rec_weights, dtype=np.float32).copy()
    virt_out = np.asarray(virt_weights, dtype=np.float32).copy()
    lr_rec = float(args.stdp_lambda_recurrent) * float(lr_recurrent_scale)
    lr_virt = float(args.stdp_lambda_virtual) * float(lr_virtual_scale)

    if rec_idx.size:
        for start in range(0, int(rec_idx.size), block_size):
            local = rec_idx[start : start + block_size]
            pre = neuron_rate[:, rec_table.source[local]]
            post = neuron_rate[:, rec_table.target[local]]
            if mode == "covariance":
                pre = pre - np.mean(pre, axis=0, keepdims=True)
                post = post - np.mean(post, axis=0, keepdims=True)
            coact = np.mean(pre * post, axis=0).astype(np.float32, copy=False)
            old = rec_out[local].astype(np.float32, copy=False)
            sign = np.sign(old).astype(np.float32, copy=False)
            base_sign = np.sign(rec_table.data[local]).astype(np.float32, copy=False)
            sign = np.where(sign == 0.0, base_sign, sign)
            wmax_factor = np.where(
                np.asarray(rec_table.is_added[local], dtype=bool),
                float(args.candidate_wmax_factor),
                float(args.stdp_wmax_factor),
            ).astype(np.float32, copy=False)
            wmax = np.maximum(np.abs(rec_table.data[local]).astype(np.float32) * wmax_factor, 1.0e-12)
            old_mag = np.clip(np.abs(old), 0.0, wmax)
            norm = np.clip(old_mag / wmax, 0.0, 1.0)
            facilitate = float(args.stdp_a_plus) * np.power(np.maximum(1.0 - norm, 0.0), float(args.stdp_mu_plus)) * np.maximum(coact, 0.0)
            depress = float(args.stdp_alpha) * np.power(np.maximum(norm, 0.0), float(args.stdp_mu_minus)) * np.maximum(-coact, 0.0)
            new_mag = np.clip(old_mag + lr_rec * wmax * (facilitate - depress), 0.0, wmax)
            rec_out[local] = sign * new_mag
            rec_delta_sum += float(np.sum(np.abs(new_mag - old_mag), dtype=np.float64))
            rec_coact_sum += float(np.sum(coact, dtype=np.float64))

    if virt_idx.size:
        num_virtual = max(1, int(spec.num_virtual_sources))
        arrival_row = (virt_table.delay[virt_idx].astype(np.int64) - 1) * int(num_virtual) + virt_table.source[virt_idx].astype(np.int64)
        for start in range(0, int(virt_idx.size), block_size):
            pos = slice(start, min(start + block_size, int(virt_idx.size)))
            local = virt_idx[pos]
            pre_v = virtual_rate[:, arrival_row[pos]]
            post_v = neuron_rate[:, virt_table.target[local]]
            if mode == "covariance":
                pre_v = pre_v - np.mean(pre_v, axis=0, keepdims=True)
                post_v = post_v - np.mean(post_v, axis=0, keepdims=True)
            coact_v = np.mean(pre_v * post_v, axis=0).astype(np.float32, copy=False)
            old_v = virt_out[local].astype(np.float32, copy=False)
            wmax_factor_v = np.where(
                np.asarray(virt_table.is_added[local], dtype=bool),
                float(args.candidate_wmax_factor),
                float(args.stdp_wmax_factor),
            ).astype(np.float32, copy=False)
            wmax_v = np.maximum(np.abs(virt_table.data[local]).astype(np.float32) * wmax_factor_v, 1.0e-12)
            old_mag_v = np.clip(np.abs(old_v), 0.0, wmax_v)
            norm_v = np.clip(old_mag_v / wmax_v, 0.0, 1.0)
            facilitate_v = float(args.stdp_a_plus) * np.power(np.maximum(1.0 - norm_v, 0.0), float(args.stdp_mu_plus)) * np.maximum(coact_v, 0.0)
            depress_v = float(args.stdp_alpha) * np.power(np.maximum(norm_v, 0.0), float(args.stdp_mu_minus)) * np.maximum(-coact_v, 0.0)
            new_mag_v = np.clip(old_mag_v + lr_virt * wmax_v * (facilitate_v - depress_v), 0.0, wmax_v)
            virt_out[local] = new_mag_v
            virt_delta_sum += float(np.sum(np.abs(new_mag_v - old_mag_v), dtype=np.float64))
            virt_coact_sum += float(np.sum(coact_v, dtype=np.float64))

    return rec_out, virt_out, {
        "rec_delta_abs_mean": rec_delta_sum / max(float(rec_idx.size), 1.0),
        "virt_delta_abs_mean": virt_delta_sum / max(float(virt_idx.size), 1.0),
        "rec_coactivity_mean": rec_coact_sum / max(float(rec_idx.size), 1.0),
        "virt_coactivity_mean": virt_coact_sum / max(float(virt_idx.size), 1.0),
    }


def merge_eval_sim_stats(
    stats_by_chunk: Sequence[Mapping[str, Any]],
    batches: Optional[Sequence[TrialBatchData]] = None,
    trial_counts_override: Optional[Sequence[int]] = None,
    total_steps_override: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    rows = [terms_to_float(stats) for stats in stats_by_chunk]
    if not rows:
        return {}
    if trial_counts_override is not None:
        trial_counts = np.asarray([max(1, int(count)) for count in trial_counts_override], dtype=np.float64)
    elif batches is not None:
        trial_counts = np.asarray([max(1, int(batch.trials.shape[0])) for batch in batches], dtype=np.float64)
    else:
        trial_counts = np.ones((len(rows),), dtype=np.float64)
    if trial_counts.shape[0] != len(rows):
        trial_counts = np.ones((len(rows),), dtype=np.float64)
    if total_steps_override is not None:
        total_steps = float(sum(max(1, int(steps)) for steps in total_steps_override))
    elif batches is not None:
        total_steps = float(sum(max(1, int(batch.total_steps)) for batch in batches))
    else:
        total_steps = float(len(rows))
    out: Dict[str, float] = {
        "chunk_count": float(len(rows)),
        "event_sum": float(sum(float(row.get("event_sum", 0.0)) for row in rows)),
        "event_max": float(max(float(row.get("event_max", 0.0)) for row in rows)),
        "event_overflow": float(sum(float(row.get("event_overflow", 0.0)) for row in rows)),
    }
    out["event_mean"] = out["event_sum"] / max(total_steps, 1.0)
    for key in (
        "response_rate_hz",
        "response_network_rate_hz",
        "sampled_rate_hz_total_window",
        "network_rate_hz_total_window",
        "mean_response_rate_hz",
        "valid_fraction_proxy",
    ):
        values = np.asarray([float(row.get(key, np.nan)) for row in rows], dtype=np.float64)
        finite = np.isfinite(values)
        if np.any(finite):
            out[key] = float(np.average(values[finite], weights=trial_counts[finite]))
    for key in ("spike_sum", "sampled_spike_sum", "response_spike_sum", "response_network_spike_sum"):
        if any(key in row for row in rows):
            out[key] = float(sum(float(row.get(key, 0.0)) for row in rows))
    return out


def center_orientation_subset(rows: pd.DataFrame, *, margin_um: float, min_neurons: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    margin = max(float(margin_um), 0.0)
    min_count = max(1, int(min_neurons))
    if margin <= 0.0 or rows.empty:
        return rows.iloc[0:0].copy(), {
            "enabled": False,
            "margin_um": float(margin),
            "min_neurons": int(min_count),
            "n_neurons": 0,
            "valid": False,
        }
    x = rows["x"].to_numpy(np.float32)
    z = rows["z"].to_numpy(np.float32)
    mask = (
        (x >= np.float32(float(np.min(x)) + margin))
        & (x <= np.float32(float(np.max(x)) - margin))
        & (z >= np.float32(float(np.min(z)) + margin))
        & (z <= np.float32(float(np.max(z)) - margin))
    )
    subset = rows.loc[mask].reset_index(drop=True).copy()
    return subset, {
        "enabled": True,
        "margin_um": float(margin),
        "min_neurons": int(min_count),
        "n_neurons": int(subset.shape[0]),
        "valid": bool(subset.shape[0] >= min_count),
    }


def orientation_eval_center_metrics(
    rows: pd.DataFrame,
    *,
    grid_size: int,
    smooth_sigma: float,
    pinwheel_sigmas: Optional[Sequence[float]],
    margin_um: float,
    min_neurons: int,
) -> Dict[str, Any]:
    center_rows, meta = center_orientation_subset(rows, margin_um=float(margin_um), min_neurons=int(min_neurons))
    out: Dict[str, Any] = dict(meta)
    if not bool(meta.get("valid", False)):
        return out
    valid_np = center_rows["valid_response"].to_numpy(bool) if "valid_response" in center_rows.columns else np.ones((center_rows.shape[0],), dtype=bool)
    valid_osi = center_rows.loc[valid_np, "osi"].to_numpy(np.float32)
    x_grid, z_grid, phase, field_meta = interpolate_orientation_field(center_rows, grid_size=int(grid_size), smooth_sigma=float(smooth_sigma))
    pinwheel = pinwheel_metrics(phase, float(field_meta["area_mm2"]))
    multiscale_pinwheel = []
    for sigma in pinwheel_sigmas or []:
        _sx_grid, _sz_grid, sphase, smeta = interpolate_orientation_field(center_rows, grid_size=int(grid_size), smooth_sigma=float(sigma))
        smetrics = pinwheel_metrics(sphase, float(smeta["area_mm2"]))
        multiscale_pinwheel.append(
            {
                "smooth_sigma": float(sigma),
                "pinwheel_count": int(smetrics["pinwheel_count"]),
                "pinwheel_density_per_mm2": float(smetrics["pinwheel_density_per_mm2"]),
                "positive_pinwheels": int(smetrics["positive_pinwheels"]),
                "negative_pinwheels": int(smetrics["negative_pinwheels"]),
                "mean_abs_charge": float(smetrics["mean_abs_charge"]),
            }
        )
    out.update(
        {
            "valid_neurons": int(np.count_nonzero(valid_np)),
            "valid_fraction": float(np.mean(valid_np)) if valid_np.size else float("nan"),
            "mean_osi": float(np.mean(valid_osi)) if valid_osi.size else float("nan"),
            "median_osi": float(np.median(valid_osi)) if valid_osi.size else float("nan"),
            "mean_response_rate_hz": float(center_rows["mean_response_rate_hz"].mean()) if "mean_response_rate_hz" in center_rows.columns else float("nan"),
            "local_homogeneity_150um": local_orientation_homogeneity(center_rows, radius_um=150.0),
            "interpolation": field_meta,
            **pinwheel,
            "pinwheel_multiscale": multiscale_pinwheel,
        }
    )
    return out


def run_orientation_eval_fixed(
    *,
    condition_dir: Path,
    label: str,
    predict_step,
    params: Dict[str, Any],
    trial_data: TrialBatchData,
    eval_batches: Optional[Sequence[TrialBatchData]] = None,
    coords_df: pd.DataFrame,
    sample_indices: np.ndarray,
    grid_size: int,
    smooth_sigma: float,
    pinwheel_sigmas: Optional[Sequence[float]] = None,
    center_margin_um: float = 0.0,
    center_min_neurons: int = 256,
) -> Tuple[Dict[str, Any], np.ndarray]:
    batches: Sequence[TrialBatchData] = eval_batches if eval_batches is not None else [trial_data]
    response_chunks: List[np.ndarray] = []
    stats_by_chunk: List[Mapping[str, Any]] = []
    batch_trial_counts: List[int] = []
    batch_total_steps: List[int] = []
    final_recurrent = params["recurrent_weights"]
    for batch_i in range(len(batches)):
        batch_data = batches[batch_i]
        response_rates, _tuning, _pref, _osi, _valid, _op_terms, sim_stats, final_recurrent = predict_step(
            params,
            batch_data.batch,
            jnp.asarray(batch_data.orientation_weight, dtype=jnp.float32),
            jnp.asarray(batch_data.orientations_deg, dtype=jnp.float32),
        )
        response_chunks.append(np.asarray(jax.device_get(response_rates), dtype=np.float32))
        stats_by_chunk.append(sim_stats)
        batch_trial_counts.append(int(batch_data.trials.shape[0]))
        batch_total_steps.append(int(batch_data.total_steps))
    response_rates_np = np.concatenate(response_chunks, axis=0).astype(np.float32, copy=False)
    if response_rates_np.shape[0] != int(trial_data.orientation_weight.shape[1]):
        raise ValueError(
            f"Merged eval responses ({response_rates_np.shape[0]}) do not match orientation design "
            f"({trial_data.orientation_weight.shape[1]} trials)"
        )
    tuning, pref, osi, valid, op_terms = orientation_from_responses(
        jnp.asarray(response_rates_np, dtype=jnp.float32),
        jnp.asarray(trial_data.orientation_weight, dtype=jnp.float32),
        jnp.asarray(trial_data.orientations_deg, dtype=jnp.float32),
    )
    tuning_np = np.asarray(jax.device_get(tuning), dtype=np.float32)
    pref_np = np.asarray(jax.device_get(pref), dtype=np.float32)
    osi_np = np.asarray(jax.device_get(osi), dtype=np.float32)
    valid_np = np.asarray(jax.device_get(valid), dtype=np.float32) > 0.5
    rows = coords_df.iloc[np.asarray(sample_indices, dtype=np.int32)].reset_index(drop=True).copy()
    rows["sample_index"] = np.asarray(sample_indices, dtype=np.int32)
    rows["pref_orientation_deg"] = pref_np
    rows["osi"] = np.where(valid_np, osi_np, 0.0)
    rows["valid_response"] = valid_np
    rows["mean_response_rate_hz"] = response_rates_np.mean(axis=0)
    rows["peak_orientation_deg"] = trial_data.orientations_deg[np.argmax(tuning_np, axis=0)]
    rows.to_csv(condition_dir / f"orientation_{label}_response_derived.csv", index=False)
    np.savez_compressed(
        condition_dir / f"orientation_{label}_responses.npz",
        response_rates_hz=response_rates_np,
        tuning_hz=tuning_np,
        pref_orientation_deg=pref_np,
        osi=osi_np,
        valid_response=valid_np.astype(np.bool_),
        orientations_deg=trial_data.orientations_deg.astype(np.float32, copy=False),
        trial_indices=trial_data.trial_indices.astype(np.int32, copy=False),
        eval_chunk_count=np.asarray(len(batches), dtype=np.int32),
        eval_chunk_trial_counts=np.asarray(batch_trial_counts, dtype=np.int32),
    )
    x_grid, z_grid, phase, field_meta = interpolate_orientation_field(rows, grid_size=int(grid_size), smooth_sigma=float(smooth_sigma))
    np.savez_compressed(
        condition_dir / f"orientation_{label}_interpolated_field.npz",
        x_grid=x_grid,
        z_grid=z_grid,
        phase=phase,
        orientation_deg=(0.5 * np.rad2deg(phase) + 180.0) % 180.0,
    )
    plot_orientation_map(rows, condition_dir / f"orientation_{label}_map.png", f"{condition_dir.name} {label}")
    plot_interpolated_orientation_field(x_grid, z_grid, phase, condition_dir / f"orientation_{label}_interpolated_field.png", f"{condition_dir.name} {label}")
    terms = terms_to_float(op_terms)
    pinwheel = pinwheel_metrics(phase, float(field_meta["area_mm2"]))
    multiscale_pinwheel = []
    for sigma in pinwheel_sigmas or []:
        sx_grid, sz_grid, sphase, smeta = interpolate_orientation_field(rows, grid_size=int(grid_size), smooth_sigma=float(sigma))
        smetrics = pinwheel_metrics(sphase, float(smeta["area_mm2"]))
        multiscale_pinwheel.append(
            {
                "smooth_sigma": float(sigma),
                "pinwheel_count": int(smetrics["pinwheel_count"]),
                "pinwheel_density_per_mm2": float(smetrics["pinwheel_density_per_mm2"]),
                "positive_pinwheels": int(smetrics["positive_pinwheels"]),
                "negative_pinwheels": int(smetrics["negative_pinwheels"]),
                "mean_abs_charge": float(smetrics["mean_abs_charge"]),
            }
        )
    if multiscale_pinwheel:
        pd.DataFrame(multiscale_pinwheel).to_csv(condition_dir / f"orientation_{label}_pinwheel_multiscale.csv", index=False)
    valid_osi = osi_np[valid_np]
    final_recurrent_np = np.asarray(jax.device_get(final_recurrent), dtype=np.float32)
    summary = {
        "label": str(label),
        "n_neurons": int(rows.shape[0]),
        "valid_neurons": int(np.count_nonzero(valid_np)),
        "valid_fraction": float(np.mean(valid_np)),
        "mean_osi": float(np.mean(valid_osi)) if valid_osi.size else float("nan"),
        "median_osi": float(np.median(valid_osi)) if valid_osi.size else float("nan"),
        "mean_response_rate_hz": float(np.mean(response_rates_np)),
        "median_response_rate_hz": float(np.median(response_rates_np)),
        "silent_fraction": float(np.mean(response_rates_np < 0.1)),
        "local_homogeneity_150um": local_orientation_homogeneity(rows, radius_um=150.0),
        "interpolation": field_meta,
        **pinwheel,
        "pinwheel_multiscale": multiscale_pinwheel,
        "center_eval": orientation_eval_center_metrics(
            rows,
            grid_size=int(grid_size),
            smooth_sigma=float(smooth_sigma),
            pinwheel_sigmas=pinwheel_sigmas,
            margin_um=float(center_margin_um),
            min_neurons=int(center_min_neurons),
        ),
        "loss_terms": terms,
        "sim_stats": merge_eval_sim_stats(
            stats_by_chunk,
            trial_counts_override=batch_trial_counts,
            total_steps_override=batch_total_steps,
        ),
        "eval_chunk_count": int(len(batches)),
        "eval_chunk_trial_counts": batch_trial_counts,
    }
    return summary, final_recurrent_np


def orientation_change_metrics(before_csv: Path, after_csv: Path) -> Dict[str, Any]:
    before = pd.read_csv(before_csv)
    after = pd.read_csv(after_csv)
    merged = before[
        ["sample_index", "pref_orientation_deg", "osi", "valid_response", "mean_response_rate_hz"]
    ].merge(
        after[["sample_index", "pref_orientation_deg", "osi", "valid_response", "mean_response_rate_hz"]],
        on="sample_index",
        suffixes=("_before", "_after"),
    )
    valid = merged["valid_response_before"].astype(bool).to_numpy() & merged["valid_response_after"].astype(bool).to_numpy()
    pref_before = merged["pref_orientation_deg_before"].to_numpy(np.float32)
    pref_after = merged["pref_orientation_deg_after"].to_numpy(np.float32)
    delta = np.abs(((pref_after - pref_before + 90.0) % 180.0) - 90.0).astype(np.float32)
    valid_delta = delta[valid]
    osi_delta = (
        merged["osi_after"].to_numpy(np.float32) - merged["osi_before"].to_numpy(np.float32)
    )
    rate_delta = (
        merged["mean_response_rate_hz_after"].to_numpy(np.float32)
        - merged["mean_response_rate_hz_before"].to_numpy(np.float32)
    )
    return {
        "matched_neurons": int(merged.shape[0]),
        "valid_both_neurons": int(np.count_nonzero(valid)),
        "valid_both_fraction": float(np.mean(valid)) if merged.shape[0] else 0.0,
        "mean_pref_delta_deg": float(np.mean(valid_delta)) if valid_delta.size else float("nan"),
        "median_pref_delta_deg": float(np.median(valid_delta)) if valid_delta.size else float("nan"),
        "p90_pref_delta_deg": float(np.percentile(valid_delta, 90.0)) if valid_delta.size else float("nan"),
        "fraction_pref_delta_gt_15deg": float(np.mean(valid_delta > 15.0)) if valid_delta.size else float("nan"),
        "fraction_pref_delta_gt_30deg": float(np.mean(valid_delta > 30.0)) if valid_delta.size else float("nan"),
        "mean_osi_delta": float(np.mean(osi_delta)) if osi_delta.size else float("nan"),
        "mean_response_rate_delta_hz": float(np.mean(rate_delta)) if rate_delta.size else float("nan"),
    }


def plastic_weight_change_stats(
    rec_initial: np.ndarray,
    rec_final: np.ndarray,
    rec_idx: np.ndarray,
    virt_initial: np.ndarray,
    virt_final: np.ndarray,
    virt_idx: np.ndarray,
    *,
    eps: float = 1.0e-7,
) -> Dict[str, Any]:
    def one(initial: np.ndarray, final: np.ndarray, idx: np.ndarray) -> Dict[str, Any]:
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return {"selected_edges": 0, "changed_fraction": 0.0}
        base = np.asarray(initial[idx], dtype=np.float32)
        trained = np.asarray(final[idx], dtype=np.float32)
        delta = np.abs(trained - base).astype(np.float32, copy=False)
        rel = delta / np.maximum(np.abs(base), np.float32(1.0e-12))
        return {
            "selected_edges": int(idx.size),
            "changed_fraction": float(np.mean(delta > float(eps))),
            "mean_abs_delta": float(np.mean(delta)),
            "median_abs_delta": float(np.median(delta)),
            "p95_abs_delta": float(np.percentile(delta, 95.0)),
            "p99_abs_delta": float(np.percentile(delta, 99.0)),
            "max_abs_delta": float(np.max(delta)),
            "mean_relative_abs_delta": float(np.mean(rel)),
            "median_relative_abs_delta": float(np.median(rel)),
            "p95_relative_abs_delta": float(np.percentile(rel, 95.0)),
        }

    rec_stats = one(rec_initial, rec_final, rec_idx)
    virt_stats = one(virt_initial, virt_final, virt_idx)
    rec_i = np.asarray(rec_idx, dtype=np.int64)
    virt_i = np.asarray(virt_idx, dtype=np.int64)
    if rec_i.size:
        rec_base = np.asarray(rec_initial[rec_i], dtype=np.float32)
        rec_trained = np.asarray(rec_final[rec_i], dtype=np.float32)
        base_sign = np.sign(rec_base)
        opposite = ((base_sign > 0.0) & (rec_trained < -float(eps))) | ((base_sign < 0.0) & (rec_trained > float(eps)))
        rec_stats["sign_violations"] = int(np.count_nonzero(opposite))
        rec_stats["zeroed_weights"] = int(np.count_nonzero(np.abs(rec_trained) <= float(eps)))
    if virt_i.size:
        virt_stats["negative_weights"] = int(np.count_nonzero(virt_final[virt_i] < -float(eps)))
        virt_stats["zeroed_weights"] = int(np.count_nonzero(np.abs(virt_final[virt_i]) <= float(eps)))
    return {"recurrent": rec_stats, "virtual": virt_stats}


def plot_stdp_training_curves(history: pd.DataFrame, path: Path) -> None:
    metrics = [
        "response_rate_hz",
        "response_network_rate_hz",
        "mean_response_rate_hz",
        "valid_fraction_proxy",
        "homeostatic_rate_mean_hz",
        "homeostatic_rec_e_factor_mean",
        "homeostatic_rec_i_factor_mean",
        "homeostatic_virtual_factor_mean",
        "organization_schedule_progress",
        "organization_op_cell_fraction",
        "organization_op_valid_cell_fraction",
        "organization_op_cell_conf_mean",
        "organization_op_ema_effective",
        "organization_blocks_active_fraction",
        "organization_block_confidence_mean",
        "organization_boundary_weight_mean",
        "organization_boundary_weight_min",
        "organization_boundary_full_weight_fraction",
        "organization_smooth_blocks_active_fraction",
        "organization_smooth_confidence_mean",
        "organization_filtered_blocks_active_fraction",
        "organization_filtered_confidence_mean",
        "organization_raw_op_norm_mean",
        "organization_smooth_op_norm_mean",
        "organization_filtered_op_norm_mean",
        "organization_similarity_mean",
        "organization_local_e_field_source_code",
        "organization_remote_i_field_source_code",
        "organization_competition_granularity_code",
        "organization_local_e_factor_mean",
        "organization_remote_i_factor_mean",
        "organization_local_e_step_mean",
        "organization_remote_i_step_mean",
        "organization_local_e_centered_abs_mean",
        "organization_remote_i_centered_abs_mean",
        "organization_target_competition_normalize_enabled",
        "organization_competition_stratify_receptor_enabled",
        "organization_competition_distance_bin_um",
        "organization_competition_distance_bins",
        "organization_field_local_sigma_blocks_effective",
        "organization_field_broad_sigma_blocks_effective",
        "organization_smooth_field_sigma_blocks_effective",
        "organization_local_e_radius_um_effective",
        "organization_remote_i_outer_um_effective",
        "organization_local_e_norm_denom_mean",
        "organization_remote_i_norm_denom_mean",
        "organization_local_e_potentiated_fraction",
        "organization_local_e_depressed_fraction",
        "organization_remote_i_potentiated_fraction",
        "organization_remote_i_depressed_fraction",
        "organization_local_e_edges",
        "organization_remote_i_edges",
        "organization_local_e_target_count",
        "organization_remote_i_target_count",
        "rec_delta_abs_mean",
        "virt_delta_abs_mean",
        "plastic_recurrent_wire_cost",
        "plastic_recurrent_wire_over",
        "plastic_recurrent_added_inh_annulus_abs_weight",
        "plastic_recurrent_added_inh_annulus_wire_cost",
        "plastic_virtual_wire_cost",
        "plastic_virtual_wire_over",
    ]
    cols = 4
    rows = int(math.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.0 * rows), constrained_layout=True)
    flat = np.asarray(axes).reshape(-1)
    for ax, metric in zip(flat, metrics):
        if metric in history.columns:
            ax.plot(history["step"], history[metric], linewidth=1.2)
        ax.set_title(metric)
        ax.grid(alpha=0.25)
    for ax in flat[len(metrics) :]:
        ax.axis("off")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def write_training_history_incremental(history_rows: Sequence[Mapping[str, float]], trained_dir: Path) -> pd.DataFrame:
    history = pd.DataFrame(list(history_rows))
    path = Path(trained_dir) / "training_curve.csv"
    tmp_path = path.with_name(path.name + ".tmp")
    history.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)
    return history


def cleanup_stale_run_outputs(out_dir: Path) -> None:
    """Remove result artifacts while preserving input caches."""
    out_dir = Path(out_dir)
    stale_subdirs = (
        "allen_untrained",
        "dale_lissom_stdp_train",
    )
    stale_files = (
        "config.json",
        "condition_comparison.csv",
        "condition_comparison.png",
        "condition_op_map_comparison.png",
        "README.md",
        "trial_split.json",
        "plastic_selection.json",
        "plastic_virtual_lgn_rf_distances.npz",
        "lissom_candidate_edges.json",
        "lissom_candidate_virtual_rf_distances.npz",
        "graph_only_summary.json",
        "sampled_l23e_readout.npz",
        "selected_node_coords.csv",
        "v1_patch_visual_coords.npz",
    )
    for name in stale_subdirs:
        path = out_dir / name
        if path.exists():
            if not path.is_dir():
                path.unlink()
            else:
                shutil.rmtree(path)
            log(f"Removed stale result directory: {path}")
    for name in stale_files:
        path = out_dir / name
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
                log(f"Removed stale result directory: {path}")
            else:
                path.unlink()
                log(f"Removed stale result file: {path}")


def _organization_op_degrees(real: np.ndarray, imag: np.ndarray) -> np.ndarray:
    phase = np.arctan2(np.asarray(imag, dtype=np.float32), np.asarray(real, dtype=np.float32))
    return ((0.5 * np.rad2deg(phase) + 180.0) % 180.0).astype(np.float32, copy=False)


def write_epoch_organization_snapshot(
    epoch_dir: Path,
    epoch_completed: int,
    org_state: Optional[OrganizationState],
    epoch_summary: Optional[Mapping[str, float]] = None,
) -> Optional[Path]:
    if org_state is None:
        return None
    epoch_dir = Path(epoch_dir)
    epoch_dir.mkdir(parents=True, exist_ok=True)
    grid_nx = int(org_state.grid_nx)
    grid_nz = int(org_state.grid_nz)
    block_count = int(org_state.block_count)
    if grid_nx <= 0 or grid_nz <= 0 or grid_nx * grid_nz != block_count:
        return None
    shape = (grid_nz, grid_nx)
    fields = (
        ("raw", org_state.op_real, org_state.op_imag, org_state.confidence),
        ("smooth", org_state.smooth_op_real, org_state.smooth_op_imag, org_state.smooth_confidence),
        ("filtered", org_state.filtered_op_real, org_state.filtered_op_imag, org_state.filtered_confidence),
    )
    op_payload: Dict[str, np.ndarray] = {}
    stats_payload: Dict[str, Any] = {
        "epoch_completed": int(epoch_completed),
        "organization_updates": int(org_state.updates),
        "grid_nx": int(grid_nx),
        "grid_nz": int(grid_nz),
        "block_count": int(block_count),
    }
    if epoch_summary is not None:
        stats_payload["epoch_summary"] = {
            str(k): float(v) for k, v in epoch_summary.items() if isinstance(v, (int, float, np.integer, np.floating))
        }
    op_cmap = plt.cm.hsv.copy()
    op_cmap.set_bad(color=(0.12, 0.12, 0.12, 1.0))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), constrained_layout=True)
    for col, (name, real, imag, conf) in enumerate(fields):
        real_arr = np.asarray(real, dtype=np.float32).reshape(shape)
        imag_arr = np.asarray(imag, dtype=np.float32).reshape(shape)
        conf_arr = np.asarray(conf, dtype=np.float32).reshape(shape)
        norm_arr = np.sqrt(np.square(real_arr) + np.square(imag_arr)).astype(np.float32, copy=False)
        op_arr = _organization_op_degrees(real_arr, imag_arr).reshape(shape)
        finite_conf = conf_arr[np.isfinite(conf_arr)]
        positive_conf = finite_conf[finite_conf > 0.0]
        if positive_conf.size:
            conf_floor = max(float(np.nanpercentile(positive_conf, 15.0)), 1.0e-6)
        else:
            conf_floor = 1.0e-6
        conf_vmax = max(1.0, float(np.nanmax(finite_conf))) if finite_conf.size else 1.0
        shown_op = np.where(conf_arr >= np.float32(conf_floor), op_arr, np.nan)
        axes[0, col].imshow(shown_op, origin="lower", vmin=0.0, vmax=180.0, cmap=op_cmap, interpolation="nearest")
        axes[0, col].set_title(f"{name} OP")
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        im_conf = axes[1, col].imshow(conf_arr, origin="lower", vmin=0.0, vmax=conf_vmax, cmap="viridis", interpolation="nearest")
        axes[1, col].set_title(f"{name} confidence")
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        op_payload[f"{name}_op_deg"] = op_arr.astype(np.float32, copy=False)
        op_payload[f"{name}_real"] = real_arr.astype(np.float32, copy=False)
        op_payload[f"{name}_imag"] = imag_arr.astype(np.float32, copy=False)
        op_payload[f"{name}_confidence"] = conf_arr.astype(np.float32, copy=False)
        op_payload[f"{name}_norm"] = norm_arr.astype(np.float32, copy=False)
        stats_payload[f"{name}_confidence_mean"] = float(np.nanmean(conf_arr))
        stats_payload[f"{name}_norm_mean"] = float(np.nanmean(norm_arr))
        stats_payload[f"{name}_active_fraction"] = float(np.mean(conf_arr >= np.float32(conf_floor)))
    fig.suptitle(f"Organization OP slow variable epoch {int(epoch_completed):03d}")
    fig.colorbar(im_conf, ax=axes[1, :], shrink=0.72, label="confidence")
    png_path = epoch_dir / f"epoch_{int(epoch_completed):03d}_organization_op.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    npz_path = epoch_dir / f"epoch_{int(epoch_completed):03d}_organization_op.npz"
    tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
    with tmp_npz.open("wb") as handle:
        np.savez_compressed(
            handle,
            epoch_completed=np.asarray(int(epoch_completed), dtype=np.int32),
            organization_updates=np.asarray(int(org_state.updates), dtype=np.int32),
            block_cell_counts=np.asarray(org_state.block_cell_counts, dtype=np.int32).reshape(shape),
            op_block_cell_counts=np.asarray(org_state.op_block_cell_counts, dtype=np.int32).reshape(shape),
            block_boundary_weight=np.asarray(org_state.block_boundary_weight, dtype=np.float32).reshape(shape),
            **op_payload,
        )
    os.replace(tmp_npz, npz_path)
    atomic_write_text(
        epoch_dir / f"epoch_{int(epoch_completed):03d}_organization_op.json",
        json.dumps(stats_payload, indent=2, ensure_ascii=False, default=json_default) + "\n",
    )
    return png_path


def organization_state_npz_payload(org_state: Optional[OrganizationState]) -> Dict[str, np.ndarray]:
    if org_state is None:
        return {"organization_enabled": np.asarray(False, dtype=np.bool_)}
    return {
        "organization_enabled": np.asarray(True, dtype=np.bool_),
        "organization_block_by_neuron": np.asarray(org_state.block_by_neuron, dtype=np.int32),
        "organization_block_count": np.asarray(int(org_state.block_count), dtype=np.int32),
        "organization_grid_nx": np.asarray(int(org_state.grid_nx), dtype=np.int32),
        "organization_grid_nz": np.asarray(int(org_state.grid_nz), dtype=np.int32),
        "organization_block_cell_counts": np.asarray(org_state.block_cell_counts, dtype=np.int32),
        "organization_op_cell_mask": np.asarray(org_state.op_cell_mask, dtype=np.bool_),
        "organization_op_block_cell_counts": np.asarray(org_state.op_block_cell_counts, dtype=np.int32),
        "organization_op_real": np.asarray(org_state.op_real, dtype=np.float32),
        "organization_op_imag": np.asarray(org_state.op_imag, dtype=np.float32),
        "organization_smooth_op_real": np.asarray(org_state.smooth_op_real, dtype=np.float32),
        "organization_smooth_op_imag": np.asarray(org_state.smooth_op_imag, dtype=np.float32),
        "organization_smooth_confidence": np.asarray(org_state.smooth_confidence, dtype=np.float32),
        "organization_filtered_op_real": np.asarray(org_state.filtered_op_real, dtype=np.float32),
        "organization_filtered_op_imag": np.asarray(org_state.filtered_op_imag, dtype=np.float32),
        "organization_filtered_confidence": np.asarray(org_state.filtered_confidence, dtype=np.float32),
        "organization_confidence": np.asarray(org_state.confidence, dtype=np.float32),
        "organization_block_boundary_weight": np.asarray(org_state.block_boundary_weight, dtype=np.float32),
        "organization_updates": np.asarray(int(org_state.updates), dtype=np.int32),
    }


def _npz_first(data: Mapping[str, np.ndarray], *names: str) -> Optional[np.ndarray]:
    for name in names:
        if name in data:
            return np.asarray(data[name])
    return None


def load_initial_weight_checkpoint(
    path: Path,
    *,
    rec_table: CsrEdgeTable,
    virt_table: CsrEdgeTable,
    sample_indices: np.ndarray,
    selected_node_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"--init-checkpoint does not exist: {path}")
    with np.load(path) as data:
        rec = _npz_first(data, "recurrent_weights", "recurrent_final_weights")
        virt = _npz_first(data, "virtual_weights", "virtual_final_weights")
        if rec is None or virt is None:
            raise ValueError(f"--init-checkpoint lacks recurrent/virtual weight arrays: {path}")
        rec = np.asarray(rec, dtype=np.float32).reshape(-1)
        virt = np.asarray(virt, dtype=np.float32).reshape(-1)
        if rec.shape[0] != int(rec_table.data.size):
            raise ValueError(f"recurrent weight count mismatch: checkpoint={rec.shape[0]} current={rec_table.data.size}")
        if virt.shape[0] != int(virt_table.data.size):
            raise ValueError(f"virtual weight count mismatch: checkpoint={virt.shape[0]} current={virt_table.data.size}")

        checks = [
            ("recurrent_source", rec_table.source),
            ("recurrent_target", rec_table.target),
            ("recurrent_receptor", rec_table.receptor),
            ("recurrent_is_added", rec_table.is_added.astype(np.bool_)),
            ("virtual_source", virt_table.source),
            ("virtual_target", virt_table.target),
            ("virtual_is_added", virt_table.is_added.astype(np.bool_)),
            ("sample_indices", np.asarray(sample_indices, dtype=np.int32)),
            ("selected_node_ids", np.asarray(selected_node_ids, dtype=np.int64)),
        ]
        for key, current in checks:
            if key not in data:
                continue
            saved = np.asarray(data[key])
            current = np.asarray(current)
            if saved.shape != current.shape or not np.array_equal(saved, current):
                raise ValueError(f"checkpoint graph mismatch for {key}: {path}")
        if "virtual_id" in data and hasattr(virt_table, "virtual_id"):
            saved = np.asarray(data["virtual_id"])
            current = np.asarray(virt_table.virtual_id)
            if saved.shape != current.shape or not np.array_equal(saved, current):
                raise ValueError(f"checkpoint graph mismatch for virtual_id: {path}")
        epoch_completed = _npz_first(data, "epoch_completed")
        meta = {
            "path": str(path),
            "recurrent_weights": int(rec.shape[0]),
            "virtual_weights": int(virt.shape[0]),
            "epoch_completed": int(epoch_completed.reshape(())) if epoch_completed is not None and epoch_completed.size else None,
        }
    return rec, np.maximum(virt, 0.0).astype(np.float32, copy=False), meta


def default_init_organization_state_path(init_checkpoint: Optional[Path], init_state: Optional[Path]) -> Optional[Path]:
    if init_state is not None:
        return Path(init_state).expanduser().resolve()
    if init_checkpoint is None:
        return None
    checkpoint = Path(init_checkpoint).expanduser().resolve()
    if checkpoint.name == "checkpoint_final.npz":
        sibling = checkpoint.with_name("organization_state_final.npz")
        if sibling.exists():
            return sibling
    return None


def load_initial_organization_state(path: Path, template: OrganizationState) -> OrganizationState:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"--init-organization-state does not exist: {path}")
    with np.load(path) as data:
        grid_nx_arr = _npz_first(data, "grid_nx", "organization_grid_nx")
        grid_nz_arr = _npz_first(data, "grid_nz", "organization_grid_nz")
        block_count_arr = _npz_first(data, "block_count", "organization_block_count")
        grid_nx = int(grid_nx_arr.reshape(())) if grid_nx_arr is not None else int(template.grid_nx)
        grid_nz = int(grid_nz_arr.reshape(())) if grid_nz_arr is not None else int(template.grid_nz)
        block_count = int(block_count_arr.reshape(())) if block_count_arr is not None else int(grid_nx * grid_nz)
        if grid_nx != int(template.grid_nx) or grid_nz != int(template.grid_nz) or block_count != int(template.block_count):
            raise ValueError(
                f"organization grid mismatch: checkpoint=({grid_nx},{grid_nz},{block_count}) "
                f"current=({template.grid_nx},{template.grid_nz},{template.block_count})"
            )
        updates_arr = _npz_first(data, "updates", "organization_updates")

        def arr(*names: str, fallback: np.ndarray) -> np.ndarray:
            value = _npz_first(data, *names)
            if value is None:
                return np.asarray(fallback).copy()
            value = np.asarray(value, dtype=np.asarray(fallback).dtype).reshape(np.asarray(fallback).shape)
            return value.copy()

        return OrganizationState(
            block_by_neuron=np.asarray(template.block_by_neuron, dtype=np.int32).copy(),
            block_count=int(template.block_count),
            grid_nx=int(template.grid_nx),
            grid_nz=int(template.grid_nz),
            block_cell_counts=np.asarray(template.block_cell_counts, dtype=np.int32).copy(),
            op_cell_mask=np.asarray(template.op_cell_mask, dtype=np.bool_).copy(),
            op_block_cell_counts=np.asarray(template.op_block_cell_counts, dtype=np.int32).copy(),
            op_real=arr("op_real", "organization_op_real", fallback=template.op_real),
            op_imag=arr("op_imag", "organization_op_imag", fallback=template.op_imag),
            smooth_op_real=arr("smooth_op_real", "organization_smooth_op_real", fallback=template.smooth_op_real),
            smooth_op_imag=arr("smooth_op_imag", "organization_smooth_op_imag", fallback=template.smooth_op_imag),
            smooth_confidence=arr("smooth_confidence", "organization_smooth_confidence", fallback=template.smooth_confidence),
            filtered_op_real=arr("filtered_op_real", "organization_filtered_op_real", fallback=template.filtered_op_real),
            filtered_op_imag=arr("filtered_op_imag", "organization_filtered_op_imag", fallback=template.filtered_op_imag),
            filtered_confidence=arr("filtered_confidence", "organization_filtered_confidence", fallback=template.filtered_confidence),
            confidence=arr("confidence", "organization_confidence", fallback=template.confidence),
            block_boundary_weight=np.asarray(template.block_boundary_weight, dtype=np.float32).copy(),
            updates=int(updates_arr.reshape(())) if updates_arr is not None and updates_arr.size else int(template.updates),
        )


def write_epoch_checkpoint(
    *,
    trained_dir: Path,
    epoch_completed: int,
    next_global_step: int,
    elapsed_sec: float,
    rec_weights: np.ndarray,
    virt_weights: np.ndarray,
    rec_idx: np.ndarray,
    virt_idx: np.ndarray,
    sample_indices: np.ndarray,
    selected_node_ids: np.ndarray,
    org_state: Optional[OrganizationState],
) -> Path:
    path = Path(trained_dir) / f"checkpoint_epoch_{int(epoch_completed):03d}.npz"
    tmp_path = path.with_name(path.name + ".tmp")
    payload: Dict[str, np.ndarray] = {
        "epoch_completed": np.asarray(int(epoch_completed), dtype=np.int32),
        "next_global_step": np.asarray(int(next_global_step), dtype=np.int64),
        "elapsed_sec": np.asarray(float(elapsed_sec), dtype=np.float64),
        "recurrent_weights": np.asarray(rec_weights, dtype=np.float32),
        "virtual_weights": np.asarray(virt_weights, dtype=np.float32),
        "recurrent_plastic_idx": np.asarray(rec_idx, dtype=np.int32),
        "virtual_plastic_idx": np.asarray(virt_idx, dtype=np.int32),
        "sample_indices": np.asarray(sample_indices, dtype=np.int32),
        "selected_node_ids": np.asarray(selected_node_ids, dtype=np.int64),
    }
    payload.update(organization_state_npz_payload(org_state))
    with tmp_path.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(tmp_path, path)
    atomic_write_text(
        Path(trained_dir) / "latest_checkpoint.json",
        json.dumps(
            {
                "epoch_completed": int(epoch_completed),
                "next_global_step": int(next_global_step),
                "elapsed_sec": float(elapsed_sec),
                "checkpoint": str(path),
            },
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )
        + "\n",
    )
    return path


def write_run_summary(
    out_dir: Path,
    summaries: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    train_input_summary: Dict[str, Any],
    eval_input_summary: Dict[str, Any],
    train_data: TrialBatchData,
    eval_data: TrialBatchData,
    selection: PlasticSelection,
) -> None:
    rows = []
    for summary in summaries:
        orient = summary.get("orientation_eval", {}) or {}
        center_orient = orient.get("center_eval", {}) if isinstance(orient, Mapping) else {}
        wiring = summary.get("wiring_final", {}) or {}
        rows.append(
            {
                "condition": summary.get("condition"),
                "trained": bool(summary.get("trained", False)),
                "mean_osi_final": orient.get("mean_osi", float("nan")),
                "h150_final": orient.get("local_homogeneity_150um", float("nan")),
                "pinwheel_count_final": orient.get("pinwheel_count", float("nan")),
                "pinwheel_density_final": orient.get("pinwheel_density_per_mm2", float("nan")),
                "response_rate_hz_final": orient.get("mean_response_rate_hz", float("nan")),
                "center_n_neurons": center_orient.get("n_neurons", float("nan")) if isinstance(center_orient, Mapping) else float("nan"),
                "center_h150_final": center_orient.get("local_homogeneity_150um", float("nan")) if isinstance(center_orient, Mapping) else float("nan"),
                "center_pinwheel_count_final": center_orient.get("pinwheel_count", float("nan")) if isinstance(center_orient, Mapping) else float("nan"),
                "center_pinwheel_density_final": center_orient.get("pinwheel_density_per_mm2", float("nan")) if isinstance(center_orient, Mapping) else float("nan"),
                "weighted_mean_distance_um": wiring.get("weighted_mean_distance_um", float("nan")),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "condition_comparison.csv", index=False)
    plot_condition_comparison(out_dir, rows)
    try:
        comparison_table = df.to_markdown(index=False)
    except Exception:
        comparison_table = df.to_csv(index=False)
    readme = [
        "# Allen-V1 Dale-LISSOM STDP",
        "",
        "This run keeps ENACTOME Allen-V1 GLIF dynamics unchanged and applies unsupervised plasticity to the selected recurrent and virtual/LGN edge set.",
        "Dale signs are hard fixed by presynaptic cell type. Plastic weights use NEST stdp_synapse-style Wmax/lambda/alpha/mu weight dependence or host-side response-window coactivity updates, then are projected after each training chunk onto per-target/per-receptor weight and wiring-length budgets.",
        "",
        "## Conditions",
        "",
        comparison_table,
        "",
        "## Plasticity",
        "",
        f"- Recurrent plastic edges: {int(selection.recurrent_idx.size)}",
        f"- Virtual/LGN plastic edges: {int(selection.virtual_idx.size)}",
        f"- Plastic scope: `{args.plastic_scope}`",
        f"- Recurrent selection mode: `{args.recurrent_selection_mode}`",
        f"- Recurrent cap preserves source E/I ratio: {bool(args.recurrent_cap_preserve_source_class_ratio)}",
        f"- Virtual selection mode: `{args.virtual_selection_mode}`",
        f"- Injected LISSOM candidate edges: {bool(args.inject_lissom_candidate_edges)}",
        f"- Plastic added-only: {bool(args.plastic_added_only)}",
        f"- Candidate recurrent E/I fan-in: {int(args.candidate_recurrent_fan_in if args.candidate_recurrent_fan_in_e is None else args.candidate_recurrent_fan_in_e)}/{int(args.candidate_recurrent_fan_in_i)}",
        f"- Candidate virtual fan-in: {int(args.candidate_virtual_fan_in)}",
        f"- Candidate init scales: {float(args.candidate_recurrent_init_scale):.3g}/{float(args.candidate_virtual_init_scale):.3g}",
        f"- Candidate recurrent input-budget fraction: {float(args.candidate_recurrent_input_budget_fraction):.3g}",
        f"- Candidate recurrent delay mode: `{args.candidate_delay_mode}`",
        f"- Candidate recurrent Allen prior: `{args.candidate_recurrent_prior_mode}` power={float(args.candidate_recurrent_prior_power):.3g} bin={float(args.candidate_recurrent_prior_bin_um):.1f}um",
        f"- Candidate recurrent selection distance powers E/I: {float(args.candidate_recurrent_distance_power_e):.3g}/{float(args.candidate_recurrent_distance_power_i):.3g}",
        f"- Candidate inhibitory annulus inner/outer/fraction/query_k: {float(args.candidate_inh_annulus_inner_um):.1f}/{float(args.candidate_inh_annulus_outer_um):.1f}/{float(args.candidate_inh_annulus_fraction):.3g}/{int(args.candidate_inh_annulus_query_k)}",
        f"- Candidate duplicate policy: `{args.candidate_recurrent_duplicate_policy}`",
        f"- Candidate Wmax/budget factors: {float(args.candidate_wmax_factor):.3g}/{float(args.candidate_budget_factor):.3g}",
        f"- Learning rule: `{args.learning_rule}`",
        f"- Coactivity mode: `{args.coactivity_mode}`",
        f"- Coactivity rate scale: {float(args.coactivity_rate_scale_hz):.3g} Hz",
        f"- STDP lambda recurrent/virtual: {float(args.stdp_lambda_recurrent):.3g}/{float(args.stdp_lambda_virtual):.3g}",
        f"- STDP alpha/mu_plus/mu_minus: {float(args.stdp_alpha):.3g}/{float(args.stdp_mu_plus):.3g}/{float(args.stdp_mu_minus):.3g}",
        f"- Homeostatic projection: {bool(args.homeostatic_projection)} target={float(args.homeostatic_target_rate_hz):.3g}Hz strengths E/I/LGN={float(args.homeostatic_strength_e):.3g}/{float(args.homeostatic_strength_i):.3g}/{float(args.homeostatic_strength_virtual):.3g} max_step={float(args.homeostatic_max_step_scale):.3g}",
        f"- Projection split added inhibitory annulus: {bool(args.projection_split_added_inh_annulus)} inner/outer={float(args.projection_added_inh_annulus_inner_um):.1f}/{float(args.projection_added_inh_annulus_outer_um):.1f}um budget factors W/Wire={float(args.projection_added_inh_annulus_weight_budget_factor):.3g}/{float(args.projection_added_inh_annulus_wire_budget_factor):.3g}",
        f"- OP organization update: {bool(args.organization_update)} interval={int(args.organization_update_interval)} block={float(args.organization_block_um):.1f}um ema={float(args.organization_op_ema):.3g} min_conf={float(args.organization_min_confidence):.3g} boundary_taper={float(args.organization_boundary_taper_um):.1f}um",
        f"- OP organization field filter: `{args.organization_field_filter}` local_sigma_blocks={float(args.organization_field_local_sigma_blocks):.3g} broad_sigma_blocks={float(args.organization_field_broad_sigma_blocks):.3g} broad_strength={float(args.organization_field_broad_strength):.3g} contrast_gain={float(args.organization_field_contrast_gain):.3g} min_conf={float(args.organization_field_min_confidence):.3g} min_filtered_norm={float(args.organization_field_min_filtered_norm):.3g}",
        f"- OP organization smooth field: sigma_blocks={float(args.organization_smooth_field_sigma_blocks):.3g} min_conf={float(args.organization_smooth_field_min_confidence):.3g} min_norm={float(args.organization_smooth_field_min_norm):.3g}",
        f"- OP organization field sources: local_E=`{args.organization_local_e_field_source}` remote_I=`{args.organization_remote_i_field_source}`",
        f"- OP organization local E: radius={float(args.organization_local_e_radius_um):.1f}um sigma={float(args.organization_local_e_sigma_um):.1f}um strength={float(args.organization_local_e_strength):.3g} sim_thr={float(args.organization_local_e_sim_threshold):.3g}",
        f"- OP organization remote I: annulus={float(args.organization_remote_i_inner_um):.1f}-{float(args.organization_remote_i_outer_um):.1f}um sigma={float(args.organization_remote_i_sigma_um):.1f}um strength={float(args.organization_remote_i_strength):.3g} dissim_thr={float(args.organization_remote_i_dissim_threshold):.3g} max_step={float(args.organization_max_step_scale):.3g}",
        f"- OP organization target competition: {bool(args.organization_target_competition)} granularity={args.organization_competition_granularity} min_edges={int(args.organization_target_competition_min_edges)} normalize={args.organization_target_competition_normalize} std_floor={float(args.organization_target_competition_std_floor):.3g} clip={float(args.organization_target_competition_drive_clip):.3g}",
        f"- OP evaluation center metrics: margin={float(args.op_eval_center_margin_um):.1f}um min_neurons={int(args.op_eval_center_min_neurons)}",
        f"- Developmental schedule: `{args.developmental_schedule}`",
        f"- Developmental LR factor start/final: {float(args.developmental_lr_start_factor):.3g}/{float(args.developmental_lr_final_factor):.3g}",
        f"- Developmental recurrent weight budget start/final: {float(args.developmental_recurrent_weight_budget_start_factor):.3g}/{float(args.developmental_recurrent_weight_budget_final_factor):.3g}",
        f"- Developmental recurrent wire budget start/final: {float(args.developmental_recurrent_wire_budget_start_factor):.3g}/{float(args.developmental_recurrent_wire_budget_final_factor):.3g}",
        f"- Developmental virtual weight budget start/final: {float(args.developmental_virtual_weight_budget_start_factor):.3g}/{float(args.developmental_virtual_weight_budget_final_factor):.3g}",
        f"- Developmental virtual wire budget start/final: {float(args.developmental_virtual_wire_budget_start_factor):.3g}/{float(args.developmental_virtual_wire_budget_final_factor):.3g}",
        f"- Train batch cache size: {int(args.train_batch_cache_size)}",
        f"- Eval batch cache size: {int(args.eval_batch_cache_size)}",
        f"- Recurrent max plastic distance: {float(args.plastic_max_distance_um):.1f} um",
        f"- Local E/I radii: {float(args.local_exc_radius_um):.1f}/{float(args.local_inh_radius_um):.1f} um",
        f"- Retinotopic LGN radius/sigma: {float(args.retinotopic_radius_px):.1f}/{float(args.retinotopic_sigma_px):.1f} px",
        f"- Weight budget factor: {float(args.weight_budget_factor):.3g}",
        f"- Wire budget factor: {float(args.wire_budget_factor):.3g}",
        f"- Virtual/LGN wire budget factor: {float(args.virtual_wire_budget_factor):.3g}",
        "",
        "## Training Stimulus",
        "",
        f"- Stimulus type: `{args.train_stimulus}`",
        f"- Training trials: {int(train_data.trials.shape[0])}",
        f"- Shuffle train trials: {bool(args.shuffle_train_trials)}",
        f"- Eval trials: {int(eval_data.trials.shape[0])}",
        f"- Eval batch trials: {int(args.eval_batch_trials)}",
        f"- Train trial window: {float(train_data.window_duration_ms):.1f} ms",
        f"- Eval trial window: {float(eval_data.window_duration_ms):.1f} ms",
        "",
        "## Train Input Summary",
        "",
        "```json",
        json.dumps(train_input_summary, indent=2, ensure_ascii=False, default=json_default),
        "```",
        "",
        "## Eval Input Summary",
        "",
        "```json",
        json.dumps(eval_input_summary, indent=2, ensure_ascii=False, default=json_default),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def main(args=None) -> None:
    if args is None:
        args = parse_args()
    run_name = args.run_name or time.strftime("run16_dale_lissom_stdp_%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root).expanduser().resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_run_outputs(out_dir)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    log(f"Output directory: {out_dir}")
    log(f"JAX backend: {_JAX_BACKEND_AT_IMPORT} devices={_JAX_DEVICES_AT_IMPORT}")

    processed_cache = local_processed_cache_path(Path(args.processed_cache), Path(args.local_cache_copy_dir) if args.local_cache_copy_dir is not None else None)
    log(f"Building ENACTOME Allen-V1 bundle from {processed_cache}")
    from enactome.inputs import build_bundle

    bundle = build_bundle(processed_cache, Path(args.model_config).expanduser().resolve())
    constants = glif3.compute_glif_constants(bundle.processed_data, dt_ms=float(args.dt_ms))
    log("Loading cortical coordinates")
    coords_df = load_selected_node_coords(
        Path(args.model_config).expanduser().resolve(),
        np.asarray(bundle.selected_node_ids),
        cache_path=out_dir / "selected_node_coords.csv",
    )
    coords_xz = coords_df[["x", "z"]].to_numpy(np.float32)
    full_l23e = select_l23e_indices(bundle)
    sample_indices = subsample_spread(
        full_l23e,
        coords_df.iloc[full_l23e][["x", "z"]].to_numpy(np.float32),
        max_count=int(args.max_l23e_readout),
        seed=int(args.l23e_readout_seed),
        mode=str(args.l23e_readout_mode),
    )
    np.savez_compressed(
        out_dir / "sampled_l23e_readout.npz",
        sample_indices=np.asarray(sample_indices, dtype=np.int32),
        selected_node_ids=np.asarray(bundle.selected_node_ids, dtype=np.int64),
        sample_coords=coords_df.iloc[sample_indices][["x", "z"]].to_numpy(np.float32),
        full_l23e_count=np.asarray(int(full_l23e.size), dtype=np.int32),
    )
    log(f"Sampled L2/3E readout: {sample_indices.size}/{full_l23e.size}")

    log("Building recurrent and virtual CSR specs")
    recurrent_csr, virtual_csr = build_recurrent_virtual_csrs(bundle)
    rec_table = csr_to_edge_table(recurrent_csr, int(constants.num_neurons), coords_xz, is_added=False)
    virt_table = virtual_csr_to_edge_table(virtual_csr, bundle, int(constants.num_neurons))
    log(f"Base graph: recurrent_edges={rec_table.data.size} virtual_edges={virt_table.data.size}")

    lgn_rf = None
    if str(args.virtual_selection_mode) == "retinotopic" or bool(args.inject_lissom_candidate_edges):
        log("Loading LGN RF coordinates for retinotopic virtual-edge selection")
        lgn_rf = load_lgn_rf_coords(Path(args.model_config).expanduser().resolve())
        visual_coords = v1_patch_visual_coords(coords_xz, width=float(args.width), height=float(args.height))
        np.savez_compressed(
            out_dir / "v1_patch_visual_coords.npz",
            selected_node_ids=np.asarray(bundle.selected_node_ids, dtype=np.int64),
            visual_x=visual_coords[:, 0],
            visual_y=visual_coords[:, 1],
            cortical_x=coords_xz[:, 0],
            cortical_z=coords_xz[:, 1],
        )

    candidate_meta: Dict[str, Any] = {}
    if bool(args.inject_lissom_candidate_edges):
        if lgn_rf is None:
            raise ValueError("candidate edge injection requires LGN RF coordinates")
        log("Injecting weak LISSOM candidate edges under cortical/RF radius constraints")
        added_rec, added_rec_meta = build_lissom_recurrent_candidate_edges(rec_table, bundle, coords_xz, args)
        added_virt, added_virt_dist, added_virt_meta = build_lissom_virtual_candidate_edges(virt_table, bundle, coords_xz, args, lgn_rf)
        rec_table = sort_recurrent_edge_table(append_recurrent_edges(rec_table, added_rec))
        virt_table = sort_virtual_edge_table(append_virtual_edges(virt_table, added_virt))
        recurrent_csr = recurrent_edge_table_to_csr(rec_table)
        virtual_csr = virtual_edge_table_to_csr(virt_table)
        candidate_meta = {"recurrent": added_rec_meta, "virtual": added_virt_meta}
        (out_dir / "lissom_candidate_edges.json").write_text(
            json.dumps(candidate_meta, indent=2, ensure_ascii=False, default=json_default),
            encoding="utf-8",
        )
        np.savez_compressed(
            out_dir / "lissom_candidate_virtual_rf_distances.npz",
            rf_distance_px=np.asarray(added_virt_dist, dtype=np.float32),
        )
        log(
            "Injected LISSOM candidates: "
            f"recurrent={int(added_rec.data.size)} virtual={int(added_virt.data.size)}"
        )

    rec_idx, rec_meta = select_plastic_recurrent_edges(rec_table, bundle, args)
    virt_idx, virt_meta = select_plastic_virtual_edges(virt_table, bundle, args, coords_xz, lgn_rf)
    virt_wire_values = None
    if lgn_rf is not None and virt_idx.size:
        virt_wire_values = virtual_lgn_rf_distances_px(virt_table, virt_idx, coords_xz, args, lgn_rf)
        np.savez_compressed(
            out_dir / "plastic_virtual_lgn_rf_distances.npz",
            edge_index=np.asarray(virt_idx, dtype=np.int32),
            target=np.asarray(virt_table.target[np.asarray(virt_idx, dtype=np.int64)], dtype=np.int32),
            virtual_id=np.asarray(virt_table.virtual_id[np.asarray(virt_idx, dtype=np.int64)], dtype=np.int64),
            rf_distance_px=np.asarray(virt_wire_values, dtype=np.float32),
        )
    selection = PlasticSelection(recurrent_idx=rec_idx, virtual_idx=virt_idx, recurrent_meta=rec_meta, virtual_meta=virt_meta)
    selection_added_meta = {
        "recurrent_selected_added": int(np.count_nonzero(rec_table.is_added[np.asarray(rec_idx, dtype=np.int64)])) if rec_idx.size else 0,
        "recurrent_selected_non_added": int(np.count_nonzero(~rec_table.is_added[np.asarray(rec_idx, dtype=np.int64)])) if rec_idx.size else 0,
        "virtual_selected_added": int(np.count_nonzero(virt_table.is_added[np.asarray(virt_idx, dtype=np.int64)])) if virt_idx.size else 0,
        "virtual_selected_non_added": int(np.count_nonzero(~virt_table.is_added[np.asarray(virt_idx, dtype=np.int64)])) if virt_idx.size else 0,
    }
    if bool(args.plastic_added_only) and (
        selection_added_meta["recurrent_selected_non_added"] > 0 or selection_added_meta["virtual_selected_non_added"] > 0
    ):
        raise ValueError(f"plastic_added_only selected non-added edges unexpectedly: {selection_added_meta}")
    (out_dir / "plastic_selection.json").write_text(
        json.dumps(
            {"recurrent": rec_meta, "virtual": virt_meta, "candidate_edges": candidate_meta, "selection_added": selection_added_meta},
            indent=2,
            ensure_ascii=False,
            default=json_default,
        ),
        encoding="utf-8",
    )
    log(f"Plastic recurrent edges: {rec_idx.size}; plastic virtual edges: {virt_idx.size}")
    if bool(args.graph_only):
        graph_only_summary = {
            "num_neurons": int(constants.num_neurons),
            "full_l23e_count": int(full_l23e.size),
            "sampled_l23e_readout": int(sample_indices.size),
            "edge_table": {"recurrent_edges": int(rec_table.data.size), "virtual_edges": int(virt_table.data.size)},
            "candidate_edges": candidate_meta,
            "plastic_selection": {"recurrent": rec_meta, "virtual": virt_meta},
            "selection_added": selection_added_meta,
        }
        (out_dir / "graph_only_summary.json").write_text(
            json.dumps(graph_only_summary, indent=2, ensure_ascii=False, default=json_default),
            encoding="utf-8",
        )
        log("Graph-only requested; stopping before LGN/event generation.")
        return

    train_config, train_trials, train_input_summary = prepare_train_inputs(args, out_dir, bundle)
    eval_config, eval_trials, eval_input_summary = prepare_eval_inputs(args, out_dir, bundle)
    train_idx = select_training_trial_indices(train_trials, args)
    _, eval_idx = select_train_eval_indices(eval_trials, args)
    train_chunks = chunk_trial_indices_balanced_by_orientation(train_trials, train_idx, int(args.train_batch_trials))
    eval_chunks = chunk_trial_indices(eval_idx, int(args.eval_batch_trials))
    log(
        "Selected train/eval trials: "
        f"train={train_idx.size} in {len(train_chunks)} chunks, "
        f"eval={eval_idx.size} in {len(eval_chunks)} chunks"
    )
    if int(args.train_batch_cache_size) <= 0:
        train_batches: Any = []
        for chunk_i, chunk_idx in enumerate(train_chunks):
            train_batches.append(
                build_batched_trial_data(
                    config_path=train_config,
                    bundle=bundle,
                    trials=train_trials,
                    trial_indices=chunk_idx,
                    dt_ms=float(args.dt_ms),
                    requested_capacity=int(args.max_events_per_step),
                    cache_dir=out_dir / "train_input_cache" / f"chunk_{chunk_i:03d}",
                    include_bkg=True,
                )
            )
        train_data = train_batches[0]
    else:
        train_spike_index_cache_dir = (
            Path(args.reuse_train_spike_index_cache_dir).expanduser().resolve()
            if args.reuse_train_spike_index_cache_dir is not None
            else out_dir / "train_input_cache" / "shared_spike_index"
        )
        log(f"Train shared spike-index cache: {train_spike_index_cache_dir}")
        train_batches = LazyTrialBatchCache(
            config_path=train_config,
            bundle=bundle,
            trials=train_trials,
            trial_chunks=train_chunks,
            dt_ms=float(args.dt_ms),
            requested_capacity=int(args.max_events_per_step),
            cache_root=out_dir / "train_input_cache",
            include_bkg=True,
            max_resident=int(args.train_batch_cache_size),
            shared_spike_index_cache_dir=train_spike_index_cache_dir,
            packed_batch_disk_cache=bool(args.packed_batch_disk_cache),
        )
        train_data = combine_trial_chunk_metadata(first_batch=train_batches[0], trials=train_trials, trial_chunks=train_chunks)
        train_batches.clear()
    if int(args.eval_batch_cache_size) <= 0:
        eval_batches: Any = []
        for chunk_i, chunk_idx in enumerate(eval_chunks):
            eval_batches.append(
                build_batched_trial_data(
                    config_path=eval_config,
                    bundle=bundle,
                    trials=eval_trials,
                    trial_indices=chunk_idx,
                    dt_ms=float(args.dt_ms),
                    requested_capacity=int(args.max_events_per_step),
                    cache_dir=out_dir / "eval_input_cache" / f"chunk_{chunk_i:03d}",
                    include_bkg=True,
                )
            )
        eval_data = combine_trial_batch_metadata(eval_batches)
    else:
        eval_spike_index_cache_dir = (
            Path(args.reuse_eval_spike_index_cache_dir).expanduser().resolve()
            if args.reuse_eval_spike_index_cache_dir is not None
            else out_dir / "eval_input_cache" / "shared_spike_index"
        )
        log(f"Eval shared spike-index cache: {eval_spike_index_cache_dir}")
        eval_batches = LazyTrialBatchCache(
            config_path=eval_config,
            bundle=bundle,
            trials=eval_trials,
            trial_chunks=eval_chunks,
            dt_ms=float(args.dt_ms),
            requested_capacity=int(args.max_events_per_step),
            cache_root=out_dir / "eval_input_cache",
            include_bkg=True,
            max_resident=int(args.eval_batch_cache_size),
            shared_spike_index_cache_dir=eval_spike_index_cache_dir,
            packed_batch_disk_cache=bool(args.packed_batch_disk_cache),
        )
        eval_data = combine_trial_chunk_metadata(first_batch=eval_batches[0], trials=eval_trials, trial_chunks=eval_chunks)
        eval_batches.clear()
    if int(train_data.total_steps) != int(eval_data.total_steps):
        log(f"Train/eval total_steps differ: train={train_data.total_steps}, eval={eval_data.total_steps}; building separate specs.")
    full_csr_train = glif3.merge_csr_specs(recurrent_csr, virtual_csr)
    train_spec = build_op_sim_spec(
        bundle,
        full_csr_train,
        sample_indices=sample_indices,
        total_steps=int(train_data.total_steps),
        dt_ms=float(args.dt_ms),
        rate_tau_ms=float(args.rate_tau_ms),
        rate_scale=float(args.rate_scale),
        event_capacity=int(args.event_capacity),
        edge_block_size=int(args.edge_block_size),
    )
    eval_spec = build_op_sim_spec(
        bundle,
        full_csr_train,
        sample_indices=sample_indices,
        total_steps=int(eval_data.total_steps),
        dt_ms=float(args.dt_ms),
        rate_tau_ms=float(args.rate_tau_ms),
        rate_scale=float(args.rate_scale),
        event_capacity=int(args.eval_event_capacity),
        edge_block_size=int(args.edge_block_size),
    )
    trial_split = {
        "train_indices": train_idx.tolist(),
        "train_chunks": [chunk.tolist() for chunk in train_chunks],
        "eval_indices": eval_idx.tolist(),
        "eval_chunks": [chunk.tolist() for chunk in eval_chunks],
        "train_batch_cache_size": int(args.train_batch_cache_size),
        "eval_batch_cache_size": int(args.eval_batch_cache_size),
        "packed_batch_disk_cache": bool(args.packed_batch_disk_cache),
        "train_batch_stats": train_batches.stats_list() if isinstance(train_batches, LazyTrialBatchCache) else [batch.batch_stats for batch in train_batches],
        "eval_batch_stats": eval_data.batch_stats,
        "eval_chunk_batch_stats": eval_batches.stats_list() if isinstance(eval_batches, LazyTrialBatchCache) else [batch.batch_stats for batch in eval_batches],
    }
    (out_dir / "trial_split.json").write_text(json.dumps(trial_split, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")

    rec_weights0 = np.asarray(rec_table.data, dtype=np.float32).copy()
    virt_weights0 = np.asarray(virt_table.data, dtype=np.float32).copy()
    init_checkpoint_meta: Optional[Dict[str, Any]] = None
    if args.init_checkpoint is not None:
        rec_weights0, virt_weights0, init_checkpoint_meta = load_initial_weight_checkpoint(
            Path(args.init_checkpoint),
            rec_table=rec_table,
            virt_table=virt_table,
            sample_indices=sample_indices,
            selected_node_ids=np.asarray(bundle.selected_node_ids),
        )
        log(
            "Initialized recurrent/LGN weights from checkpoint: "
            f"{init_checkpoint_meta['path']} "
            f"rec={init_checkpoint_meta['recurrent_weights']} virt={init_checkpoint_meta['virtual_weights']}"
        )
    rec_weights = rec_weights0.copy()
    virt_weights = np.maximum(virt_weights0.copy(), 0.0).astype(np.float32, copy=False)
    pinwheel_sigmas = parse_float_list(str(args.pinwheel_smooth_sigmas))
    rec_selected = np.asarray(rec_idx, dtype=np.int64)
    virt_selected = np.asarray(virt_idx, dtype=np.int64)
    rec_base_abs = np.abs(rec_weights0[rec_selected]).astype(np.float32, copy=True)
    virt_base_abs = np.abs(virt_weights0[virt_selected]).astype(np.float32, copy=True)
    rec_budget_weights0 = rec_weights0.copy()
    virt_budget_weights0 = virt_weights0.copy()
    if rec_selected.size:
        rec_candidate = np.asarray(rec_table.is_added[rec_selected], dtype=bool)
        if np.any(rec_candidate):
            rec_base_abs[rec_candidate] *= np.float32(max(float(args.candidate_budget_factor), 1.0))
            rec_candidate_idx = rec_selected[rec_candidate]
            rec_sign = np.sign(rec_budget_weights0[rec_candidate_idx]).astype(np.float32)
            rec_sign = np.where(rec_sign == 0.0, np.sign(rec_table.data[rec_candidate_idx]).astype(np.float32), rec_sign)
            rec_budget_weights0[rec_candidate_idx] = rec_sign * rec_base_abs[rec_candidate]
    if virt_selected.size:
        virt_candidate = np.asarray(virt_table.is_added[virt_selected], dtype=bool)
        if np.any(virt_candidate):
            virt_budget_factor = args.candidate_budget_factor if args.candidate_virtual_budget_factor is None else args.candidate_virtual_budget_factor
            virt_base_abs[virt_candidate] *= np.float32(max(float(virt_budget_factor), 1.0))
            virt_candidate_idx = virt_selected[virt_candidate]
            virt_budget_weights0[virt_candidate_idx] = virt_base_abs[virt_candidate]
    budgets = build_projection_budgets(rec_budget_weights0, rec_table, rec_idx, virt_budget_weights0, virt_table, virt_idx, args, virt_wire_values=virt_wire_values)
    if str(args.learning_rule) == "coactivity" and bool(args.host_coactivity_update):
        log("Using host-side coactivity updates: JIT runs Allen-V1 dynamics only; all selected weights update in NumPy chunks.")
        stdp_epoch = make_host_activity_epoch_fn(constants, train_spec, train_data.response_mask, args)
    else:
        stdp_epoch = make_stdp_epoch_fn(constants, train_spec, selection, rec_table, virt_table, train_data.response_mask, args)
    predict_step = make_predict_step(constants, eval_spec, eval_data.response_mask, args)
    org_state: Optional[OrganizationState] = None
    init_org_state_path_used: Optional[str] = None
    if bool(args.organization_update):
        org_state = init_organization_state(coords_xz, args, bundle)
        init_org_path = default_init_organization_state_path(args.init_checkpoint, args.init_organization_state)
        if init_org_path is not None:
            org_state = load_initial_organization_state(init_org_path, org_state)
            init_org_state_path_used = str(Path(init_org_path).expanduser().resolve())
            log(f"Initialized OP organization slow state from: {init_org_path}")
        log(
            "Using response-derived block OP organization update: "
            f"blocks={org_state.block_count} block_um={float(args.organization_block_um):.1f} "
            f"interval={int(args.organization_update_interval)} "
            f"op_cells={int(np.count_nonzero(org_state.op_cell_mask))}/{int(org_state.op_cell_mask.size)}"
        )

    summaries: List[Dict[str, Any]] = []
    untrained_dir = out_dir / "allen_untrained"
    untrained_dir.mkdir(parents=True, exist_ok=True)
    log("[allen_untrained] Evaluating response-derived OP map")
    from .synaptic_sum import evaluation_accumulator
    with evaluation_accumulator():
        untrained_eval, _ = run_orientation_eval_fixed(
            condition_dir=untrained_dir,
            label="eval",
            predict_step=predict_step,
            params={
                "recurrent_weights": jnp.asarray(rec_weights0, dtype=jnp.float32),
                "virtual_weights": jnp.asarray(virt_weights0, dtype=jnp.float32),
            },
            trial_data=eval_data,
            eval_batches=eval_batches,
            coords_df=coords_df,
            sample_indices=sample_indices,
            grid_size=int(args.op_field_grid_size),
            smooth_sigma=float(args.op_field_smooth_sigma),
            pinwheel_sigmas=pinwheel_sigmas,
            center_margin_um=float(args.op_eval_center_margin_um),
            center_min_neurons=int(args.op_eval_center_min_neurons),
        )
    untrained_summary = {
        "condition": "allen_untrained",
        "trained": False,
        "orientation_eval": untrained_eval,
        "wiring_final": wiring_stats(rec_weights0, rec_table),
        "edge_table": {"recurrent_edges": int(rec_table.data.size), "virtual_edges": int(virt_table.data.size)},
    }
    (untrained_dir / "summary.json").write_text(json.dumps(untrained_summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    summaries.append(untrained_summary)

    trained_dir = out_dir / "dale_lissom_stdp_train"
    trained_dir.mkdir(parents=True, exist_ok=True)
    history_rows: List[Dict[str, float]] = []
    start = time.perf_counter()
    total_training_steps = max(1, int(args.epochs) * int(args.steps_per_epoch))
    for epoch in range(int(args.epochs)):
        for inner in range(int(args.steps_per_epoch)):
            global_step = int(epoch * int(args.steps_per_epoch) + inner)
            control = developmental_control(global_step, total_training_steps, args)
            batch_data = train_batches[global_step % len(train_batches)]
            next_rec_weights, next_virt_weights, _response_rates, stats, activity = stdp_epoch(
                jnp.asarray(rec_weights, dtype=jnp.float32),
                jnp.asarray(virt_weights, dtype=jnp.float32),
                batch_data.batch,
                jnp.asarray(control.lr_recurrent_scale, dtype=jnp.float32),
                jnp.asarray(control.lr_virtual_scale, dtype=jnp.float32),
            )
            rec_weights = np.asarray(jax.device_get(next_rec_weights), dtype=np.float32)
            virt_weights = np.asarray(jax.device_get(next_virt_weights), dtype=np.float32)
            if str(args.learning_rule) == "coactivity" and bool(args.host_coactivity_update):
                rec_weights, virt_weights, host_stats = apply_host_coactivity_update(
                    rec_weights,
                    virt_weights,
                    rec_table,
                    virt_table,
                    selection,
                    constants,
                    train_spec,
                    activity,
                    args,
                    lr_recurrent_scale=float(control.lr_recurrent_scale),
                    lr_virtual_scale=float(control.lr_virtual_scale),
                )
                stats = dict(stats)
                stats.update(host_stats)
            rec_weights, virt_weights, homeo_stats = apply_rate_homeostatic_projection(
                rec_weights,
                virt_weights,
                rec_table,
                virt_table,
                selection,
                activity,
                args,
            )
            if org_state is not None:
                org_state, org_state_stats = update_organization_state_from_activity(org_state, activity, batch_data, args, control)
                rec_weights, virt_weights, org_update_stats = apply_op_organization_update(
                    rec_weights,
                    virt_weights,
                    rec_table,
                    selection,
                    org_state,
                    global_step,
                    control,
                    args,
                )
                org_stats = dict(org_state_stats)
                for key, value in org_update_stats.items():
                    try:
                        if not np.isfinite(float(value)):
                            continue
                    except (TypeError, ValueError):
                        pass
                    org_stats[key] = value
            else:
                org_stats = _organization_disabled_stats(None, enabled=False, applied=False)
            step_budgets = scaled_projection_budgets(budgets, control)
            rec_weights, virt_weights, projection_stats = project_weights_hard(
                rec_weights,
                virt_weights,
                rec_base_abs,
                virt_base_abs,
                rec_table,
                virt_table,
                selection,
                step_budgets,
                args,
            )
            row = {"epoch": float(epoch + 1), "inner_step": float(inner), "step": float(global_step)}
            row.update(terms_to_float(stats))
            row.update({key: float(value) for key, value in homeo_stats.items()})
            row.update({key: float(value) for key, value in org_stats.items()})
            row.update({key: float(value) for key, value in projection_stats.items()})
            row.update(
                {
                    "developmental_progress": float(control.progress),
                    "lr_recurrent_scale": float(control.lr_recurrent_scale),
                    "lr_virtual_scale": float(control.lr_virtual_scale),
                    "recurrent_weight_budget_scale": float(control.recurrent_weight_budget_scale),
                    "recurrent_wire_budget_scale": float(control.recurrent_wire_budget_scale),
                    "virtual_weight_budget_scale": float(control.virtual_weight_budget_scale),
                    "virtual_wire_budget_scale": float(control.virtual_wire_budget_scale),
                }
            )
            row["plastic_recurrent_abs_mean"] = float(np.mean(np.abs(rec_weights[np.asarray(rec_idx, dtype=np.int64)]))) if rec_idx.size else 0.0
            row["plastic_virtual_abs_mean"] = float(np.mean(np.abs(virt_weights[np.asarray(virt_idx, dtype=np.int64)]))) if virt_idx.size else 0.0
            history_rows.append(row)
        epoch_rows = history_rows[-int(args.steps_per_epoch) :]
        log(
            "dale_lissom_stdp_train "
            f"epoch {epoch + 1}/{args.epochs}: "
            f"rate={np.mean([r['response_rate_hz'] for r in epoch_rows]):.3g}Hz "
            f"rec_delta={np.mean([r['rec_delta_abs_mean'] for r in epoch_rows]):.3g} "
            f"org_active={np.mean([r.get('organization_blocks_active_fraction', 0.0) for r in epoch_rows]):.3g} "
            f"org_smooth={np.mean([r.get('organization_smooth_blocks_active_fraction', 0.0) for r in epoch_rows]):.3g} "
            f"org_filt={np.mean([r.get('organization_filtered_blocks_active_fraction', 0.0) for r in epoch_rows]):.3g} "
            f"org_E={np.mean([r.get('organization_local_e_factor_mean', 1.0) for r in epoch_rows]):.4g} "
            f"org_I={np.mean([r.get('organization_remote_i_factor_mean', 1.0) for r in epoch_rows]):.4g} "
            f"org_E+/-={np.mean([r.get('organization_local_e_potentiated_fraction', 0.0) for r in epoch_rows]):.3g}/{np.mean([r.get('organization_local_e_depressed_fraction', 0.0) for r in epoch_rows]):.3g} "
            f"org_I+/-={np.mean([r.get('organization_remote_i_potentiated_fraction', 0.0) for r in epoch_rows]):.3g}/{np.mean([r.get('organization_remote_i_depressed_fraction', 0.0) for r in epoch_rows]):.3g} "
            f"rec_wire_over={np.mean([r['plastic_recurrent_wire_over'] for r in epoch_rows]):.3g} "
            f"annI_abs={np.mean([r.get('plastic_recurrent_added_inh_annulus_abs_weight', 0.0) for r in epoch_rows]):.3g} "
            f"annI_wire={np.mean([r.get('plastic_recurrent_added_inh_annulus_wire_cost', 0.0) for r in epoch_rows]):.3g} "
            f"virt_wire_over={np.mean([r.get('plastic_virtual_wire_over', 0.0) for r in epoch_rows]):.3g}"
        )
        write_training_history_incremental(history_rows, trained_dir)
        epoch_snapshot_summary = {
            "response_rate_hz": float(np.mean([r["response_rate_hz"] for r in epoch_rows])),
            "organization_blocks_active_fraction": float(np.mean([r.get("organization_blocks_active_fraction", 0.0) for r in epoch_rows])),
            "organization_smooth_blocks_active_fraction": float(np.mean([r.get("organization_smooth_blocks_active_fraction", 0.0) for r in epoch_rows])),
            "organization_filtered_blocks_active_fraction": float(np.mean([r.get("organization_filtered_blocks_active_fraction", 0.0) for r in epoch_rows])),
            "organization_local_e_factor_mean": float(np.mean([r.get("organization_local_e_factor_mean", 1.0) for r in epoch_rows])),
            "organization_remote_i_factor_mean": float(np.mean([r.get("organization_remote_i_factor_mean", 1.0) for r in epoch_rows])),
        }
        snapshot_path = write_epoch_organization_snapshot(
            trained_dir / "epoch_maps",
            int(epoch + 1),
            org_state,
            epoch_snapshot_summary,
        )
        if snapshot_path is not None:
            log(f"Saved epoch organization snapshot: {snapshot_path}")
        trial_split["train_batch_stats"] = train_batches.stats_list() if isinstance(train_batches, LazyTrialBatchCache) else [batch.batch_stats for batch in train_batches]
        trial_split["eval_chunk_batch_stats"] = eval_batches.stats_list() if isinstance(eval_batches, LazyTrialBatchCache) else [batch.batch_stats for batch in eval_batches]
        atomic_write_text(
            out_dir / "trial_split.json",
            json.dumps(trial_split, indent=2, ensure_ascii=False, default=json_default) + "\n",
        )
        if int(args.checkpoint_every_epochs) > 0 and (
            (epoch + 1) % int(args.checkpoint_every_epochs) == 0 or (epoch + 1) == int(args.epochs)
        ):
            checkpoint_path = write_epoch_checkpoint(
                trained_dir=trained_dir,
                epoch_completed=int(epoch + 1),
                next_global_step=int((epoch + 1) * int(args.steps_per_epoch)),
                elapsed_sec=float(time.perf_counter() - start),
                rec_weights=rec_weights,
                virt_weights=virt_weights,
                rec_idx=rec_idx,
                virt_idx=virt_idx,
                sample_indices=sample_indices,
                selected_node_ids=np.asarray(bundle.selected_node_ids),
                org_state=org_state,
            )
            log(f"Saved epoch checkpoint: {checkpoint_path}")
    elapsed = time.perf_counter() - start
    trial_split["train_batch_stats"] = train_batches.stats_list() if isinstance(train_batches, LazyTrialBatchCache) else [batch.batch_stats for batch in train_batches]
    trial_split["eval_chunk_batch_stats"] = eval_batches.stats_list() if isinstance(eval_batches, LazyTrialBatchCache) else [batch.batch_stats for batch in eval_batches]
    atomic_write_text(
        out_dir / "trial_split.json",
        json.dumps(trial_split, indent=2, ensure_ascii=False, default=json_default) + "\n",
    )
    history = write_training_history_incremental(history_rows, trained_dir)
    plot_stdp_training_curves(history, trained_dir / "training_curves.png")
    log("[dale_lissom_stdp_train] Evaluating response-derived OP map")
    with evaluation_accumulator():
        trained_eval, final_recurrent = run_orientation_eval_fixed(
            condition_dir=trained_dir,
            label="eval",
            predict_step=predict_step,
            params={
                "recurrent_weights": jnp.asarray(rec_weights, dtype=jnp.float32),
                "virtual_weights": jnp.asarray(virt_weights, dtype=jnp.float32),
            },
            trial_data=eval_data,
            eval_batches=eval_batches,
            coords_df=coords_df,
            sample_indices=sample_indices,
            grid_size=int(args.op_field_grid_size),
            smooth_sigma=float(args.op_field_smooth_sigma),
            pinwheel_sigmas=pinwheel_sigmas,
            center_margin_um=float(args.op_eval_center_margin_um),
            center_min_neurons=int(args.op_eval_center_min_neurons),
        )
    functional_change = orientation_change_metrics(
        untrained_dir / "orientation_eval_response_derived.csv",
        trained_dir / "orientation_eval_response_derived.csv",
    )
    weight_change = plastic_weight_change_stats(rec_weights0, rec_weights, rec_idx, virt_weights0, virt_weights, virt_idx)
    (trained_dir / "functional_change.json").write_text(
        json.dumps(functional_change, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )
    (trained_dir / "weight_change.json").write_text(
        json.dumps(weight_change, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )
    np.savez_compressed(
        trained_dir / "checkpoint_final.npz",
        recurrent_initial_weights=rec_weights0,
        recurrent_final_weights=rec_weights,
        virtual_initial_weights=virt_weights0,
        virtual_final_weights=virt_weights,
        recurrent_plastic_idx=np.asarray(rec_idx, dtype=np.int32),
        virtual_plastic_idx=np.asarray(virt_idx, dtype=np.int32),
        recurrent_source=rec_table.source,
        recurrent_target=rec_table.target,
        recurrent_receptor=rec_table.receptor,
        recurrent_distance_um=rec_table.distance_um,
        recurrent_is_added=rec_table.is_added.astype(np.bool_),
        virtual_source=virt_table.source,
        virtual_target=virt_table.target,
        virtual_id=virt_table.virtual_id,
        virtual_is_added=virt_table.is_added.astype(np.bool_),
        sample_indices=np.asarray(sample_indices, dtype=np.int32),
        selected_node_ids=np.asarray(bundle.selected_node_ids, dtype=np.int64),
    )
    if org_state is not None:
        np.savez_compressed(
            trained_dir / "organization_state_final.npz",
            block_by_neuron=np.asarray(org_state.block_by_neuron, dtype=np.int32),
            grid_nx=np.asarray(int(org_state.grid_nx), dtype=np.int32),
            grid_nz=np.asarray(int(org_state.grid_nz), dtype=np.int32),
            block_cell_counts=np.asarray(org_state.block_cell_counts, dtype=np.int32),
            op_cell_mask=np.asarray(org_state.op_cell_mask, dtype=np.bool_),
            op_block_cell_counts=np.asarray(org_state.op_block_cell_counts, dtype=np.int32),
            op_real=np.asarray(org_state.op_real, dtype=np.float32),
            op_imag=np.asarray(org_state.op_imag, dtype=np.float32),
            smooth_op_real=np.asarray(org_state.smooth_op_real, dtype=np.float32),
            smooth_op_imag=np.asarray(org_state.smooth_op_imag, dtype=np.float32),
            smooth_confidence=np.asarray(org_state.smooth_confidence, dtype=np.float32),
            filtered_op_real=np.asarray(org_state.filtered_op_real, dtype=np.float32),
            filtered_op_imag=np.asarray(org_state.filtered_op_imag, dtype=np.float32),
            filtered_confidence=np.asarray(org_state.filtered_confidence, dtype=np.float32),
            confidence=np.asarray(org_state.confidence, dtype=np.float32),
            block_boundary_weight=np.asarray(org_state.block_boundary_weight, dtype=np.float32),
            updates=np.asarray(int(org_state.updates), dtype=np.int32),
        )
    trained_summary = {
        "condition": "dale_lissom_stdp_train",
        "trained": True,
        "elapsed_sec": float(elapsed),
        "initialization": {
            "init_checkpoint": init_checkpoint_meta,
            "init_organization_state": init_org_state_path_used,
        },
        "plastic_selection": {"recurrent": rec_meta, "virtual": virt_meta, "candidate_edges": candidate_meta},
        "projection": {
            "train_batch_cache_size": int(args.train_batch_cache_size),
            "eval_batch_cache_size": int(args.eval_batch_cache_size),
            "packed_batch_disk_cache": bool(args.packed_batch_disk_cache),
            "checkpoint_every_epochs": int(args.checkpoint_every_epochs),
            "weight_budget_factor": float(args.weight_budget_factor),
            "wire_budget_factor": float(args.wire_budget_factor),
            "virtual_weight_budget_factor": float(args.virtual_weight_budget_factor),
            "virtual_wire_budget_factor": float(args.virtual_wire_budget_factor),
            "projection_split_added_inh_annulus": bool(args.projection_split_added_inh_annulus),
            "projection_added_inh_annulus_inner_um": float(args.projection_added_inh_annulus_inner_um),
            "projection_added_inh_annulus_outer_um": float(args.projection_added_inh_annulus_outer_um),
            "projection_added_inh_annulus_weight_budget_factor": float(args.projection_added_inh_annulus_weight_budget_factor),
            "projection_added_inh_annulus_wire_budget_factor": float(args.projection_added_inh_annulus_wire_budget_factor),
            "renormalize_budget": bool(args.projection_renormalize_budget),
            "homeostatic_projection": bool(args.homeostatic_projection),
            "homeostatic_target_rate_hz": float(args.homeostatic_target_rate_hz),
            "homeostatic_rate_floor_hz": float(args.homeostatic_rate_floor_hz),
            "homeostatic_strength_e": float(args.homeostatic_strength_e),
            "homeostatic_strength_i": float(args.homeostatic_strength_i),
            "homeostatic_strength_virtual": float(args.homeostatic_strength_virtual),
            "homeostatic_max_step_scale": float(args.homeostatic_max_step_scale),
            "organization_update": bool(args.organization_update),
            "organization_update_interval": int(args.organization_update_interval),
            "organization_block_um": float(args.organization_block_um),
            "organization_op_ema": float(args.organization_op_ema),
            "organization_op_ema_start": args.organization_op_ema_start,
            "organization_op_ema_final": args.organization_op_ema_final,
            "organization_op_cell_class": str(args.organization_op_cell_class),
            "organization_op_min_osi": float(args.organization_op_min_osi),
            "organization_op_min_rate_hz": float(args.organization_op_min_rate_hz),
            "organization_op_osi_power": float(args.organization_op_osi_power),
            "organization_op_rate_power": float(args.organization_op_rate_power),
            "organization_conf_rate_hz": float(args.organization_conf_rate_hz),
            "organization_min_block_cells": int(args.organization_min_block_cells),
            "organization_min_confidence": float(args.organization_min_confidence),
            "organization_boundary_taper_um": float(args.organization_boundary_taper_um),
            "organization_field_filter": str(args.organization_field_filter),
            "organization_field_local_sigma_blocks": float(args.organization_field_local_sigma_blocks),
            "organization_field_local_sigma_start_blocks": args.organization_field_local_sigma_start_blocks,
            "organization_field_broad_sigma_blocks": float(args.organization_field_broad_sigma_blocks),
            "organization_field_broad_sigma_start_blocks": args.organization_field_broad_sigma_start_blocks,
            "organization_field_broad_strength": float(args.organization_field_broad_strength),
            "organization_field_broad_strength_start": args.organization_field_broad_strength_start,
            "organization_field_contrast_gain": float(args.organization_field_contrast_gain),
            "organization_field_contrast_gain_start": args.organization_field_contrast_gain_start,
            "organization_field_min_confidence": float(args.organization_field_min_confidence),
            "organization_field_min_filtered_norm": float(args.organization_field_min_filtered_norm),
            "organization_smooth_field_sigma_blocks": float(args.organization_smooth_field_sigma_blocks),
            "organization_smooth_field_sigma_start_blocks": args.organization_smooth_field_sigma_start_blocks,
            "organization_smooth_field_min_confidence": float(args.organization_smooth_field_min_confidence),
            "organization_smooth_field_min_norm": float(args.organization_smooth_field_min_norm),
            "organization_local_e_field_source": str(args.organization_local_e_field_source),
            "organization_remote_i_field_source": str(args.organization_remote_i_field_source),
            "organization_local_e_radius_um": float(args.organization_local_e_radius_um),
            "organization_local_e_radius_start_um": args.organization_local_e_radius_start_um,
            "organization_local_e_sigma_um": float(args.organization_local_e_sigma_um),
            "organization_local_e_sigma_start_um": args.organization_local_e_sigma_start_um,
            "organization_local_e_strength": float(args.organization_local_e_strength),
            "organization_local_e_strength_start": args.organization_local_e_strength_start,
            "organization_local_e_sim_threshold": float(args.organization_local_e_sim_threshold),
            "organization_remote_i_inner_um": float(args.organization_remote_i_inner_um),
            "organization_remote_i_inner_start_um": args.organization_remote_i_inner_start_um,
            "organization_remote_i_outer_um": float(args.organization_remote_i_outer_um),
            "organization_remote_i_outer_start_um": args.organization_remote_i_outer_start_um,
            "organization_remote_i_sigma_um": float(args.organization_remote_i_sigma_um),
            "organization_remote_i_sigma_start_um": args.organization_remote_i_sigma_start_um,
            "organization_remote_i_strength": float(args.organization_remote_i_strength),
            "organization_remote_i_strength_start": args.organization_remote_i_strength_start,
            "organization_remote_i_dissim_threshold": float(args.organization_remote_i_dissim_threshold),
            "organization_max_step_scale": float(args.organization_max_step_scale),
            "organization_target_competition": bool(args.organization_target_competition),
            "organization_target_competition_min_edges": int(args.organization_target_competition_min_edges),
            "organization_target_competition_normalize": str(args.organization_target_competition_normalize),
            "organization_target_competition_std_floor": float(args.organization_target_competition_std_floor),
            "organization_target_competition_drive_clip": float(args.organization_target_competition_drive_clip),
            "organization_competition_granularity": str(args.organization_competition_granularity),
            "organization_competition_stratify_receptor": bool(args.organization_competition_stratify_receptor),
            "organization_competition_distance_bin_um": float(args.organization_competition_distance_bin_um),
            "organization_competition_distance_max_um": float(args.organization_competition_distance_max_um),
            "op_eval_center_margin_um": float(args.op_eval_center_margin_um),
            "op_eval_center_min_neurons": int(args.op_eval_center_min_neurons),
            "developmental_schedule": str(args.developmental_schedule),
            "developmental_lr_start_factor": float(args.developmental_lr_start_factor),
            "developmental_lr_final_factor": float(args.developmental_lr_final_factor),
            "developmental_recurrent_weight_budget_start_factor": float(args.developmental_recurrent_weight_budget_start_factor),
            "developmental_recurrent_weight_budget_final_factor": float(args.developmental_recurrent_weight_budget_final_factor),
            "developmental_recurrent_wire_budget_start_factor": float(args.developmental_recurrent_wire_budget_start_factor),
            "developmental_recurrent_wire_budget_final_factor": float(args.developmental_recurrent_wire_budget_final_factor),
            "developmental_virtual_weight_budget_start_factor": float(args.developmental_virtual_weight_budget_start_factor),
            "developmental_virtual_weight_budget_final_factor": float(args.developmental_virtual_weight_budget_final_factor),
            "developmental_virtual_wire_budget_start_factor": float(args.developmental_virtual_wire_budget_start_factor),
            "developmental_virtual_wire_budget_final_factor": float(args.developmental_virtual_wire_budget_final_factor),
        },
        "orientation_eval": trained_eval,
        "functional_change": functional_change,
        "weight_change": weight_change,
        "wiring_initial": wiring_stats(rec_weights0, rec_table),
        "wiring_final": wiring_stats(final_recurrent, rec_table),
        "edge_table": {
            "recurrent_edges": int(rec_table.data.size),
            "virtual_edges": int(virt_table.data.size),
            "base_length_constant_mle_um": float(estimate_length_constant(rec_table.distance_um)),
        },
    }
    (trained_dir / "summary.json").write_text(json.dumps(trained_summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    summaries.append(trained_summary)
    write_run_summary(out_dir, summaries, args, train_input_summary, eval_input_summary, train_data, eval_data, selection)
    log(f"Done. Results written to {out_dir}")


if __name__ == "__main__":
    main()
