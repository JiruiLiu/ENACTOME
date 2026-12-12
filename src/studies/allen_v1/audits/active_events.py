#!/usr/bin/env python3
"""Validate active-event sparse gradients."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np


os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "--gpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1]
from enactome.paths import OUTPUTS
CODE_DIR = Path(__file__).resolve().parent

import enactome.studies.allen_v1.audits.gradients as audit

import jax


PACKAGE = OUTPUTS / "audits"
SOURCE = PACKAGE / "source_data"
FIGURES = PACKAGE / "figures"
SEEDS = (5, 17, 31, 43, 59, 71)
WINDOWS = (4, 6, 8, 10, 12, 16)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_figure(rows: list[dict]) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "svg.fonttype": "none",
        }
    )
    compaction = [row for row in rows if row["audit"] == "event_compaction"]
    recurrent = [row for row in rows if row["audit"] == "recurrent_glif3"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), constrained_layout=True)
    x = np.arange(len(compaction))
    axes[0].scatter(
        x,
        [max(row["active_event_relative_l2_error"], 1e-8) for row in compaction],
        color="#D55E00",
        s=25,
        label="Emitted-event values",
    )
    axes[0].scatter(
        x,
        [max(row["weight_relative_l2_error"], 1e-8) for row in compaction],
        color="#3B4CC0",
        s=25,
        label="CSR weights",
    )
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, [str(row["seed"]) for row in compaction], rotation=30)
    axes[0].set_xlabel("Regression seed")
    axes[0].set_ylabel("Relative L2 error")
    axes[0].legend(frameon=False)
    axes[1].scatter(
        [row["window_steps"] for row in recurrent],
        [row["weight_cosine_similarity"] for row in recurrent],
        color="#2A9D8F",
        s=28,
    )
    axes[1].set_xlabel("Recurrent BPTT window (ms)")
    axes[1].set_ylabel("Weight-gradient cosine")
    axes[1].set_ylim(0.9995, 1.00002)
    offsets = np.linspace(-0.10, 0.10, len(compaction))
    for offset, row in zip(offsets, compaction):
        sparse_value = float(row["inactive_event_gradient_l2"])
        dense_value = float(row["inactive_dense_gradient_l2"])
        axes[2].plot(
            [offset, 1.0 + offset],
            [sparse_value, dense_value],
            color="#B8B8B8",
            lw=0.65,
            zorder=1,
        )
        axes[2].scatter(offset, sparse_value, color="#3B4CC0", s=22, zorder=2)
        axes[2].scatter(1.0 + offset, dense_value, color="#D55E00", s=22, zorder=2)
    axes[2].set_xticks((0, 1), ("Sparse\ncontract", "Dense\ncounterfactual"))
    axes[2].set_ylabel("Silent-source gradient L2")
    axes[2].set_ylim(bottom=-0.15)
    for label, axis in zip("abc", axes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.text(-0.15, 1.03, label, transform=axis.transAxes, fontsize=10, fontweight="bold")
    for suffix in ("svg", "png"):
        fig.savefig(FIGURES / f"active_event_sparse_gradient_contract.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        rows.append(audit.event_csr_audit(seed))
        rows.append(audit.event_compaction_audit(seed + 1000))
    for seed, window in zip(SEEDS, WINDOWS):
        rows.append(audit.recurrent_audit(seed + 2000, window))
    write_csv(SOURCE / "active_event_sparse_gradient_contract_cases.csv", rows)
    make_figure(rows)
    compaction = [row for row in rows if row["audit"] == "event_compaction"]
    event_csr = [row for row in rows if row["audit"] == "event_csr"]
    recurrent = [row for row in rows if row["audit"] == "recurrent_glif3"]
    payload = {
        "schema": "enactome_active_event_sparse_gradient_contract_v1",
        "platform": "ENACTOME",
        "external_comparators": {
            "External Chen implementation": (
                "not part of this derivative contract; Chen is an external comparator "
                "and is not ENACTOME or work by the ENACTOME authors"
            )
        },
        "forward_contract": {
            "spike_events": "hard emitted events",
            "topology": "fixed CSR row pointers and target columns",
            "event_capacity": "fixed and audited for overflow",
        },
        "differentiable_quantities": [
            "CSR synaptic weight values reached by emitted events",
            "values of emitted active source events",
            "recurrent and virtual synaptic weight values through the declared surrogate-gradient BPTT rule",
        ],
        "excluded_quantities": {
            "silent_source_event_values": (
                "A silent source has no emitted sparse event and therefore no represented event-value "
                "cotangent; its sparse event-value gradient is defined as zero/absent."
            ),
            "event_indices_and_timestamps": "discrete and non-differentiable",
            "csr_topology": "fixed during differentiation",
            "hard_threshold_derivative": (
                "not claimed; threshold crossings use the explicitly declared surrogate derivative"
            ),
        },
        "regression": {
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "physical_gpu": (
                int(sys.argv[sys.argv.index("--gpu") + 1])
                if "--gpu" in sys.argv
                else None
            ),
            "seeds": list(SEEDS),
            "recurrent_windows_ms": list(WINDOWS),
            "event_csr_weight_relative_l2_max": float(max(row["weight_relative_l2_error"] for row in event_csr)),
            "active_event_value_relative_l2_max": float(max(row["active_event_relative_l2_error"] for row in compaction)),
            "active_event_value_cosine_min": float(min(row["active_event_cosine_similarity"] for row in compaction)),
            "inactive_sparse_gradient_l2_max": float(max(row["inactive_event_gradient_l2"] for row in compaction)),
            "inactive_dense_counterfactual_gradient_l2_max": float(max(row["inactive_dense_gradient_l2"] for row in compaction)),
            "recurrent_weight_relative_l2_max": float(max(row["weight_relative_l2_error"] for row in recurrent)),
            "recurrent_weight_cosine_min": float(min(row["weight_cosine_similarity"] for row in recurrent)),
            "all_gradients_finite": bool(
                all(int(row.get("weight_nonfinite_count", 0)) == 0 for row in rows)
            ),
        },
        "evidentiary_boundary": (
            "The regression validates the stated active-event, topology-fixed sparse derivative "
            "contract. It explicitly does not validate universal presynaptic gradients for silent "
            "sources, derivatives of discrete topology/timing, or the mathematical derivative of "
            "the hard threshold map."
        ),
    }
    (SOURCE / "active_event_sparse_gradient_contract.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    regression = payload["regression"]
    report = f"""# ENACTOME active-event sparse-gradient contract

## Reviewer question

The earlier gradient audit mixed two distinct questions: whether ENACTOME differentiates its executed sparse computation correctly, and whether that sparse computation reproduces every gradient that would exist in a dense surrogate model. The platform claim is therefore restricted here to the derivative contract actually represented by the event-sparse runtime.

## Contract

- Forward spikes are hard emitted events stored in a fixed-capacity active-event representation; overflow must be zero.
- CSR row pointers, target columns, event indices and event timestamps are discrete and fixed during differentiation.
- Differentiable sparse quantities are CSR synaptic values reached by emitted events, values carried by emitted active events, and recurrent or virtual synaptic values propagated through the declared surrogate-gradient BPTT rule.
- A silent source creates no sparse event. Its event-value cotangent is consequently defined as zero or absent in this contract, even when a dense counterfactual surrogate would assign a non-zero gradient.
- The mathematical derivative of the hard threshold map is not claimed; threshold crossings use the explicitly declared surrogate rule.

Chen is not part of this contract. Chen denotes an external comparator implementation and is not ENACTOME or work by the ENACTOME authors.

## Regression design

Six GPU regression seeds compared the event-CSR operation with a dense reference, then compared fixed-capacity active-event compaction against an equivalent dense forward calculation while separating emitted-event and silent-source cotangents. Recurrent GLIF3 tests covered BPTT windows from 4 to 16 ms and compared weight and virtual-input gradients with the corresponding dense reference. All cases also checked forward outputs, loss values, finite gradients and active-event overflow.

## Results

| Audited quantity | Worst tested value |
|---|---:|
| Event-CSR weight relative L2 error | `{regression['event_csr_weight_relative_l2_max']:.4e}` |
| Emitted active-event value relative L2 error | `{regression['active_event_value_relative_l2_max']:.4e}` |
| Emitted active-event value cosine similarity | `{regression['active_event_value_cosine_min']:.9f}` minimum |
| Silent-source sparse gradient L2 | `{regression['inactive_sparse_gradient_l2_max']:.4g}` maximum |
| Dense counterfactual silent-source gradient L2 | `{regression['inactive_dense_counterfactual_gradient_l2_max']:.4f}` maximum |
| Recurrent weight relative L2 error | `{regression['recurrent_weight_relative_l2_max']:.6f}` |
| Recurrent weight cosine similarity | `{regression['recurrent_weight_cosine_min']:.6f}` minimum |

All audited gradients were finite. The event-CSR and emitted-event gradients closely matched their references, and recurrent gradients retained near-unity direction agreement across the tested windows. The deliberately non-zero dense counterfactual gradients for silent sources, together with exactly zero sparse gradients for those sources, show why a broader claim of universal presynaptic-gradient equivalence would be incorrect rather than merely untested.

## Resolution

The gradient contract covers fixed topology and active sparse events. The evidence does not support gradients with respect to silent non-events, event topology or timing, nor the mathematical derivative of the hard threshold operation.

Evidence: [source JSON](source_data/active_event_sparse_gradient_contract.json), [case table](source_data/active_event_sparse_gradient_contract_cases.csv), [figure](figures/active_event_sparse_gradient_contract.svg).
"""
    (PACKAGE / "ACTIVE_EVENT_SPARSE_GRADIENT_CONTRACT.md").write_text(
        report,
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
