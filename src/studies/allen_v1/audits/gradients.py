#!/usr/bin/env python3
"""Compare event-CSR and recurrent GLIF3 gradients with independent dense JAX
implementations.

Use central finite differences only for smooth subthreshold dynamics, not hard-threshold
surrogate gradients.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/enactome_mplconfig")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


from enactome.paths import OUTPUTS

import jax
import jax.numpy as jnp

from enactome.core import (
    CSRSpec,
    GlifConstants,
    ProcessedConnectivityData,
    ProcessedGLIF3NetworkData,
    ProcessedPopulationData,
    SimulationSpec,
    SynapseParams,
    WindowBatch,
)
from enactome.dynamics import (
    apply_event_csr,
    build_events_with_source_grad,
    compute_glif_constants,
    glif_step,
    initial_feature_state,
    simulate_activity_features,
)


PACKAGE = OUTPUTS / "audits"
SOURCE = PACKAGE / "source_data"
FIGURES = PACKAGE / "figures"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
        }
    )


def dense_to_csr(matrix: np.ndarray) -> CSRSpec:
    matrix = np.asarray(matrix, dtype=np.float32)
    rows, cols = np.nonzero(matrix)
    order = np.lexsort((cols, rows))
    rows = rows[order]
    cols = cols[order]
    values = matrix[rows, cols]
    counts = np.bincount(rows, minlength=matrix.shape[0]).astype(np.int64)
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    return CSRSpec(
        indptr=jnp.asarray(indptr, dtype=jnp.int32),
        cols=jnp.asarray(cols.astype(np.int32), dtype=jnp.int32),
        shape=(int(matrix.shape[0]), int(matrix.shape[1])),
        data=jnp.asarray(values, dtype=jnp.float32),
    )


def dense_from_csr_values(values: jnp.ndarray, csr: CSRSpec) -> jnp.ndarray:
    row_counts = jnp.diff(csr.indptr)
    rows = jnp.repeat(
        jnp.arange(int(csr.shape[0]), dtype=jnp.int32),
        row_counts,
        total_repeat_length=int(csr.cols.size),
    )
    matrix = jnp.zeros(csr.shape, dtype=values.dtype)
    return matrix.at[rows, csr.cols].set(values)


def vector_metrics(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float64).ravel()
    estimate = np.asarray(estimate, dtype=np.float64).ravel()
    finite = np.isfinite(reference) & np.isfinite(estimate)
    if not np.all(finite):
        return {
            "relative_l2_error": float("inf"),
            "cosine_similarity": float("nan"),
            "max_absolute_error": float("inf"),
            "sign_agreement": 0.0,
            "nonfinite_count": int(np.count_nonzero(~finite)),
        }
    delta = estimate - reference
    ref_norm = float(np.linalg.norm(reference))
    est_norm = float(np.linalg.norm(estimate))
    cosine = (
        float(np.dot(reference, estimate) / (ref_norm * est_norm))
        if ref_norm > 0.0 and est_norm > 0.0
        else float(ref_norm == est_norm)
    )
    informative = (np.abs(reference) + np.abs(estimate)) > 1e-10
    sign_agreement = (
        float(np.mean(np.sign(reference[informative]) == np.sign(estimate[informative])))
        if np.any(informative)
        else 1.0
    )
    return {
        "relative_l2_error": float(np.linalg.norm(delta) / max(ref_norm, 1e-12)),
        "cosine_similarity": cosine,
        "max_absolute_error": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "sign_agreement": sign_agreement,
        "nonfinite_count": 0,
    }


def make_constants(num_neurons: int, num_receptors: int, recurrent_delay: int, virtual_delay: int) -> GlifConstants:
    n = int(num_neurons)
    r = int(num_receptors)
    population = ProcessedPopulationData(
        num_neurons=n,
        param_arrays={
            "V_m": np.linspace(-66.0, -62.0, n, dtype=np.float32),
            "V_th": np.linspace(-52.0, -48.0, n, dtype=np.float32),
            "g": np.linspace(4.0, 7.0, n, dtype=np.float32),
            "E_L": np.linspace(-68.0, -64.0, n, dtype=np.float32),
            "C_m": np.linspace(90.0, 150.0, n, dtype=np.float32),
            "V_reset": np.linspace(-68.0, -64.0, n, dtype=np.float32),
            "t_ref": np.linspace(2.0, 3.0, n, dtype=np.float32),
        },
        asc_arrays={
            "asc_init": np.zeros((2, n), dtype=np.float32),
            "asc_amps": np.stack(
                (
                    np.linspace(-8.0, -18.0, n, dtype=np.float32),
                    np.linspace(-25.0, -55.0, n, dtype=np.float32),
                )
            ),
            "asc_decay": np.broadcast_to(
                np.asarray([[0.003], [0.03]], dtype=np.float32),
                (2, n),
            ).copy(),
        },
        tau_syn_array=np.stack(
            [np.linspace(3.0 + idx, 6.0 + idx, n, dtype=np.float32) for idx in range(r)]
        ),
    )
    connectivity = ProcessedConnectivityData(
        num_neurons=n,
        num_receptors=r,
        recurrent_max_delay=int(recurrent_delay),
        virtual_max_delay=int(virtual_delay),
        csr_triplets={},
        virtual_csr_triplets={},
        virtual_id_list=[],
    )
    return compute_glif_constants(
        ProcessedGLIF3NetworkData(
            population=population,
            connectivity=connectivity,
            virtual_population=None,
        ),
        dt_ms=1.0,
    )


def build_synthetic_case(seed: int, steps: int) -> dict:
    rng = np.random.default_rng(int(seed))
    n = 8
    receptors = 2
    recurrent_delay = 2
    virtual_delay = 1
    virtual_sources = 4
    constants = make_constants(n, receptors, recurrent_delay, virtual_delay)
    n_rows = recurrent_delay * n + virtual_delay * virtual_sources
    n_cols = receptors * n
    matrix = np.zeros((n_rows, n_cols), dtype=np.float32)

    for delay in range(recurrent_delay):
        for source in range(n):
            targets = rng.choice(n, size=3, replace=False)
            receptor = int(rng.integers(0, receptors))
            signs = np.where(source < 6, 1.0, -1.0)
            matrix[delay * n + source, receptor * n + targets] = (
                signs * rng.uniform(35.0, 130.0, size=targets.size)
            )
    virtual_base = recurrent_delay * n
    for source in range(virtual_sources):
        targets = rng.choice(n, size=5, replace=False)
        receptor = source % receptors
        matrix[virtual_base + source, receptor * n + targets] = rng.uniform(
            260.0, 760.0, size=targets.size
        )

    csr = dense_to_csr(matrix)
    virtual = np.zeros((int(steps), virtual_sources), dtype=np.float32)
    for step in range(int(steps)):
        probability = 0.38 if step % 3 else 0.62
        virtual[step] = (rng.random(virtual_sources) < probability).astype(np.float32)
    # Ensure at least one strong early drive and a nonempty late window.
    virtual[0, :2] = 1.0
    virtual[-1, -2:] = 1.0

    capacity = 64
    event_indices = np.full((1, int(steps) + 1, capacity), -1, dtype=np.int32)
    event_weights = np.zeros((1, int(steps) + 1, capacity), dtype=np.float32)
    row_counts = np.zeros((1, int(steps) + 1), dtype=np.int32)
    for step in range(int(steps)):
        active = np.flatnonzero(virtual[step] > 0.0)
        event_indices[0, step, : active.size] = active
        event_weights[0, step, : active.size] = virtual[step, active]
        row_counts[0, step] = active.size
    batch = WindowBatch(
        event_indices=jnp.asarray(event_indices),
        event_weights=jnp.asarray(event_weights),
        row_counts=jnp.asarray(row_counts),
    )
    spec = SimulationSpec(
        csr_shape=csr.shape,
        csr_indptr=csr.indptr,
        csr_cols=csr.cols,
        num_virtual_sources=virtual_sources,
        sample_neuron_indices=jnp.arange(n, dtype=jnp.int32),
        frame_step_index=jnp.zeros((int(steps),), dtype=jnp.int32),
        frame_counts=jnp.asarray([float(steps)], dtype=jnp.float32),
        total_steps=int(steps),
        warmup_steps=0,
        frames_per_window=1,
        temporal_context_bins=1,
        rate_filter_alpha=float(np.exp(-1.0 / 12.0)),
        dt_sec=0.001,
        rate_scale=100.0,
        max_events=capacity,
        edge_block_size=32,
        propagate_event_gradients=True,
        event_gradient_scale=1.0,
        event_gradient_clip=0.0,
        surrogate_gradient_scale=0.3,
        detach_at_warmup=False,
        bptt_truncate_steps=0,
    )
    return {
        "constants": constants,
        "csr": csr,
        "matrix": matrix,
        "virtual": jnp.asarray(virtual),
        "batch": batch,
        "spec": spec,
        "n": n,
        "receptors": receptors,
        "recurrent_delay": recurrent_delay,
        "virtual_delay": virtual_delay,
        "virtual_sources": virtual_sources,
    }


def dense_simulation(weights: jnp.ndarray, case: dict):
    constants = case["constants"]
    spec = case["spec"]
    n = int(case["n"])
    receptors = int(case["receptors"])
    recurrent_delay = int(case["recurrent_delay"])
    virtual_delay = int(case["virtual_delay"])
    virtual_sources = int(case["virtual_sources"])
    dense_w = dense_from_csr_values(weights, case["csr"])
    state = initial_feature_state(constants, spec, batch_size=1)
    spike_history = jnp.zeros((recurrent_delay, 1, n), dtype=jnp.float32)
    virtual_history = jnp.zeros((virtual_delay, 1, virtual_sources), dtype=jnp.float32)
    rate_acc = jnp.zeros((1, n), dtype=jnp.float32)
    membrane_acc = jnp.zeros((1, n), dtype=jnp.float32)
    spike_sum = jnp.asarray(0.0, dtype=jnp.float32)

    def body(carry, step):
        state, spike_history, virtual_history, rate_acc, membrane_acc, spike_sum = carry
        rec_sources = spike_history.reshape((1, recurrent_delay * n))
        virt_sources = virtual_history.reshape((1, virtual_delay * virtual_sources))
        source_vector = jnp.concatenate((rec_sources, virt_sources), axis=1)
        syn = (source_vector @ dense_w).reshape((1, receptors, n))
        state, spikes = glif_step(
            constants,
            state,
            syn,
            surrogate_gradient_scale=spec.surrogate_gradient_scale,
        )
        spike_history = jnp.concatenate((spikes[None, ...], spike_history[:-1]), axis=0)
        current_virtual = case["virtual"][step][None, :]
        virtual_history = jnp.concatenate((current_virtual[None, ...], virtual_history[:-1]), axis=0)
        spike_rates = spikes / spec.dt_sec
        updated_trace = (
            spec.rate_filter_alpha * state["rate_trace"]
            + (1.0 - spec.rate_filter_alpha) * spike_rates
        )
        state = dict(state)
        state["rate_trace"] = updated_trace
        rate_acc = rate_acc + updated_trace
        rest = constants.e_l_t[None, :]
        threshold = constants.v_th_t[None, :]
        membrane = (state["v"] - rest) / jnp.maximum(jnp.abs(threshold - rest), 1e-8)
        membrane_acc = membrane_acc + membrane
        spike_sum = spike_sum + jnp.sum(spikes)
        return (state, spike_history, virtual_history, rate_acc, membrane_acc, spike_sum), None

    final, _ = jax.lax.scan(
        body,
        (state, spike_history, virtual_history, rate_acc, membrane_acc, spike_sum),
        jnp.arange(spec.total_steps, dtype=jnp.int32),
    )
    _, _, _, rate_acc, membrane_acc, spike_sum = final
    features = rate_acc / float(spec.total_steps) / spec.rate_scale
    membrane_features = membrane_acc / float(spec.total_steps)
    return features, membrane_features, spike_sum


def simulation_loss_pallas(weights: jnp.ndarray, case: dict):
    result = simulate_activity_features(
        SynapseParams(weights=weights),
        case["constants"],
        case["spec"],
        case["batch"],
    )
    loss = (
        jnp.mean(jnp.square(result.features))
        + 0.1 * jnp.mean(jnp.square(result.membrane_features))
        + 1e-4 * result.network_spike_sum
    )
    return loss, result


def simulation_loss_dense(weights: jnp.ndarray, case: dict):
    features, membrane, spike_sum = dense_simulation(weights, case)
    return (
        jnp.mean(jnp.square(features))
        + 0.1 * jnp.mean(jnp.square(membrane))
        + 1e-4 * spike_sum
    ), (features, membrane, spike_sum)


def event_csr_audit(seed: int) -> dict:
    rng = np.random.default_rng(int(seed))
    rows = 11
    cols = 13
    batch_size = 2
    matrix = np.zeros((rows, cols), dtype=np.float32)
    for row in range(rows):
        targets = rng.choice(cols, size=4, replace=False)
        matrix[row, targets] = rng.normal(0.0, 0.8, size=targets.size)
    csr = dense_to_csr(matrix)
    max_events = 32
    event_batch = np.full((max_events,), -1, dtype=np.int32)
    event_row = np.full((max_events,), -1, dtype=np.int32)
    event_value = np.zeros((max_events,), dtype=np.float32)
    event_count = 14
    event_batch[:event_count] = rng.integers(0, batch_size, size=event_count)
    event_row[:event_count] = rng.integers(0, rows, size=event_count)
    event_value[:event_count] = rng.uniform(0.1, 1.2, size=event_count)
    target = jnp.asarray(rng.normal(size=(batch_size, cols)), dtype=jnp.float32)

    eb = jnp.asarray(event_batch)
    er = jnp.asarray(event_row)
    ec = jnp.asarray(event_count, dtype=jnp.int32)
    ev0 = jnp.asarray(event_value)
    w0 = csr.data

    def kernel_loss(w, ev):
        y = apply_event_csr(
            eb,
            er,
            ev,
            ec,
            w,
            csr.indptr,
            csr.cols,
            (batch_size, cols),
            max_events,
            16,
        )
        return jnp.sum(jnp.sin(y) * target)

    def dense_loss(w, ev):
        dense = dense_from_csr_values(w, csr)
        valid = jnp.arange(max_events) < ec
        safe_b = jnp.where(valid, eb, 0)
        safe_r = jnp.where(valid, er, 0)
        values = jnp.where(valid, ev, 0.0)
        y = jnp.zeros((batch_size, cols), dtype=w.dtype)
        y = y.at[safe_b].add(values[:, None] * dense[safe_r])
        return jnp.sum(jnp.sin(y) * target)

    kernel_value, kernel_grads = jax.value_and_grad(kernel_loss, argnums=(0, 1))(w0, ev0)
    dense_value, dense_grads = jax.value_and_grad(dense_loss, argnums=(0, 1))(w0, ev0)
    weight_metrics = vector_metrics(np.asarray(dense_grads[0]), np.asarray(kernel_grads[0]))
    event_metrics = vector_metrics(
        np.asarray(dense_grads[1])[:event_count],
        np.asarray(kernel_grads[1])[:event_count],
    )
    return {
        "audit": "event_csr",
        "seed": int(seed),
        "window_steps": 1,
        "loss_abs_difference": float(abs(float(kernel_value) - float(dense_value))),
        "forward_spike_count": 0.0,
        **{f"weight_{k}": v for k, v in weight_metrics.items()},
        **{f"event_{k}": v for k, v in event_metrics.items()},
    }


def event_compaction_audit(seed: int) -> dict:
    rng = np.random.default_rng(int(seed))
    batch_size, sources, targets = 2, 12, 9
    dense = rng.normal(0.0, 0.5, size=(sources, targets)).astype(np.float32)
    dense[np.abs(dense) < 0.22] = 0.0
    csr = dense_to_csr(dense)
    source0 = (rng.random((batch_size, sources)) < 0.42).astype(np.float32)
    source0[:, :2] = 1.0
    source0 = jnp.asarray(source0)
    target = jnp.asarray(rng.normal(size=(batch_size, targets)), dtype=jnp.float32)
    max_events = 64

    def event_loss(w, source):
        eb, er, ev, ec = build_events_with_source_grad(
            source,
            max_events=max_events,
            gradient_scale=1.0,
            gradient_clip=0.0,
        )
        y = apply_event_csr(
            eb,
            er,
            ev,
            ec,
            w,
            csr.indptr,
            csr.cols,
            (batch_size, targets),
            max_events,
            16,
        )
        return jnp.sum(jnp.tanh(y) * target)

    def dense_loss(w, source):
        y = source @ dense_from_csr_values(w, csr)
        return jnp.sum(jnp.tanh(y) * target)

    event_value, event_grads = jax.value_and_grad(event_loss, argnums=(0, 1))(csr.data, source0)
    dense_value, dense_grads = jax.value_and_grad(dense_loss, argnums=(0, 1))(csr.data, source0)
    weight_metrics = vector_metrics(np.asarray(dense_grads[0]), np.asarray(event_grads[0]))
    source_metrics = vector_metrics(np.asarray(dense_grads[1]), np.asarray(event_grads[1]))
    active = np.asarray(source0) > 0.0
    active_metrics = vector_metrics(
        np.asarray(dense_grads[1])[active],
        np.asarray(event_grads[1])[active],
    )
    inactive_dense_norm = float(np.linalg.norm(np.asarray(dense_grads[1])[~active]))
    inactive_event_norm = float(np.linalg.norm(np.asarray(event_grads[1])[~active]))
    return {
        "audit": "event_compaction",
        "seed": int(seed),
        "window_steps": 1,
        "loss_abs_difference": float(abs(float(event_value) - float(dense_value))),
        "forward_spike_count": float(np.sum(np.asarray(source0))),
        **{f"weight_{k}": v for k, v in weight_metrics.items()},
        **{f"event_{k}": v for k, v in source_metrics.items()},
        **{f"active_event_{k}": v for k, v in active_metrics.items()},
        "inactive_dense_gradient_l2": inactive_dense_norm,
        "inactive_event_gradient_l2": inactive_event_norm,
    }


def recurrent_audit(seed: int, steps: int) -> dict:
    case = build_synthetic_case(seed, steps)
    weights = case["csr"].data
    (pallas_loss, pallas_result), pallas_grad = jax.value_and_grad(
        simulation_loss_pallas,
        has_aux=True,
    )(weights, case)
    (dense_loss, dense_aux), dense_grad = jax.value_and_grad(
        simulation_loss_dense,
        has_aux=True,
    )(weights, case)
    metrics = vector_metrics(np.asarray(dense_grad), np.asarray(pallas_grad))
    recurrent_nnz = int(np.asarray(case["csr"].indptr)[case["recurrent_delay"] * case["n"]])
    rec_metrics = vector_metrics(
        np.asarray(dense_grad)[:recurrent_nnz],
        np.asarray(pallas_grad)[:recurrent_nnz],
    )
    virt_metrics = vector_metrics(
        np.asarray(dense_grad)[recurrent_nnz:],
        np.asarray(pallas_grad)[recurrent_nnz:],
    )
    dense_features, dense_membrane, dense_spike_sum = dense_aux
    return {
        "audit": "recurrent_glif3",
        "seed": int(seed),
        "window_steps": int(steps),
        "loss_abs_difference": float(abs(float(pallas_loss) - float(dense_loss))),
        "forward_spike_count": float(pallas_result.network_spike_sum),
        "dense_forward_spike_count": float(dense_spike_sum),
        "feature_max_abs_difference": float(
            np.max(np.abs(np.asarray(pallas_result.features[0]) - np.asarray(dense_features)))
        ),
        "membrane_max_abs_difference": float(
            np.max(
                np.abs(
                    np.asarray(pallas_result.membrane_features[0])
                    - np.asarray(dense_membrane)
                )
            )
        ),
        **{f"weight_{k}": v for k, v in metrics.items()},
        **{f"recurrent_{k}": v for k, v in rec_metrics.items()},
        **{f"virtual_{k}": v for k, v in virt_metrics.items()},
        "event_relative_l2_error": float("nan"),
        "event_cosine_similarity": float("nan"),
        "event_max_absolute_error": float("nan"),
        "event_sign_agreement": float("nan"),
        "event_nonfinite_count": 0,
    }


def finite_difference_audit() -> dict:
    constants = make_constants(1, 1, 1, 1)
    state0 = {
        "v": jnp.asarray([[-0.15]], dtype=jnp.float32),
        "ref_count": jnp.zeros((1, 1), dtype=jnp.float32),
        "asc": jnp.zeros((2, 1, 1), dtype=jnp.float32),
        "syn_y1": jnp.zeros((1, 1, 1), dtype=jnp.float32),
        "syn_y2": jnp.zeros((1, 1, 1), dtype=jnp.float32),
    }

    def loss(scale):
        state = state0
        spike_total = jnp.asarray(0.0, dtype=jnp.float32)
        for step in range(6):
            drive = jnp.asarray([[7.5 + 0.4 * step]], dtype=jnp.float32) * scale
            state, spikes = glif_step(
                constants,
                state,
                jnp.zeros((1, 1, 1), dtype=jnp.float32),
                membrane_input=drive,
                # Use zero surrogate scale for finite differences of the smooth subthreshold map.
                surrogate_gradient_scale=0.0,
            )
            spike_total = spike_total + jnp.sum(spikes)
        return jnp.sum(jnp.square(state["v"] + 0.2)), spike_total

    theta = jnp.asarray(0.35, dtype=jnp.float32)
    (value, spike_total), autodiff = jax.value_and_grad(loss, has_aux=True)(theta)
    # Choose a float32-resolvable perturbation and check both trajectories remain subthreshold.
    eps = 2.0e-2
    plus, plus_spikes = loss(theta + eps)
    minus, minus_spikes = loss(theta - eps)
    finite_difference = (float(plus) - float(minus)) / (2.0 * eps)
    relative = abs(float(autodiff) - finite_difference) / max(abs(finite_difference), 1e-12)
    return {
        "audit": "subthreshold_finite_difference",
        "seed": 0,
        "window_steps": 6,
        "loss_abs_difference": 0.0,
        "forward_spike_count": float(spike_total),
        "finite_difference_plus_spikes": float(plus_spikes),
        "finite_difference_minus_spikes": float(minus_spikes),
        "autodiff_gradient": float(autodiff),
        "finite_difference_gradient": float(finite_difference),
        "finite_difference_relative_error": float(relative),
        "weight_relative_l2_error": float(relative),
        "weight_cosine_similarity": 1.0 if np.sign(float(autodiff)) == np.sign(finite_difference) else -1.0,
        "weight_max_absolute_error": float(abs(float(autodiff) - finite_difference)),
        "weight_sign_agreement": float(np.sign(float(autodiff)) == np.sign(finite_difference)),
        "weight_nonfinite_count": int(not np.isfinite(float(autodiff))),
        "event_relative_l2_error": float("nan"),
        "event_cosine_similarity": float("nan"),
        "event_max_absolute_error": float("nan"),
        "event_sign_agreement": float("nan"),
        "event_nonfinite_count": 0,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_figure(rows: list[dict]) -> None:
    recurrent = [row for row in rows if row["audit"] == "recurrent_glif3"]
    event_csr = [row for row in rows if row["audit"] == "event_csr"]
    compaction = [row for row in rows if row["audit"] == "event_compaction"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    rng = np.random.default_rng(20260802)
    blue = "#3B4CC0"
    teal = "#2A9D8F"
    orange = "#D55E00"
    ax = axes[0]
    x = np.arange(len(recurrent))
    values = np.asarray(
        [max(row["weight_relative_l2_error"], 1e-8) for row in recurrent],
        dtype=np.float64,
    )
    ax.scatter(
        x,
        values,
        color=blue,
        s=25,
        zorder=3,
    )
    ax.vlines(x, 1e-8, values, color=blue, lw=1.0, alpha=0.7)
    ax.set_yscale("log")
    ax.set_ylim(5e-9, 1e-1)
    ax.set_xticks(x, [f"{row['window_steps']} ms\nseed {row['seed']}" for row in recurrent])
    ax.set_ylabel("Recurrent gradient relative L2 error")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ECECEC", lw=0.5)

    ax = axes[1]
    labels = ["Event CSR\nweights", "Compaction\nweights", "Active-event\nsources"]
    groups = [
        [r["weight_relative_l2_error"] for r in event_csr],
        [r["weight_relative_l2_error"] for r in compaction],
        [r["active_event_relative_l2_error"] for r in compaction],
    ]
    for position, (group, color) in enumerate(zip(groups, (blue, teal, orange))):
        group_values = np.maximum(np.asarray(group, dtype=np.float64), 1e-8)
        jitter = rng.uniform(-0.08, 0.08, size=group_values.size)
        ax.scatter(
            position + jitter,
            group_values,
            color=color,
            s=22,
            linewidth=0,
            zorder=3,
        )
        median = float(np.median(group_values))
        ax.plot(
            [position - 0.14, position + 0.14],
            [median, median],
            color="#1A1A1A",
            lw=1.1,
            zorder=4,
        )
    ax.set_yscale("log")
    ax.set_ylim(5e-8, 1e-3)
    ax.set_xticks(np.arange(len(groups)), labels)
    ax.set_ylabel("Custom-VJP relative L2 error")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ECECEC", lw=0.5)

    ax = axes[2]
    labels = ["Event CSR\nweights", "Active-event\nsources", "Recurrent\nGLIF3"]
    groups = [
        [r["weight_cosine_similarity"] for r in event_csr],
        [r["active_event_cosine_similarity"] for r in compaction],
        [r["weight_cosine_similarity"] for r in recurrent],
    ]
    for position, (group, color) in enumerate(zip(groups, (blue, orange, teal))):
        group_values = np.asarray(group, dtype=np.float64)
        jitter = rng.uniform(-0.08, 0.08, size=group_values.size)
        ax.scatter(
            position + jitter,
            group_values,
            color=color,
            s=22,
            linewidth=0,
            zorder=3,
        )
        median = float(np.median(group_values))
        ax.plot(
            [position - 0.14, position + 0.14],
            [median, median],
            color="#1A1A1A",
            lw=1.1,
            zorder=4,
        )
    ax.set_xticks(np.arange(len(groups)), labels)
    ax.set_ylim(0.9997, 1.00002)
    ax.set_ylabel("Gradient cosine similarity")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ECECEC", lw=0.5)

    for label, ax in zip("abc", axes):
        ax.text(-0.18, 1.03, label, transform=ax.transAxes, fontsize=10, fontweight="bold")
    for suffix in ("svg", "png"):
        fig.savefig(FIGURES / f"gradient_correctness_audit.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--seeds", default="11,29,47")
    parser.add_argument("--windows", default="4,8,12")
    args = parser.parse_args()
    del args.gpu
    SOURCE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    configure_style()
    seeds = [int(value) for value in args.seeds.split(",") if value]
    windows = [int(value) for value in args.windows.split(",") if value]
    rows: list[dict] = []
    for seed in seeds:
        rows.append(event_csr_audit(seed))
        rows.append(event_compaction_audit(seed + 1000))
    for seed, steps in zip(seeds, windows):
        rows.append(recurrent_audit(seed + 2000, steps))
    rows.append(finite_difference_audit())
    write_csv(SOURCE / "gradient_correctness_cases.csv", rows)
    make_figure(rows)

    recurrent = [row for row in rows if row["audit"] == "recurrent_glif3"]
    summary = {
        "schema": "enactome_gradient_correctness_v1",
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "event_csr_cases": len([r for r in rows if r["audit"] == "event_csr"]),
        "event_compaction_cases": len([r for r in rows if r["audit"] == "event_compaction"]),
        "recurrent_cases": len(recurrent),
        "recurrent_relative_l2_error_max": float(
            max(row["weight_relative_l2_error"] for row in recurrent)
        ),
        "recurrent_cosine_similarity_min": float(
            min(row["weight_cosine_similarity"] for row in recurrent)
        ),
        "recurrent_max_absolute_error_max": float(
            max(row["weight_max_absolute_error"] for row in recurrent)
        ),
        "recurrent_nonfinite_total": int(
            sum(row["weight_nonfinite_count"] for row in recurrent)
        ),
        "event_csr_relative_l2_error_max": float(
            max(
                row["weight_relative_l2_error"]
                for row in rows
                if row["audit"] == "event_csr"
            )
        ),
        "event_compaction_source_relative_l2_error_max": float(
            max(
                row["event_relative_l2_error"]
                for row in rows
                if row["audit"] == "event_compaction"
            )
        ),
        "event_compaction_active_source_relative_l2_error_max": float(
            max(
                row["active_event_relative_l2_error"]
                for row in rows
                if row["audit"] == "event_compaction"
            )
        ),
        "event_compaction_inactive_dense_gradient_l2_max": float(
            max(
                row["inactive_dense_gradient_l2"]
                for row in rows
                if row["audit"] == "event_compaction"
            )
        ),
        "subthreshold_finite_difference_relative_error": float(
            next(
                row["finite_difference_relative_error"]
                for row in rows
                if row["audit"] == "subthreshold_finite_difference"
            )
        ),
        "interpretive_boundary": (
            "Finite differences test only a no-threshold-crossing continuous voltage loss. "
            "Surrogate gradients through hard spikes are validated against an independent "
            "dense implementation using the same declared surrogate rule. Event compaction "
            "can propagate source gradients only for emitted events; the audit therefore "
            "reports active-source agreement and the omitted silent-source dense gradient "
            "separately rather than describing the sparse source gradient as universally exact."
        ),
    }
    (SOURCE / "gradient_correctness_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
