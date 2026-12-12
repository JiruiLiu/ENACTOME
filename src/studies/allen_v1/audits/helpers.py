"""Reference helpers for the JAX/Pallas CSR simulator."""

from __future__ import annotations

from enactome.precision import FLOAT_DTYPE

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


from enactome.paths import PACKAGE_ROOT as ROOT, ALLEN_ROOT

import enactome.api as glif3  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


PARAM_KEYS = ("V_m", "V_th", "g", "E_L", "C_m", "V_reset", "t_ref")
ASC_KEYS = ("asc_init", "asc_decay", "asc_amps")


def _plt():
    import matplotlib.pyplot as plt

    return plt


def resolve_allen_param_dir(param_dir: str | Path) -> Path:
    requested = Path(param_dir).expanduser()
    if not requested.is_absolute():
        requested = (Path.cwd() / requested).resolve()
    if requested.exists():
        return requested
    default_dir = ALLEN_ROOT / "components" / "cell_models" / "nest_models"
    if default_dir.exists():
        return default_dir
    raise FileNotFoundError(f"Cannot find Allen GLIF parameter directory: {param_dir}")


def load_all_allen_params(param_dir: str | Path) -> Tuple[List[Path], List[Dict[str, Any]]]:
    resolved = resolve_allen_param_dir(param_dir)
    files = sorted(resolved.glob("*_glif_psc.json"))
    if not files:
        raise FileNotFoundError(f"No *_glif_psc.json files under {resolved}")
    params: List[Dict[str, Any]] = []
    for path in files:
        item = json.loads(path.read_text(encoding="utf-8"))
        item["__name__"] = path.stem.replace("_glif_psc", "")
        params.append(item)
    return files, params


def load_first_allen_params() -> Dict[str, Any]:
    _, params = load_all_allen_params(ALLEN_ROOT / "components/cell_models/nest_models")
    return params[0]


def _padded_tau_syn(params: Dict[str, Any], num_receptors: int) -> np.ndarray:
    tau_syn = np.asarray(params["tau_syn"], dtype=FLOAT_DTYPE)
    if tau_syn.shape[0] < num_receptors:
        tau_syn = np.pad(tau_syn, (0, num_receptors - tau_syn.shape[0]), mode="edge")
    return tau_syn[:num_receptors].astype(FLOAT_DTYPE, copy=False)


def processed_from_param_list(
    params_list: Sequence[Dict[str, Any]],
    *,
    num_receptors: int = 4,
) -> glif3.ProcessedGLIF3NetworkData:
    if not params_list:
        raise ValueError("params_list must not be empty.")
    param_arrays = {
        key: np.asarray([float(params[key]) for params in params_list], dtype=FLOAT_DTYPE)
        for key in PARAM_KEYS
    }
    asc_arrays = {
        key: np.stack([np.asarray(params[key], dtype=FLOAT_DTYPE) for params in params_list], axis=1)
        for key in ASC_KEYS
    }
    tau_syn_array = np.stack(
        [_padded_tau_syn(params, num_receptors) for params in params_list],
        axis=1,
    ).astype(FLOAT_DTYPE, copy=False)
    population = glif3.ProcessedPopulationData(
        num_neurons=len(params_list),
        param_arrays=param_arrays,
        asc_arrays=asc_arrays,
        tau_syn_array=tau_syn_array,
    )
    connectivity = glif3.ProcessedConnectivityData(
        num_neurons=len(params_list),
        num_receptors=num_receptors,
        recurrent_max_delay=1,
        virtual_max_delay=1,
        csr_triplets={},
        virtual_csr_triplets={},
        virtual_id_list=[],
    )
    return glif3.ProcessedGLIF3NetworkData(population=population, connectivity=connectivity, virtual_population=None)


def processed_from_params(params: Dict[str, Any], *, num_receptors: int = 4) -> glif3.ProcessedGLIF3NetworkData:
    return processed_from_param_list([params], num_receptors=num_receptors)


def _minimal_state(constants: glif3.GlifConstants, *, batch_size: int = 1) -> Dict[str, Any]:
    n = int(constants.num_neurons)
    asc0 = constants.asc_init[:, None, :]
    return {
        "v": jnp.broadcast_to(constants.v_m_t[None, :], (batch_size, n)),
        "ref_count": jnp.zeros((batch_size, n), dtype=FLOAT_DTYPE),
        "asc": jnp.broadcast_to(asc0, (constants.asc_init.shape[0], batch_size, n)),
        "syn_y1": jnp.zeros((constants.num_receptors, batch_size, n), dtype=FLOAT_DTYPE),
        "syn_y2": jnp.zeros((constants.num_receptors, batch_size, n), dtype=FLOAT_DTYPE),
        "buffer_step": jnp.asarray(0, dtype=jnp.int32),
        "rate_trace": jnp.zeros((batch_size, 1), dtype=FLOAT_DTYPE),
    }


def _denormalize_voltage(v_t: Any, constants: glif3.GlifConstants) -> Any:
    v_reset = constants.v_m - constants.v_m_t * constants.safe_scale
    return v_t * constants.safe_scale[None, :] + v_reset[None, :]


def run_single_neuron_current_trace(
    params: Dict[str, Any],
    current_pA: float,
    *,
    duration_ms: float,
    stim_start_ms: float,
    stim_end_ms: float,
    dt_ms: float,
) -> Dict[str, np.ndarray]:
    processed = processed_from_params(params, num_receptors=4)
    constants = glif3.compute_glif_constants(processed, dt_ms=dt_ms)
    total_steps = int(round(duration_ms / dt_ms))
    stim_start_step = int(round(stim_start_ms / dt_ms))
    stim_end_step = int(round(stim_end_ms / dt_ms))

    @jax.jit
    def _run() -> Tuple[Any, Any, Any]:
        state = _minimal_state(constants)
        zero_syn = jnp.zeros((1, constants.num_receptors, constants.num_neurons), dtype=FLOAT_DTYPE)

        def body(carry: Dict[str, Any], step: Any) -> Tuple[Dict[str, Any], Tuple[Any, Any, Any]]:
            in_stim = (step >= stim_start_step) & (step < stim_end_step)
            membrane_input = jnp.where(
                in_stim,
                jnp.full((1, constants.num_neurons), float(current_pA), dtype=FLOAT_DTYPE),
                jnp.zeros((1, constants.num_neurons), dtype=FLOAT_DTYPE),
            )
            next_state, spikes = glif3.glif_step(constants, carry, zero_syn, membrane_input=membrane_input)
            voltage = _denormalize_voltage(next_state["v"], constants)[0]
            return next_state, (voltage[0], spikes[0, 0], membrane_input[0, 0])

        _, traces = jax.lax.scan(body, state, jnp.arange(total_steps, dtype=jnp.int32))
        return traces

    voltage, spikes, current = jax.device_get(_run())
    return {
        "time_ms": np.arange(total_steps, dtype=FLOAT_DTYPE) * float(dt_ms),
        "current": np.asarray(current, dtype=FLOAT_DTYPE),
        "voltage": np.asarray(voltage, dtype=FLOAT_DTYPE),
        "spikes": np.asarray(spikes, dtype=FLOAT_DTYPE),
    }


def run_fi_curve_population(
    params_list: Sequence[Dict[str, Any]],
    currents: Sequence[float],
    *,
    duration_ms: float,
    stim_start_ms: float,
    stim_end_ms: float,
    dt_ms: float,
) -> Dict[str, np.ndarray]:
    currents_np = np.asarray(currents, dtype=FLOAT_DTYPE)
    repeated_params = [params for params in params_list for _ in currents_np]
    processed = processed_from_param_list(repeated_params, num_receptors=4)
    constants = glif3.compute_glif_constants(processed, dt_ms=dt_ms)
    total_steps = int(round(duration_ms / dt_ms))
    stim_start_step = int(round(stim_start_ms / dt_ms))
    stim_end_step = int(round(stim_end_ms / dt_ms))
    current_vector = np.tile(currents_np, len(params_list)).astype(FLOAT_DTYPE, copy=False)

    @jax.jit
    def _run(current_values: Any) -> Tuple[Any, Any]:
        state = _minimal_state(constants)
        zero_syn = jnp.zeros((1, constants.num_receptors, constants.num_neurons), dtype=FLOAT_DTYPE)
        stim_counts0 = jnp.zeros((constants.num_neurons,), dtype=FLOAT_DTYPE)
        total_counts0 = jnp.zeros((constants.num_neurons,), dtype=FLOAT_DTYPE)

        def body(
            carry: Tuple[Dict[str, Any], Any, Any],
            step: Any,
        ) -> Tuple[Tuple[Dict[str, Any], Any, Any], None]:
            state, stim_counts, total_counts = carry
            in_stim = (step >= stim_start_step) & (step < stim_end_step)
            membrane_input = jnp.where(
                in_stim,
                current_values[None, :],
                jnp.zeros((1, constants.num_neurons), dtype=FLOAT_DTYPE),
            )
            state, spikes = glif3.glif_step(constants, state, zero_syn, membrane_input=membrane_input)
            spike_row = spikes[0]
            stim_counts = stim_counts + jnp.where(in_stim, spike_row, 0.0)
            total_counts = total_counts + spike_row
            return (state, stim_counts, total_counts), None

        (_, stim_counts, total_counts), _ = jax.lax.scan(
            body,
            (state, stim_counts0, total_counts0),
            jnp.arange(total_steps, dtype=jnp.int32),
        )
        return stim_counts, total_counts

    stim_counts, total_counts = jax.device_get(_run(jnp.asarray(current_vector, dtype=FLOAT_DTYPE)))
    n_neurons = len(params_list)
    n_currents = int(currents_np.shape[0])
    stim_counts = np.asarray(stim_counts, dtype=FLOAT_DTYPE).reshape(n_neurons, n_currents)
    total_counts = np.asarray(total_counts, dtype=FLOAT_DTYPE).reshape(n_neurons, n_currents)
    frequencies = stim_counts / ((float(stim_end_ms) - float(stim_start_ms)) / 1000.0)
    return {
        "currents": currents_np,
        "frequencies": frequencies.astype(FLOAT_DTYPE, copy=False),
        "stim_spike_counts": stim_counts.astype(np.int32, copy=False),
        "total_spike_counts": total_counts.astype(np.int32, copy=False),
    }


def _as_current_array(current_range: Any) -> np.ndarray:
    if isinstance(current_range, tuple):
        return np.arange(*current_range, dtype=FLOAT_DTYPE)
    return np.asarray(current_range, dtype=FLOAT_DTYPE)


def generate_synaptic_input(
    duration: float,
    dt: float,
    input_pattern: str = "poisson",
    rate: float = 10.0,
    weight: float = 1.0,
) -> Tuple[List[float], List[float]]:
    if input_pattern == "poisson":
        spike_times: List[float] = []
        weights: List[float] = []
        current_time = 0.0
        while current_time < duration:
            current_time += float(np.random.exponential(1000.0 / rate))
            if current_time < duration and current_time > 0.0:
                spike_time = round(current_time / dt) * dt
                if spike_time > 0.0:
                    spike_times.append(float(spike_time))
                    weights.append(float(weight))
    elif input_pattern == "regular":
        spike_times = []
        weights = []
        interval = 1000.0 / rate
        for spike_time in np.arange(interval, duration, interval):
            rounded_time = round(float(spike_time) / dt) * dt
            if rounded_time > 0.0:
                spike_times.append(float(rounded_time))
                weights.append(float(weight))
    elif input_pattern == "burst":
        spike_times = []
        weights = []
        for burst_start in np.arange(50.0, duration, 200.0):
            for i in range(5):
                spike_time = float(burst_start + i * 10.0)
                if spike_time < duration:
                    rounded_time = round(spike_time / dt) * dt
                    if rounded_time > 0.0:
                        spike_times.append(float(rounded_time))
                        weights.append(float(weight))
    else:
        raise ValueError(f"Unknown input pattern: {input_pattern}")
    return spike_times, weights


def generate_multi_receptor_input(
    duration: float,
    dt: float,
    receptor_patterns: Optional[Sequence[str]] = None,
    rates: Optional[Sequence[float]] = None,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[List[List[float]], List[List[float]]]:
    receptor_patterns = list(receptor_patterns or ["poisson", "regular", "burst", "none"])
    rates = list(rates or [10.0, 15.0, 20.0, 0.0])
    weights = list(weights or [1.0, 1.5, 2.0, 0.0])
    spike_times_list: List[List[float]] = []
    weights_list: List[List[float]] = []
    for pattern, rate, weight in zip(receptor_patterns, rates, weights):
        if pattern == "none" or float(rate) == 0.0:
            spike_times_list.append([])
            weights_list.append([])
        else:
            spike_times, receptor_weights = generate_synaptic_input(duration, dt, pattern, float(rate), float(weight))
            spike_times_list.append(spike_times)
            weights_list.append(receptor_weights)
    return spike_times_list, weights_list


def _spike_lists_to_drive(
    spike_times_list: Sequence[Sequence[float]],
    weights_list: Sequence[Sequence[float]],
    *,
    duration_ms: float,
    dt_ms: float,
    num_receptors: int,
) -> np.ndarray:
    steps = int(round(duration_ms / dt_ms))
    drive = np.zeros((steps, num_receptors), dtype=FLOAT_DTYPE)
    for receptor, (times, weights) in enumerate(zip(spike_times_list, weights_list)):
        if receptor >= num_receptors or not times:
            continue
        # Direct postsynaptic inputs use delivery rows; only virtual sources use stamp_step - 1.
        rows = glif3.event_steps(
            np.asarray(times, dtype=np.float64),
            dt_ms=dt_ms,
            total_steps=steps - 1,
        )
        valid = np.ones((rows.shape[0],), dtype=bool)
        valid_weights = np.asarray(weights, dtype=FLOAT_DTYPE)[valid]
        np.add.at(drive, (rows.astype(np.intp), np.full(rows.shape, receptor, dtype=np.intp)), valid_weights)
    return drive


def run_synaptic_drive(
    drive: np.ndarray,
    *,
    params: Optional[Dict[str, Any]] = None,
    dt_ms: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    params = load_first_allen_params() if params is None else params
    result = run_synapse_population([params], duration_ms=drive.shape[0] * dt_ms, dt_ms=dt_ms, precomputed_drives=drive[:, :, None])
    return result["time_ms"], result["voltage_history"][:, 0], result["spike_history"][:, 0]


def run_synapse_population(
    params_list: Sequence[Dict[str, Any]],
    *,
    duration_ms: float,
    dt_ms: float,
    receptor_patterns: Optional[Sequence[str]] = None,
    rates: Optional[Sequence[float]] = None,
    weights: Optional[Sequence[float]] = None,
    precomputed_drives: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    num_receptors = len(weights) if weights is not None else 4
    steps = int(round(duration_ms / dt_ms))
    all_spike_times: List[List[List[float]]] = []
    all_weights: List[List[List[float]]] = []
    if precomputed_drives is None:
        drives = np.zeros((steps, num_receptors, len(params_list)), dtype=FLOAT_DTYPE)
        for neuron_idx in range(len(params_list)):
            spike_times_list, weights_list = generate_multi_receptor_input(
                duration_ms,
                dt_ms,
                receptor_patterns,
                rates,
                weights,
            )
            drives[:, :, neuron_idx] = _spike_lists_to_drive(
                spike_times_list,
                weights_list,
                duration_ms=duration_ms,
                dt_ms=dt_ms,
                num_receptors=num_receptors,
            )
            all_spike_times.append(spike_times_list)
            all_weights.append(weights_list)
    else:
        drives = np.asarray(precomputed_drives, dtype=FLOAT_DTYPE)
        num_receptors = int(drives.shape[1])
    processed = processed_from_param_list(params_list, num_receptors=num_receptors)
    constants = glif3.compute_glif_constants(processed, dt_ms=dt_ms)

    @jax.jit
    def _run(drive_j: Any) -> Tuple[Any, Any]:
        state = _minimal_state(constants)

        def body(carry: Dict[str, Any], step: Any) -> Tuple[Dict[str, Any], Tuple[Any, Any]]:
            syn_inputs = drive_j[step][None, :, :]
            next_state, spikes = glif3.glif_step(constants, carry, syn_inputs)
            voltage = _denormalize_voltage(next_state["v"], constants)[0]
            return next_state, (voltage, spikes[0])

        _, traces = jax.lax.scan(body, state, jnp.arange(steps, dtype=jnp.int32))
        return traces

    voltage_history, spike_history = jax.device_get(_run(jnp.asarray(drives, dtype=FLOAT_DTYPE)))
    return {
        "time_ms": np.arange(steps, dtype=FLOAT_DTYPE) * float(dt_ms),
        "drive": drives,
        "voltage_history": np.asarray(voltage_history, dtype=FLOAT_DTYPE),
        "spike_history": np.asarray(spike_history, dtype=FLOAT_DTYPE),
        "spike_times_list": all_spike_times,
        "weights_list": all_weights,
        "receptor_patterns": list(receptor_patterns or ["poisson", "regular", "burst", "none"]),
        "rates": list(rates or [10.0, 15.0, 20.0, 0.0]),
        "weights": list(weights or [1.0, 1.5, 2.0, 0.0]),
    }


def virtual_nodes_config() -> Dict[int, Dict[str, Any]]:
    return {
        -1: {
            "spike_times": [10.0, 20.0, 30.0, 50.0],
            "start_time": 5.0,
            "stop_time": 80.0,
            "precise_times": True,
            "origin": 0.0,
        },
        -2: {
            "spike_times": [15.5, 25.3, 40.2, 60.8],
            "start_time": 10.0,
            "stop_time": 70.0,
            "precise_times": True,
            "origin": 0.0,
        },
        -3: {
            "spike_times": [12.35, 22.78, 35.12],
            "start_time": 0.0,
            "stop_time": 100.0,
            "precise_times": False,
            "origin": 0.0,
        },
    }


def virtual_population_from_config(
    virtual_nodes_config: Dict[int, Dict[str, Any]],
    *,
    duration_ms: float,
    dt_ms: float,
) -> Dict[str, Any]:
    id_list = sorted(int(k) for k in virtual_nodes_config.keys())
    id_to_col = {vid: idx for idx, vid in enumerate(id_list)}
    num_steps = int(round(duration_ms / dt_ms))
    outputs = np.zeros((num_steps, len(id_list)), dtype=FLOAT_DTYPE)
    event_rows: List[np.ndarray] = []
    event_cols: List[np.ndarray] = []
    event_weights: List[np.ndarray] = []
    for vid in id_list:
        cfg = dict(virtual_nodes_config[vid])
        times = np.asarray(cfg.get("spike_times", []), dtype=np.float64)
        if times.size == 0:
            continue
        weights = np.asarray(cfg.get("spike_weights", np.ones(times.shape[0])), dtype=FLOAT_DTYPE)
        multiplicities = np.asarray(cfg.get("spike_multiplicities", np.ones(times.shape[0])), dtype=FLOAT_DTYPE)
        n = min(times.shape[0], weights.shape[0], multiplicities.shape[0])
        times = times[:n]
        values = weights[:n] * multiplicities[:n]
        origin = float(cfg.get("origin", 0.0))
        start_time = float(cfg.get("start_time", 0.0)) + origin
        stop_raw = cfg.get("stop_time", np.inf)
        stop_time = np.inf if stop_raw is None else float(stop_raw) + origin
        absolute_times = times + origin
        keep = (absolute_times > start_time) & (absolute_times <= stop_time)
        rows, valid = glif3.event_rows(
            absolute_times[keep],
            dt_ms=dt_ms,
            total_steps=num_steps - 1,
        )
        values = values[keep][valid]
        cols = np.full(rows.shape, id_to_col[vid], dtype=np.int32)
        if rows.size:
            np.add.at(outputs, (rows.astype(np.intp), cols.astype(np.intp)), values)
            event_rows.append(rows)
            event_cols.append(cols)
            event_weights.append(values.astype(FLOAT_DTYPE, copy=False))
    if event_rows:
        rows_all = np.concatenate(event_rows).astype(np.int32, copy=False)
        cols_all = np.concatenate(event_cols).astype(np.int32, copy=False)
        weights_all = np.concatenate(event_weights).astype(FLOAT_DTYPE, copy=False)
    else:
        rows_all = np.empty((0,), dtype=np.int32)
        cols_all = np.empty((0,), dtype=np.int32)
        weights_all = np.empty((0,), dtype=FLOAT_DTYPE)
    return {
        "id_list": id_list,
        "time_ms": np.arange(num_steps, dtype=FLOAT_DTYPE) * float(dt_ms),
        "outputs": outputs,
        "event_rows": rows_all,
        "event_cols": cols_all,
        "event_weights": weights_all,
        "config": virtual_nodes_config,
    }


def nest_delay_round(delay_ms: Any, resolution_ms: float) -> Any:
    steps_float = np.round(np.asarray(delay_ms, dtype=np.float64) / float(resolution_ms), 10)
    steps = np.floor(steps_float + 0.5).astype(np.int32)
    steps = np.maximum(steps, 1)
    if np.ndim(delay_ms) == 0:
        return int(steps)
    return steps


def _edge_arrays(
    edge_data: Optional[Dict[str, Sequence[Any]]],
    *,
    dt_ms: float,
    source_lookup: Optional[Dict[int, int]] = None,
) -> Dict[str, np.ndarray]:
    if not edge_data or len(edge_data.get("source_node_ids", [])) == 0:
        return {
            "sources": np.empty((0,), dtype=np.int32),
            "targets": np.empty((0,), dtype=np.int32),
            "weights": np.empty((0,), dtype=FLOAT_DTYPE),
            "delays": np.empty((0,), dtype=np.int32),
            "receptors": np.empty((0,), dtype=np.int32),
        }
    raw_sources = np.asarray(edge_data["source_node_ids"], dtype=np.int64)
    if source_lookup is None:
        sources = raw_sources.astype(np.int32)
    else:
        sources = np.asarray([source_lookup[int(src)] for src in raw_sources], dtype=np.int32)
    weights_key = "syn_weights" if "syn_weights" in edge_data else "weights"
    return {
        "sources": sources,
        "targets": np.asarray(edge_data["target_node_ids"], dtype=np.int32),
        "weights": np.asarray(edge_data[weights_key], dtype=FLOAT_DTYPE),
        "delays": nest_delay_round(np.asarray(edge_data["delays"], dtype=np.float64), float(dt_ms)).astype(np.int32),
        "receptors": (np.asarray(edge_data["receptor_types"], dtype=np.int32) - 1).astype(np.int32),
    }


def _constants_to_numpy(constants: glif3.GlifConstants) -> Dict[str, np.ndarray]:
    keys = (
        "v_m",
        "v_m_t",
        "e_l_t",
        "v_reset_t",
        "v_th_t",
        "safe_scale",
        "alpha_decay",
        "alpha_coupling",
        "alpha_input_scaling",
        "p33",
        "p30",
        "p31",
        "p32",
        "asc_init",
        "asc_amps",
        "asc_decay_factor",
        "asc_integ_coeffs",
        "asc_ref_decay",
        "ref_steps",
    )
    return {key: np.asarray(jax.device_get(getattr(constants, key)), dtype=FLOAT_DTYPE) for key in keys}


def _initial_numpy_state(constants_np: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    n = int(constants_np["v_m"].shape[0])
    num_receptors = int(constants_np["alpha_decay"].shape[0])
    return {
        "v": np.asarray(constants_np["v_m_t"], dtype=FLOAT_DTYPE).copy(),
        "ref_count": np.zeros((n,), dtype=FLOAT_DTYPE),
        "asc": np.asarray(constants_np["asc_init"], dtype=FLOAT_DTYPE).copy(),
        "syn_y1": np.zeros((num_receptors, n), dtype=FLOAT_DTYPE),
        "syn_y2": np.zeros((num_receptors, n), dtype=FLOAT_DTYPE),
    }


def _numpy_glif_step(
    constants_np: Dict[str, np.ndarray],
    state: Dict[str, np.ndarray],
    syn_inputs: np.ndarray,
    membrane_input: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    v = state["v"]
    ref_count = state["ref_count"]
    asc = state["asc"]
    syn_y1 = state["syn_y1"]
    syn_y2 = state["syn_y2"]

    in_ref = ref_count > 0.0
    ref_count_dec = np.maximum(ref_count - 1.0, 0.0)
    in_ref_mask = in_ref.astype(FLOAT_DTYPE)
    not_ref_mask = 1.0 - in_ref_mask

    new_syn_y1 = constants_np["alpha_decay"] * syn_y1 + constants_np["alpha_input_scaling"] * syn_inputs
    new_syn_y2 = constants_np["alpha_decay"] * syn_y2 + constants_np["alpha_coupling"] * syn_y1

    asc_contribution = np.sum(asc * constants_np["asc_integ_coeffs"], axis=0)
    total_asc_current = not_ref_mask * asc_contribution
    if membrane_input is None:
        membrane_current = np.zeros_like(total_asc_current)
    else:
        membrane_current = np.asarray(membrane_input, dtype=FLOAT_DTYPE)

    decayed_asc = asc * constants_np["asc_decay_factor"]
    new_asc = in_ref_mask[None, :] * asc + (1.0 - in_ref_mask[None, :]) * decayed_asc

    syn_contribution = np.sum(constants_np["p31"] * syn_y1 + constants_np["p32"] * syn_y2, axis=0)
    base_delta_t = ((total_asc_current + membrane_current) * constants_np["p30"]) / constants_np["safe_scale"]
    syn_delta_t = syn_contribution / constants_np["safe_scale"]
    v_base = constants_np["e_l_t"] + (v - constants_np["e_l_t"]) * constants_np["p33"] + base_delta_t
    v_candidate = in_ref_mask * constants_np["v_reset_t"] + not_ref_mask * (v_base + syn_delta_t)

    threshold_gap = constants_np["v_th_t"] - constants_np["e_l_t"]
    safe_threshold_gap = threshold_gap + (np.abs(threshold_gap) < 1e-8).astype(FLOAT_DTYPE) * 1e-8
    membrane_normalized = (v_candidate - constants_np["v_th_t"]) / safe_threshold_gap
    spikes = (membrane_normalized >= 0.0).astype(FLOAT_DTYPE) * not_ref_mask
    new_v = v_candidate + spikes * (constants_np["v_reset_t"] - v_candidate)

    spike_response = constants_np["asc_amps"] + new_asc * constants_np["asc_ref_decay"]
    final_asc = new_asc + spikes[None, :] * (spike_response - new_asc)
    new_ref_count = ref_count_dec + spikes * (constants_np["ref_steps"] - ref_count_dec)

    state["v"] = new_v.astype(FLOAT_DTYPE, copy=False)
    state["ref_count"] = new_ref_count.astype(FLOAT_DTYPE, copy=False)
    state["asc"] = final_asc.astype(FLOAT_DTYPE, copy=False)
    state["syn_y1"] = new_syn_y1.astype(FLOAT_DTYPE, copy=False)
    state["syn_y2"] = new_syn_y2.astype(FLOAT_DTYPE, copy=False)

    v_reset = constants_np["v_m"] - constants_np["v_m_t"] * constants_np["safe_scale"]
    voltage = state["v"] * constants_np["safe_scale"] + v_reset
    return spikes.astype(FLOAT_DTYPE, copy=False), voltage.astype(FLOAT_DTYPE, copy=False)


def _csr_matrices_from_edge_arrays(
    arrays: Dict[str, np.ndarray],
    *,
    num_sources: int,
    num_targets: int,
    num_receptors: int,
) -> Dict[Tuple[int, int], Any]:
    if arrays["weights"].size == 0:
        return {}
    from scipy.sparse import csr_matrix

    out: Dict[Tuple[int, int], Any] = {}
    delays = np.asarray(arrays["delays"], dtype=np.int32)
    receptors = np.asarray(arrays["receptors"], dtype=np.int32)
    combo = delays.astype(np.int64) * 16 + receptors.astype(np.int64)
    for code in np.unique(combo):
        mask = combo == code
        delay = int(delays[mask][0])
        receptor = int(receptors[mask][0])
        if receptor < 0 or receptor >= int(num_receptors):
            raise ValueError(f"Receptor index {receptor} outside num_receptors={num_receptors}.")
        matrix = csr_matrix(
            (
                np.asarray(arrays["weights"], dtype=FLOAT_DTYPE)[mask],
                (
                    np.asarray(arrays["sources"], dtype=np.int32)[mask],
                    np.asarray(arrays["targets"], dtype=np.int32)[mask],
                ),
            ),
            shape=(int(num_sources), int(num_targets)),
            dtype=FLOAT_DTYPE,
        )
        matrix.sum_duplicates()
        out[(delay, receptor)] = matrix.tocsr()
    return out


def _add_csr_rows(
    syn_updates: np.ndarray,
    receptor: int,
    matrix: Any,
    source_values: np.ndarray,
) -> None:
    active = np.flatnonzero(np.asarray(source_values) > 0.0)
    if active.size == 0:
        return
    values = np.asarray(source_values[active], dtype=FLOAT_DTYPE)
    update = values @ matrix[active]
    syn_updates[int(receptor)] += np.asarray(update, dtype=FLOAT_DTYPE).reshape(-1)


def simulate_network_csr(
    neuron_params: Sequence[Dict[str, Any]],
    edge_data: Dict[str, Sequence[Any]],
    *,
    dt: float,
    duration: Optional[float] = None,
    external_inputs: Optional[Any] = None,
    num_steps: Optional[int] = None,
    virtual_nodes: Optional[Dict[int, Dict[str, Any]]] = None,
    virtual_edge_data: Optional[Dict[str, Sequence[Any]]] = None,
    record_voltage: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate active CSR rows with SciPy using the shared GLIF constants and NEST timing."""
    params_list = list(neuron_params)
    n = len(params_list)
    if n == 0:
        raise ValueError("neuron_params must not be empty.")
    if external_inputs is not None:
        external_np = np.asarray(external_inputs, dtype=FLOAT_DTYPE)
        if external_np.ndim != 2 or external_np.shape[1] != n:
            raise ValueError(f"external_inputs must have shape (steps, {n}), got {external_np.shape}.")
        steps = int(external_np.shape[0])
    elif num_steps is not None:
        steps = int(num_steps)
        external_np = np.zeros((steps, n), dtype=FLOAT_DTYPE)
    elif duration is not None:
        steps = int(round(float(duration) / float(dt)))
        external_np = np.zeros((steps, n), dtype=FLOAT_DTYPE)
    else:
        raise ValueError("Provide external_inputs, num_steps, or duration.")
    duration_ms = float(steps) * float(dt) if duration is None else float(duration)

    rec = _edge_arrays(edge_data, dt_ms=float(dt))
    virtual_id_list = sorted(set(int(v) for v in (virtual_edge_data or {}).get("source_node_ids", [])))
    virtual_lookup = {vid: idx for idx, vid in enumerate(virtual_id_list)}
    virt = _edge_arrays(virtual_edge_data, dt_ms=float(dt), source_lookup=virtual_lookup)

    processed = processed_from_param_list(params_list, num_receptors=4)
    processed.connectivity.recurrent_max_delay = int(rec["delays"].max()) if rec["delays"].size else 1
    processed.connectivity.virtual_max_delay = int(virt["delays"].max()) if virt["delays"].size else 1
    constants = glif3.compute_glif_constants(processed, dt_ms=float(dt))
    constants_np = _constants_to_numpy(constants)
    state = _initial_numpy_state(constants_np)

    rec_by_key = _csr_matrices_from_edge_arrays(
        rec,
        num_sources=n,
        num_targets=n,
        num_receptors=4,
    )
    virt_by_key = _csr_matrices_from_edge_arrays(
        virt,
        num_sources=len(virtual_id_list),
        num_targets=n,
        num_receptors=4,
    )
    max_rec_delay = int(processed.connectivity.recurrent_max_delay)
    max_virt_delay = int(processed.connectivity.virtual_max_delay)
    rec_buffer = np.zeros((max_rec_delay + 1, n), dtype=FLOAT_DTYPE)
    virtual_outputs = _virtual_output_table(
        virtual_nodes,
        virtual_id_list,
        duration_ms=duration_ms,
        dt_ms=float(dt),
    )
    virt_buffer = np.zeros((max_virt_delay + 1, len(virtual_id_list)), dtype=FLOAT_DTYPE)

    spike_history = np.zeros((steps, n), dtype=FLOAT_DTYPE)
    voltage_history = np.zeros((steps, n), dtype=FLOAT_DTYPE) if record_voltage else np.zeros((0, n), dtype=FLOAT_DTYPE)
    for step in range(steps):
        if len(virtual_id_list):
            virt_buffer[step % (max_virt_delay + 1)] = virtual_outputs[step]

        syn_updates = np.zeros((4, n), dtype=FLOAT_DTYPE)
        for (delay, receptor), matrix in rec_by_key.items():
            source_values = rec_buffer[(step - int(delay)) % (max_rec_delay + 1)]
            _add_csr_rows(syn_updates, receptor, matrix, source_values)
        for (delay, receptor), matrix in virt_by_key.items():
            source_values = virt_buffer[(step - int(delay)) % (max_virt_delay + 1)]
            _add_csr_rows(syn_updates, receptor, matrix, source_values)

        spikes, voltage = _numpy_glif_step(constants_np, state, syn_updates, external_np[step])
        spike_history[step] = spikes
        if record_voltage:
            voltage_history[step] = voltage
        rec_buffer[step % (max_rec_delay + 1)] = spikes

    time_points = np.arange(steps, dtype=FLOAT_DTYPE) * float(dt)
    return spike_history, voltage_history, time_points


def _virtual_output_table(
    virtual_nodes: Optional[Dict[int, Dict[str, Any]]],
    id_list: Sequence[int],
    *,
    duration_ms: float,
    dt_ms: float,
) -> np.ndarray:
    steps = int(round(float(duration_ms) / float(dt_ms)))
    if not id_list:
        return np.zeros((steps, 0), dtype=FLOAT_DTYPE)
    if not virtual_nodes:
        return np.zeros((steps, len(id_list)), dtype=FLOAT_DTYPE)
    result = virtual_population_from_config(
        {int(vid): dict(virtual_nodes.get(int(vid), {})) for vid in id_list},
        duration_ms=float(duration_ms),
        dt_ms=float(dt_ms),
    )
    return np.asarray(result["outputs"], dtype=FLOAT_DTYPE)


def simulate_network(
    neuron_params: Sequence[Dict[str, Any]],
    edge_data: Dict[str, Sequence[Any]],
    *,
    dt: float,
    duration: Optional[float] = None,
    external_inputs: Optional[Any] = None,
    num_steps: Optional[int] = None,
    virtual_nodes: Optional[Dict[int, Dict[str, Any]]] = None,
    virtual_edge_data: Optional[Dict[str, Sequence[Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return spike, voltage and time arrays for plotting."""
    return simulate_network_csr(
        neuron_params,
        edge_data,
        dt=float(dt),
        duration=duration,
        external_inputs=external_inputs,
        num_steps=num_steps,
        virtual_nodes=virtual_nodes,
        virtual_edge_data=virtual_edge_data,
    )


def _csr_triplet_from_edges(
    num_sources: int,
    num_targets: int,
    edges: Sequence[Tuple[int, int, float]],
) -> glif3.CSRTripletData:
    rows: List[List[Tuple[int, float]]] = [[] for _ in range(num_sources)]
    for source, target, weight in edges:
        rows[int(source)].append((int(target), float(weight)))
    indptr = np.zeros((num_sources + 1,), dtype=np.int32)
    indices: List[int] = []
    data: List[float] = []
    for row_idx, row_edges in enumerate(rows):
        row_edges = sorted(row_edges, key=lambda item: item[0])
        indices.extend(target for target, _ in row_edges)
        data.extend(weight for _, weight in row_edges)
        indptr[row_idx + 1] = len(indices)
    return glif3.CSRTripletData(
        data=np.asarray(data, dtype=FLOAT_DTYPE),
        indices=np.asarray(indices, dtype=np.int32),
        indptr=indptr,
        shape=(int(num_sources), int(num_targets)),
    )


def build_simple_network_csr() -> Dict[str, Any]:
    dt = 0.25
    num_neurons = 10
    connection_prob = 0.3
    weight_range = (-2.0, 15.0)
    delay_range = (5.0, 10.0)
    num_receptor_types = 4
    random_seed = 100
    rng = np.random.default_rng(random_seed)
    min_delay = int(np.ceil(delay_range[0] / dt))
    max_delay = int(np.ceil(delay_range[1] / dt))
    grouped: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
    for source in range(num_neurons):
        for target in range(num_neurons):
            if source == target:
                continue
            if rng.random() >= connection_prob:
                continue
            delay = int(rng.integers(min_delay, max_delay + 1))
            receptor = int(rng.integers(0, num_receptor_types))
            weight = float(rng.uniform(weight_range[0], weight_range[1]))
            grouped.setdefault((delay, receptor), []).append((source, target, weight))
    triplets = {
        key: _csr_triplet_from_edges(num_neurons, num_neurons, edges)
        for key, edges in grouped.items()
    }
    recurrent = glif3.build_fused_csr_spec(
        triplets,
        {},
        prefix=("network", "recurrent_conn"),
        num_sources=num_neurons,
        num_targets=num_neurons,
        num_receptors=num_receptor_types,
        max_delay=max_delay,
    )
    virtual = glif3.empty_csr_spec((0, recurrent.shape[1]))
    combined = glif3.merge_csr_specs(recurrent, virtual)
    indptr = np.asarray(jax.device_get(combined.indptr), dtype=np.int32)
    cols = np.asarray(jax.device_get(combined.cols), dtype=np.int32)
    data = np.asarray(jax.device_get(combined.data), dtype=FLOAT_DTYPE)
    event_rows = np.flatnonzero(np.diff(indptr) > 0)[:3].astype(np.int32)
    event_values = np.arange(1, event_rows.shape[0] + 1, dtype=FLOAT_DTYPE)
    reference = np.zeros((combined.shape[1],), dtype=FLOAT_DTYPE)
    for row, value in zip(event_rows, event_values):
        reference[cols[indptr[row] : indptr[row + 1]]] += value * data[indptr[row] : indptr[row + 1]]
    dense_preview = np.zeros((min(80, combined.shape[0]), combined.shape[1]), dtype=FLOAT_DTYPE)
    for row in range(dense_preview.shape[0]):
        dense_preview[row, cols[indptr[row] : indptr[row + 1]]] = data[indptr[row] : indptr[row + 1]]
    return {
        "dt": np.asarray([dt], dtype=FLOAT_DTYPE),
        "num_neurons": np.asarray([num_neurons], dtype=np.int32),
        "connection_prob": np.asarray([connection_prob], dtype=FLOAT_DTYPE),
        "weight_range": np.asarray(weight_range, dtype=FLOAT_DTYPE),
        "delay_range": np.asarray(delay_range, dtype=FLOAT_DTYPE),
        "num_receptor_types": np.asarray([num_receptor_types], dtype=np.int32),
        "random_seed": np.asarray([random_seed], dtype=np.int32),
        "csr_shape": np.asarray(combined.shape, dtype=np.int32),
        "nnz": np.asarray([int(data.shape[0])], dtype=np.int32),
        "dense_preview": dense_preview,
        "reference_output": reference,
        "event_rows": event_rows,
        "event_values": event_values,
        "indptr_dtype_int32": np.asarray([combined.indptr.dtype == jnp.int32], dtype=bool),
        "cols_dtype_int32": np.asarray([combined.cols.dtype == jnp.int32], dtype=bool),
        "indptr": combined.indptr,
        "cols": combined.cols,
        "data": combined.data,
        "shape_tuple": combined.shape,
    }


def network_parameter_summary() -> Dict[str, Any]:
    return {
        "lgn_bkg": {
            "num_neurons": 1000,
            "num_lgn": 17400,
            "num_bkg": 1,
            "duration": 500.0,
            "dt": 0.25,
            "network_weights_range": (-5.0, 5.0),
            "network_delay_range": (0.25, 3.25),
            "lgn_weights_range": (-5.0, 5.0),
            "lgn_delay_range": (0.25, 3.25),
            "lgn_rate_hz": 20.0,
            "bkg_weights_range": (-5.0, 5.0),
            "bkg_delay_range": (0.25, 3.25),
            "bkg_rate_hz": 20.0,
        },
        "chaos": {
            "num_neurons": 500,
            "num_lgn": 17400,
            "num_bkg": 1,
            "duration": 300.0,
            "dt": 0.25,
            "network_weights_range": (-10.0, 5.0),
            "network_delay_range": (0.25, 3.25),
            "lgn_weights_range": (-5.0, 5.0),
            "lgn_delay_range": (0.25, 3.25),
            "lgn_rate_hz": 20.0,
            "bkg_weights_range": (-5.0, 5.0),
            "bkg_delay_range": (0.25, 3.25),
            "bkg_rate_hz": 20.0,
        },
        "allen_v1": {
            "config_path": str(ROOT / "configs/allen.json"),
            "tstop": 1000,
        },
    }


