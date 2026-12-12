"""Advance continuous neural state and delayed input history across windows.

Input times are window-local. Detaching state stops gradients while preserving forward
values.
"""
from enactome.precision import FLOAT_DTYPE
from typing import NamedTuple

import jax
import jax.numpy as jnp

from enactome.core import WindowBatch
from enactome.dynamics import (
    apply_event_updates, build_events, build_events_with_source_grad,
    build_step_events, glif_step, initial_state,
)


class StreamState(NamedTuple):
    neural: dict
    input_history: WindowBatch
    elapsed_steps: jnp.ndarray


class WindowResult(NamedTuple):
    spikes: jnp.ndarray
    voltage: jnp.ndarray
    event_overflow: jnp.ndarray


class SimulationWriter:
    """Append consecutive results to one HDF5 recording with a global time axis."""

    def __init__(self, path, *, dt_ms, node_ids):
        import h5py
        import numpy as np
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(path, "w")
        self.file.attrs.update(dt_ms=float(dt_ms), complete=False, steps_written=0)
        self.file.create_dataset("node_ids", data=np.asarray(node_ids))
        self.dt_ms = float(dt_ms)
        self.steps = 0

    def append_array(self, name, values):
        import numpy as np
        values = np.asarray(values)
        if name not in self.file:
            self.file.create_dataset(name, shape=(0, *values.shape[1:]),
                maxshape=(None, *values.shape[1:]), dtype=values.dtype,
                chunks=True, compression="gzip")
        dataset = self.file[name]
        offset = dataset.shape[0]
        dataset.resize(offset + values.shape[0], axis=0)
        dataset[offset:] = values

    def append(self, result, *, start_step):
        import numpy as np
        result = jax.device_get(result)
        if start_step != self.steps:
            raise ValueError("Simulation results must be consecutive")
        if np.any(result.event_overflow):
            raise RuntimeError("Event capacity exceeded; increase the event capacity")
        count = result.spikes.shape[0]
        self.append_array("spikes", np.asarray(result.spikes, dtype=bool))
        self.append_array("voltage", result.voltage)
        self.append_array("time_ms", (np.arange(count) + self.steps + 1) * self.dt_ms)
        self.steps += count
        self.file.attrs["steps_written"] = self.steps
        self.file.flush()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.file.attrs["complete"] = kind is None
        self.file.attrs["duration_ms"] = self.steps * self.dt_ms
        self.file.close()


def start_stream(constants, spec, *, batch_size=1, input_capacity=1):
    history_shape = (batch_size, constants.virtual_max_delay, input_capacity)
    history = WindowBatch(
        jnp.full(history_shape, -1, dtype=jnp.int32),
        jnp.zeros(history_shape, dtype=FLOAT_DTYPE),
        jnp.zeros(history_shape[:2], dtype=jnp.int32),
    )
    return StreamState(
        initial_state(constants, batch_size, event_capacity=spec.max_events),
        history, jnp.asarray(0, dtype=jnp.int32),
    )


def detach_state(state):
    """Start a new BPTT segment while retaining every forward-state value."""
    return jax.tree_util.tree_map(jax.lax.stop_gradient, state)


def simulate_long(params, constants, spec, input_provider, *, total_steps,
                  output_path, window_steps=None, node_ids=None):
    """Simulate into one HDF5 file and return the final continuation state.

    input_provider(start_step, steps) returns a WindowBatch with window-local
    event rows. Windows default to 10 seconds; the last window is unpadded.
    Batch size and input capacity stay fixed. Recorded IDs default to sampled
    neuron indices; supply node_ids for model-specific identifiers.
    """
    import math
    import operator
    import numpy as np

    total_steps = operator.index(total_steps)
    dt_sec = float(spec.dt_sec)
    if total_steps < 1 or not math.isfinite(dt_sec) or dt_sec <= 0:
        raise ValueError("total_steps and dt_sec must be positive")
    window_steps = max(1, round(10. / dt_sec)) if window_steps is None else operator.index(window_steps)
    if window_steps < 1:
        raise ValueError("window_steps must be positive")
    if not callable(input_provider):
        raise TypeError("input_provider must be callable")
    node_ids = np.asarray(spec.sample_neuron_indices if node_ids is None else node_ids)
    if node_ids.ndim != 1 or node_ids.size != len(spec.sample_neuron_indices):
        raise ValueError("node_ids must match the recorded neuron count")

    state = None
    with SimulationWriter(output_path, dt_ms=dt_sec * 1000., node_ids=node_ids) as writer:
        for start in range(0, total_steps, window_steps):
            steps = min(window_steps, total_steps - start)
            inputs = input_provider(start, steps)
            shape = inputs.event_indices.shape
            if (len(shape) != 3 or shape[1] != steps or min(shape) < 1
                    or inputs.event_weights.shape != shape
                    or inputs.row_counts.shape != shape[:2]):
                raise ValueError("Input shapes must be batch x requested steps x capacity, with batch x steps counts")
            if state is None:
                state = start_stream(constants, spec, batch_size=shape[0], input_capacity=shape[2])
            result, state = simulate_window(params, constants, spec, inputs, state)
            writer.append(result, start_step=start)
            del result, inputs
    return state


def simulate_window(params, constants, spec, inputs, state):
    """Advance one window and return its sampled traces plus continuation state.

    Shapes are batch × time × input capacity for sparse inputs, and
    time × batch × sampled neurons for returned traces. A final short window
    is accepted without padding or advancing extra neural steps.
    """
    batch_size, steps, input_capacity = inputs.event_indices.shape
    history_steps = constants.virtual_max_delay
    if steps < 1:
        raise ValueError("A window must contain at least one step.")
    if state.input_history.event_indices.shape != (batch_size, history_steps, input_capacity):
        raise ValueError("Keep batch size and input capacity fixed across windows.")
    context = WindowBatch(*(
        jnp.concatenate((previous, current), axis=1)
        for previous, current in zip(
            (state.input_history.event_indices, state.input_history.event_weights,
             state.input_history.row_counts),
            (inputs.event_indices, inputs.event_weights, inputs.row_counts),
        )
    ))

    def step(neural, local_step):
        events = build_step_events(
            neural, context, local_step + history_steps, constants, spec,
        )
        updates, count = apply_event_updates(
            *events, params, spec, (batch_size, spec.csr_shape[1]),
        )
        neural, spikes = glif_step(
            constants, neural,
            updates.reshape(batch_size, constants.num_receptors, constants.num_neurons),
            surrogate_gradient_scale=spec.surrogate_gradient_scale,
            numerical_quantum=spec.numerical_quantum,
        )
        if spec.propagate_event_gradients:
            emitted = build_events_with_source_grad(
                spikes, max_events=spec.max_events,
                gradient_scale=spec.event_gradient_scale,
                gradient_clip=spec.event_gradient_clip,
            )
        else:
            emitted = build_events(jax.lax.stop_gradient(spikes), max_events=spec.max_events)
        slot = neural["buffer_step"]
        neural = dict(neural)
        for field, values in zip(
            ("event_batch_ring", "event_row_ring", "event_value_ring", "event_count_ring"),
            emitted,
        ):
            neural[field] = neural[field].at[slot].set(values)
        neural["buffer_step"] = (slot + 1) % (constants.recurrent_max_delay + 1)
        sampled = spec.sample_neuron_indices
        # Convert normalized voltage to physical membrane potential.
        voltage = ((neural["v"][:, sampled] - constants.v_m_t[sampled])
                   * constants.safe_scale[sampled] + constants.v_m[sampled])
        overflow = (count > spec.max_events) | (emitted[3] > spec.max_events)
        return neural, (spikes[:, sampled], voltage, overflow)

    neural, (spikes, voltage, overflow) = jax.lax.scan(
        step, state.neural, jnp.arange(steps, dtype=jnp.int32),
    )
    history = WindowBatch(*(
        values[:, -history_steps:] if history_steps else values[:, :0]
        for values in (context.event_indices, context.event_weights, context.row_counts)
    ))
    return WindowResult(spikes, voltage, jnp.any(overflow)), StreamState(
        neural, history, state.elapsed_steps + steps,
    )
