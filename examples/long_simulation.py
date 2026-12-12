"""Run the same long simulation with automatic or explicit window handling."""
import numpy as np
from _model import build_demo, input_window
from enactome.paths import OUTPUTS
from enactome.simulation import (
    SimulationWriter, simulate_long, simulate_window, start_stream,
)


def run_automatic(params, constants, spec, recording, total_steps):
    """Read inputs, advance 10-second windows and write results automatically."""
    return simulate_long(
        params, constants, spec, input_window,
        total_steps=total_steps, output_path=recording, node_ids=np.arange(4),
    )


def run_explicit(params, constants, spec, recording, total_steps, window_steps=10000):
    """Manage each input window and write its result explicitly."""
    state = start_stream(constants, spec)
    with SimulationWriter(recording, dt_ms=spec.dt_sec * 1000., node_ids=np.arange(4)) as writer:
        for start in range(0, total_steps, window_steps):
            steps = min(window_steps, total_steps - start)
            inputs = input_window(start, steps)
            result, state = simulate_window(params, constants, spec, inputs, state)
            writer.append(result, start_step=start)
            del result, inputs
    return state


def main():
    params, constants, spec = build_demo()
    output = OUTPUTS / "long_simulation"
    total_steps = 10003

    automatic = output / "simulation.h5"
    state = run_automatic(params, constants, spec, automatic, total_steps)
    print("Automatic windows:", automatic)
    print("Elapsed milliseconds:", int(state.elapsed_steps) * spec.dt_sec * 1000.)

    explicit = output / "simulation_explicit.h5"
    state = run_explicit(params, constants, spec, explicit, total_steps)
    print("Explicit windows:", explicit)
    print("Elapsed milliseconds:", int(state.elapsed_steps) * spec.dt_sec * 1000.)


if __name__ == "__main__":
    main()
