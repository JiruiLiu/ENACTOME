"""Run one 100 ms window with the shared kernel."""
from _model import build_demo, input_window
from enactome.simulation import start_stream, simulate_window

params, constants, spec = build_demo()
state = start_stream(constants, spec)
result, state = simulate_window(params, constants, spec, input_window(0, 100), state)
if bool(result.event_overflow):
    raise RuntimeError("Increase the event capacity before using the output.")
print("Elapsed milliseconds:", int(state.elapsed_steps))
print("Spikes per neuron:", result.spikes.sum(axis=(0, 1)))
