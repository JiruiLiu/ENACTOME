"""A minimal two-window BPTT example using the same neuron and event kernels."""
import jax
import jax.numpy as jnp
from _model import build_demo, input_window
from enactome.core import SynapseParams
from enactome.simulation import start_stream, simulate_window

params, constants, spec = build_demo()
windows = [input_window(0, 20), input_window(20, 20)]


def response(weights):
    state = start_stream(constants, spec)
    voltages = []
    for inputs in windows:
        result, state = simulate_window(
            SynapseParams(weights), constants, spec, inputs, state,
        )
        voltages.append(result.voltage)
        # Use enactome.simulation.detach_state between windows for truncated BPTT.
    return jnp.concatenate(voltages)


target = jax.lax.stop_gradient(response(params.weights * 0.8))


def loss(scales):
    return jnp.mean(jnp.square((response(params.weights * scales) - target) / 15.))


# Dimensionless weight multipliers preserve float32 update resolution.
scales = jnp.ones_like(params.weights)
update = jax.jit(jax.value_and_grad(loss))
for iteration in range(10):
    value, gradient = update(scales)
    if not bool(jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient))):
        raise RuntimeError("Nonfinite BPTT loss or gradient")
    scales = scales - 0.01 * gradient
    print(f"step={iteration} loss={float(value):.6g} grad_norm={float(jnp.linalg.norm(gradient)):.6g}")
weights = params.weights * scales
print(f"Maximum weight change: {float(jnp.max(jnp.abs(weights - params.weights))):.6g}")
