"""GPU observation models for simulated spike trains."""
from functools import partial
import math
import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=('dt', 'tau_rise', 'tau_decay', 'k', 'c_half', 'F_max', 'kernel_duration'))
def spike_to_fluorescence(spike_matrix, *, dt=0.001, tau_rise=0.1, tau_decay=1.5,
                         k=1.0, c_half=6.0, F_max=0.1, kernel_duration=5.0):
    """Convert counts shaped (neurons, time) to fluorescence on the GPU.

    Time parameters are in seconds. The causal calcium kernel is
    (1-exp(-t/tau_rise))*exp(-t/tau_decay), truncated at kernel_duration.
    Fluorescence is F_max/(1+exp(-k*(calcium-c_half))). Output has the
    input shape and float32 precision, with zero calcium before the first bin.
    Parameters are static for compilation; gradients propagate through counts.
    """
    if jax.default_backend() != 'gpu':
        raise RuntimeError('Fluorescence conversion requires a CUDA-enabled JAX installation and an available GPU.')
    for name, value in [('dt', dt), ('tau_rise', tau_rise), ('tau_decay', tau_decay),
                        ('kernel_duration', kernel_duration)]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive.')
    if not all(math.isfinite(value) for value in (k, c_half, F_max)) or k < 0 or F_max < 0:
        raise ValueError('Sigmoid parameters must be finite; k and F_max must be nonnegative.')
    spikes = jnp.asarray(spike_matrix, dtype=jnp.float32)
    if spikes.ndim != 2 or min(spikes.shape) < 1:
        raise ValueError('spike_matrix must have nonempty (neurons, time) axes.')
    kernel_steps = math.ceil(kernel_duration / dt)
    time = jnp.arange(kernel_steps, dtype=jnp.float32) * dt
    kernel = (1 - jnp.exp(-time / tau_rise)) * jnp.exp(-time / tau_decay)
    fft_steps = 1 << (spikes.shape[1] + kernel_steps - 2).bit_length()
    calcium = jnp.fft.irfft(
        jnp.fft.rfft(spikes, n=fft_steps, axis=1) * jnp.fft.rfft(kernel, n=fft_steps)[None, :],
        n=fft_steps, axis=1,
    )[:, :spikes.shape[1]]
    calcium = jnp.maximum(calcium, 0)
    return F_max / (1 + jnp.exp(-k * (calcium - c_half)))
