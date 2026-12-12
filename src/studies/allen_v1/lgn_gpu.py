"""GPU-resident spatial projection, causal temporal filtering and spike sampling."""
from __future__ import annotations
from functools import partial
from dataclasses import dataclass
from typing import Any
import time
import jax
import jax.numpy as jnp
import numpy as np
from .lgn import LgnFilterBank, _make_lgn_output
from .lgn_events import spike_matrix_to_dict_device

@dataclass(frozen=True)
class DeviceLgnFilterBank:
    frame_shape: tuple[int, int]
    num_frames: int
    frame_rate: float
    node_ids: np.ndarray
    spatial_kernels: Any
    temporal_kernels: Any
    primary_unit: Any
    secondary_unit: Any
    transfer_code: Any
    primary_shift: Any
    secondary_shift: Any

def prepare_device_lgn_filter_bank(filter_bank: LgnFilterBank) -> DeviceLgnFilterBank:
    """Pack dense filters once and keep them on the active JAX device."""
    n_units = len(filter_bank.unit_specs)
    n_cells = len(filter_bank.cell_specs)
    pixels = int(filter_bank.frame_shape[0] * filter_bank.frame_shape[1])
    if n_units == 0 or n_cells == 0:
        raise ValueError('filter_bank must contain cells and units')
    max_temporal = max((len(spec.temporal) for spec in filter_bank.unit_specs))
    spatial = np.empty((pixels, n_units), dtype=np.float32)
    temporal = np.zeros((max_temporal, n_units), dtype=np.float32)
    for (unit_idx, spec) in enumerate(filter_bank.unit_specs):
        spatial[:, unit_idx] = np.asarray(spec.spatial, dtype=np.float32)
        values = np.asarray(spec.temporal, dtype=np.float32)
        temporal[max_temporal - values.size:, unit_idx] = values
    primary = np.empty((n_cells,), dtype=np.int32)
    secondary = np.zeros((n_cells,), dtype=np.int32)
    transfer_code = np.empty((n_cells,), dtype=np.int8)
    primary_shift = np.zeros((n_cells,), dtype=np.float32)
    secondary_shift = np.zeros((n_cells,), dtype=np.float32)
    node_ids = np.empty((n_cells,), dtype=np.int64)
    code_by_name = {'identity': 0, 'shifted_relu': 1, 'sum_shifted_relu': 2}
    for (cell_idx, spec) in enumerate(filter_bank.cell_specs):
        node_ids[cell_idx] = int(spec.node_id)
        primary[cell_idx] = int(spec.unit_indices[0])
        secondary[cell_idx] = int(spec.unit_indices[1]) if len(spec.unit_indices) > 1 else 0
        if spec.transfer not in code_by_name:
            raise ValueError(f'Unsupported LGN transfer: {spec.transfer}')
        transfer_code[cell_idx] = code_by_name[spec.transfer]
        if spec.shifts:
            primary_shift[cell_idx] = float(spec.shifts[0])
        if len(spec.shifts) > 1:
            secondary_shift[cell_idx] = float(spec.shifts[1])
    device_bank = DeviceLgnFilterBank(frame_shape=filter_bank.frame_shape, num_frames=int(filter_bank.num_frames), frame_rate=float(filter_bank.frame_rate), node_ids=node_ids, spatial_kernels=jax.device_put(spatial), temporal_kernels=jax.device_put(temporal), primary_unit=jax.device_put(primary), secondary_unit=jax.device_put(secondary), transfer_code=jax.device_put(transfer_code), primary_shift=jax.device_put(primary_shift), secondary_shift=jax.device_put(secondary_shift))
    jax.block_until_ready(device_bank.spatial_kernels)
    return device_bank

@jax.jit
def _sample_binned_spikes(rates, frame_indices, probability_scale, key):
    probabilities = jnp.clip(rates[:, frame_indices] * probability_scale, 0.0, 0.95)
    return jax.random.bernoulli(key, probabilities)

@jax.jit
def _rates(linear,primary,secondary,code,shift,second_shift):
    first=linear[:,primary];second=linear[:,secondary]
    rectified=jax.nn.relu(first+shift)
    values=jnp.where(code[None]==0,first,jnp.where(code[None]==1,rectified,rectified+jax.nn.relu(second+second_shift)))
    return jnp.maximum(values.T,0.)


@partial(jax.jit,static_argnames=['length','keep_start','keep_count'])
def _convolve(drive,kernel_fft,*,length,keep_start,keep_count):
    spectrum=jnp.fft.rfft(drive,n=length,axis=0)
    filtered=jnp.fft.irfft(spectrum*kernel_fft,n=length,axis=0)
    return jax.lax.dynamic_slice(filtered,(keep_start,0),(keep_count,drive.shape[1]))


class DeviceLgn:
    """Use forward-order FIR coefficients sampled at 1 ms, without rescaling.

    The supplied spatial filters and transfer functions are preserved. Kernels,
    transforms and causal history remain on the selected JAX device. 
    """
    def __init__(self,bank:DeviceLgnFilterBank,forward_temporal_kernels):
        kernels=np.asarray(forward_temporal_kernels,np.float32)
        if kernels.ndim!=2 or kernels.shape[0]<1 or kernels.shape[1]!=bank.spatial_kernels.shape[1]:
            raise ValueError('native kernels must have shape (1ms lag, spatial unit)')
        if not np.isfinite(kernels).all():raise ValueError('native kernels must be finite')
        self.bank=bank;self.kernels=jax.device_put(kernels);self.kernel_length=kernels.shape[0];self._fft={}

    def _kernel_fft(self,length):
        if length not in self._fft:self._fft[length]=jnp.fft.rfft(self.kernels,n=length,axis=0)
        return self._fft[length]

    def spatial(self,frames):
        frames=jnp.asarray(frames,jnp.float32)
        if frames.ndim!=3 or len(frames)<1 or tuple(frames.shape[1:])!=tuple(self.bank.frame_shape):raise ValueError('frame geometry does not match LGN bank')
        return jnp.matmul(frames.reshape((len(frames),-1)),self.bank.spatial_kernels,precision=jax.lax.Precision.HIGHEST)

    def rates_from_drive(self,drive):
        drive=jnp.asarray(drive,jnp.float32)
        if drive.ndim!=2 or drive.shape[1]!=self.kernels.shape[1]:raise ValueError('drive must have shape (1ms samples, spatial unit)')
        length=1<<(len(drive)+self.kernel_length-2).bit_length()
        linear=_convolve(drive,self._kernel_fft(length),length=length,keep_start=0,keep_count=len(drive))
        b=self.bank
        return _rates(linear,b.primary_unit,b.secondary_unit,b.transfer_code,b.primary_shift,b.secondary_shift)

    def movie_rates(self,frames,*,duration_ms,visual_fps):
        if duration_ms<1 or visual_fps<=0:raise ValueError('duration and visual frame rate must be positive')
        spatial=self.spatial(frames)
        # Map each millisecond to the visual frame available at that time.
        indices=np.minimum((np.arange(duration_ms+1)*visual_fps/1000).astype(np.int32),len(spatial)-1)
        return self.rates_from_drive(spatial[indices])

    def stream(self,*,random_seed=None,duration_ms=None):
        return LgnStream(self,random_seed=random_seed,duration_ms=duration_ms)


class LgnStream:
    """Causal overlap-save FIR state; no future sensory samples are required.

    Optional random thresholds are prepared on-device, independently of stimuli.
    Their full-episode shape preserves the seeded Bernoulli sampling stream.
    This does not precompute responses to future movie frames.
    """
    def __init__(self,engine,*,random_seed=None,duration_ms=None):
        if (random_seed is None)!=(duration_ms is None):raise ValueError('supply both random_seed and duration_ms to sample spikes')
        self.engine=engine;self.history=jnp.zeros((engine.kernel_length-1,engine.kernels.shape[1]),jnp.float32);self.elapsed=0
        self.frames_seen=0;self.frame_rate=None
        self.thresholds=None if random_seed is None else jax.random.uniform(jax.random.PRNGKey(random_seed),(len(engine.bank.node_ids),duration_ms),dtype=jnp.float32)

    def push_frames(self,frames,*,visual_fps=None):
        """Hold camera frames on the GPU using the configured visual frame rate."""
        if visual_fps is None:
            visual_fps = self.engine.bank.frame_rate if self.frame_rate is None else self.frame_rate
        if not np.isfinite(visual_fps) or visual_fps<=0:raise ValueError('visual_fps must be positive')
        if visual_fps>1000:raise ValueError('Frame rate cannot exceed the 1-ms LGN sampling rate.')
        if self.frame_rate is not None and self.frame_rate!=visual_fps:raise ValueError('Frame rate must remain constant within a stream.')
        spatial = self.engine.spatial(frames)
        first = self.frames_seen
        frames_seen = first + len(frames)
        stop=int(np.ceil(frames_seen*1000./visual_fps-1e-10))
        indices=np.floor(np.arange(self.elapsed,stop,dtype=np.float64)*visual_fps/1000.).astype(np.int32)-first
        result = self.push(spatial[indices])
        self.frames_seen = frames_seen
        self.frame_rate = visual_fps
        return result

    def push(self,spatial_drive):
        drive=jnp.asarray(spatial_drive,jnp.float32)
        if drive.ndim!=2 or drive.shape[1]!=self.engine.kernels.shape[1] or len(drive)<1:raise ValueError('drive must contain new 1-ms samples for every spatial unit')
        start=self.elapsed
        length=1<<(self.engine.kernel_length-1+len(drive)-1).bit_length()
        b=self.engine.bank
        self.history,rates,spikes=_stream_step(self.history,drive,self.engine._kernel_fft(length),
            self.thresholds,jnp.asarray(start),b.primary_unit,b.secondary_unit,b.transfer_code,
            b.primary_shift,b.secondary_shift,length=length)
        self.elapsed+=len(drive)
        return rates if self.thresholds is None else (rates,spikes)

@partial(jax.jit,static_argnames=['length'])
def _stream_step(history,drive,kernel_fft,thresholds,start,primary,secondary,code,shift,second_shift,*,length):
    combined=jnp.concatenate([history,drive],axis=0)
    linear=_convolve(combined,kernel_fft,length=length,keep_start=len(history),keep_count=len(drive))
    next_history=combined[-len(history):] if len(history) else history
    rates=_rates(linear,primary,secondary,code,shift,second_shift)
    if thresholds is None:return next_history,rates,None
    times=jnp.arange(len(drive))+start
    columns=jnp.clip(times-1,0,thresholds.shape[1]-1)
    spikes=(thresholds[:,columns]<jnp.clip(rates*.001,0.,.95))&((times>0)&(times<=thresholds.shape[1]))[None,:]
    return next_history,rates,spikes


class LgnRuntime:
    """Keep filters and causal history on the GPU; visual frame rate is independent of V1 dt."""
    def __init__(self, filter_bank):
        if jax.default_backend() != 'gpu':
            raise RuntimeError('ENACTOME requires a CUDA-enabled JAX installation and an available GPU.')
        kernels = [unit.native_temporal for unit in filter_bank.unit_specs]
        native = np.zeros((max(map(len, kernels)), len(kernels)), np.float32)
        for index, kernel in enumerate(kernels):
            native[:len(kernel), index] = kernel
        self.bank = prepare_device_lgn_filter_bank(filter_bank)
        self.engine = DeviceLgn(self.bank, native)
        self.frame_rate = float(filter_bank.frame_rate)
        self.frame_shape = filter_bank.frame_shape
        self.node_ids = self.bank.node_ids

    def evaluate(self, movie_data, *, random_seed=42, return_rates=False, duration_ms=None):
        movie = np.asarray(movie_data, np.float32)
        if movie.ndim != 3 or tuple(movie.shape[1:]) != tuple(self.frame_shape) or len(movie)<2 or not np.isfinite(movie).all():
            raise ValueError('Provide finite movie frames matching the filter geometry.')
        duration = np.floor((len(movie)-1)*1000/self.frame_rate+1e-9) if duration_ms is None else float(duration_ms)
        steps = int(round(duration))
        if steps < 1 or abs(steps-duration)>1e-5:
            raise ValueError('Movie duration must span an integer number of milliseconds.')
        start = time.perf_counter()
        rates = self.engine.movie_rates(movie, duration_ms=steps, visual_fps=self.frame_rate)
        seed = int(random_seed) if random_seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
        spikes = _sample_binned_spikes(rates, jnp.arange(1,steps+1), jnp.asarray(.001,jnp.float32), jax.random.PRNGKey(seed))
        events = spike_matrix_to_dict_device(spikes, self.node_ids)
        runtime = dict(engine='gpu', temporal_dt_ms=1., spike_dt_ms=1., visual_fps=self.frame_rate,
                       movie_sampling='zero_order_hold', sampling='seeded_bernoulli_1ms', random_seed=seed,
                       total_sec=time.perf_counter()-start)
        result = _make_lgn_output(events, self.node_ids, simulation_time=steps, runtime=runtime,
                                 rates=np.asarray(rates) if return_rates else None)
        if return_rates: result['rate_times_ms'] = np.arange(steps+1,dtype=float)
        return result

    def stream(self, *, random_seed=None, duration_ms=None):
        return self.engine.stream(random_seed=random_seed, duration_ms=duration_ms)


def evaluate_device_lgn_filter_bank(bank, movie_data, *, random_seed=42, spike_dt_ms=1., return_rates=False):
    """Evaluate a prepared GPU runtime at the fixed 1-ms LGN sampling interval."""
    if spike_dt_ms != 1.: raise ValueError('LGN spike sampling uses 1 ms.')
    return bank.evaluate(movie_data, random_seed=random_seed, return_rates=return_rates)
