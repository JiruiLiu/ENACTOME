"""Allen spatial filters, 1-ms temporal kernels and GPU movie evaluation."""
from __future__ import annotations
import hashlib
import os
import pickle
import csv
import json
from enactome.paths import resource_manifest
from dataclasses import dataclass
from pathlib import Path
import h5py
from typing import Any, Dict, Optional, Union, List, Sequence, Tuple
import numpy as np
_LGN_SPEC_CACHE_VERSION = 4

@dataclass
class _UnitSpec:
    cell_index: int
    spatial: np.ndarray
    temporal: np.ndarray
    native_temporal: Optional[np.ndarray] = None

@dataclass
class _CellSpec:
    node_id: int
    unit_indices: Tuple[int, ...]
    transfer: str
    shifts: Tuple[float, ...]

@dataclass
class _MovieSpec:
    data: np.ndarray
    row_range: np.ndarray
    col_range: np.ndarray
    t_range: np.ndarray
    frame_rate: float
    eval_options: Dict[str, Any]

@dataclass
class LgnFilterBank:
    """Reusable Allen LGN filters for an in-memory movie geometry."""
    frame_shape: Tuple[int, int]
    num_frames: int
    frame_rate: float
    row_range: np.ndarray
    col_range: np.ndarray
    t_range: np.ndarray
    unit_specs: List[_UnitSpec]
    cell_specs: List[_CellSpec]
    meta: Dict[str, Any]
_SPONT_FR = {('sON', 'TF1'): 5.2, ('sON', 'TF2'): 3.533333333333333, ('sON', 'TF4'): 8.25, ('sON', 'TF8'): 1.7666666666666666, ('sON', 'TF15'): 10.879999999999995, ('sOFF', 'TF1'): 3.95, ('sOFF', 'TF2'): 4.5317777777777755, ('sOFF', 'TF4'): 3.67907407, ('sOFF', 'TF8'): 3.62, ('sOFF', 'TF15'): 5.075, ('tON', 'TF8'): 2.6, ('tOFF', 'TF1'): 5.5, ('tOFF', 'TF2'): 3.4095238095238303, ('tOFF', 'TF4'): 3.9445502645502764, ('tOFF', 'TF8'): 2.4377777777777867, ('tOFF', 'TF15'): 1.050666666666664}

def _read_json(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return json.load(f)

def _expand_manifest(value: Any, manifest: Dict[str, str], config_dir: Path) -> Any:
    if not isinstance(value, str):
        return value
    manifest = {**manifest, **resource_manifest()}
    expanded = value.replace('${configdir}', str(config_dir))
    for _ in range(10):
        updated = expanded
        for (key, raw) in manifest.items():
            raw_expanded = raw.replace('${configdir}', str(config_dir))
            for (inner_key, inner_raw) in manifest.items():
                raw_expanded = raw_expanded.replace(inner_key, inner_raw.replace('${configdir}', str(config_dir)))
            updated = updated.replace(key, raw_expanded)
        if updated == expanded:
            break
        expanded = updated
    return expanded

def _resolve_path(value: str, manifest: Dict[str, str], config_dir: Path) -> Path:
    expanded = Path(_expand_manifest(value, manifest, config_dir))
    return expanded if expanded.is_absolute() else config_dir / expanded

def _load_lgn_config(config_file: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(config_file).expanduser().resolve()
    config_dir = config_path.parent
    root = _read_json(config_path)
    network_path = _resolve_path(root['network'], {}, config_dir)
    simulation_path = _resolve_path(root['simulation'], {}, config_dir)
    network = _read_json(network_path)
    simulation = _read_json(simulation_path)
    network_manifest = network.get('manifest', {})
    simulation_manifest = simulation.get('manifest', {})
    nodes_entry = network['networks']['nodes'][0]
    return {'config_path': config_path, 'config_dir': simulation_path.parent, 'network': network, 'simulation': simulation, 'nodes_file': _resolve_path(nodes_entry['nodes_file'], network_manifest, network_path.parent), 'node_types_file': _resolve_path(nodes_entry['node_types_file'], network_manifest, network_path.parent), 'filter_models_dir': _resolve_path(network['components']['filter_models_dir'], network_manifest, network_path.parent), 'output_dir': _resolve_path(simulation['output']['output_dir'], simulation_manifest, simulation_path.parent)}

def _file_meta(path: Path) -> Dict[str, Any]:
    path = Path(path)
    stat = path.stat()
    return {'path': str(path), 'size': int(stat.st_size), 'mtime_ns': int(stat.st_mtime_ns)}

def _dir_meta(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows = []
    for item in sorted((p for p in path.rglob('*') if p.is_file())):
        stat = item.stat()
        rows.append({'path': str(item.relative_to(path)), 'size': int(stat.st_size), 'mtime_ns': int(stat.st_mtime_ns)})
    return rows

def _array_digest(value: np.ndarray) -> Dict[str, Any]:
    arr = np.ascontiguousarray(value)
    digest = hashlib.sha1()
    digest.update(str(arr.dtype).encode('utf-8'))
    digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    digest.update(arr.view(np.uint8))
    return {'dtype': str(arr.dtype), 'shape': tuple((int(v) for v in arr.shape)), 'sha1': digest.hexdigest()}

def _node_indices_key(node_indices: Optional[Sequence[int]]) -> Optional[Dict[str, Any]]:
    if node_indices is None:
        return None
    return _array_digest(np.asarray([int(v) for v in node_indices], dtype=np.int64))

def _lgn_spec_cache_payload(lgn_config: Dict[str, Any], movie: _MovieSpec, max_cells: Optional[int], node_indices: Optional[Sequence[int]]) -> Dict[str, Any]:
    return {'version': _LGN_SPEC_CACHE_VERSION, 'nodes': _file_meta(lgn_config['nodes_file']), 'node_types': _file_meta(lgn_config['node_types_file']), 'filter_models': _dir_meta(lgn_config['filter_models_dir']), 'max_cells': None if max_cells is None else int(max_cells), 'node_indices': _node_indices_key(node_indices), 'movie_grid': {'data_shape': tuple((int(v) for v in movie.data.shape)), 'row_range': _array_digest(movie.row_range), 'col_range': _array_digest(movie.col_range), 't_range': _array_digest(movie.t_range), 'frame_rate': float(movie.frame_rate)}}

def _spec_cache_path(config_file: Union[str, Path], cache_payload: Dict[str, Any], cache_dir: Optional[Union[str, Path]]) -> Path:
    cache_root = Path(cache_dir) if cache_dir is not None else Path(config_file).expanduser().resolve().parent / '.cache' / 'lgn_specs'
    key = hashlib.sha1(json.dumps(cache_payload, sort_keys=True).encode('utf-8')).hexdigest()
    return cache_root / f'{key}.pkl'

def _load_spec_cache(cache_path: Path, cache_payload: Dict[str, Any]) -> Optional[Tuple[List[_UnitSpec], List[_CellSpec], Dict[str, Any]]]:
    if not cache_path.exists():
        return None
    try:
        with cache_path.open('rb') as f:
            cached = pickle.load(f)
    except (pickle.UnpicklingError, EOFError):
        return None
    if not isinstance(cached, dict) or cached.get('payload') != cache_payload:
        return None
    units, cells, meta = (cached.get(key) for key in ('unit_specs', 'cell_specs', 'meta'))
    if not isinstance(units, list) or not isinstance(cells, list) or not isinstance(meta, dict):
        return None
    if not all(isinstance(unit, _UnitSpec) for unit in units) or not all(isinstance(cell, _CellSpec) for cell in cells):
        return None
    return (units, cells, meta)

def _save_spec_cache(cache_path: Path, cache_payload: Dict[str, Any], unit_specs: List[_UnitSpec], cell_specs: List[_CellSpec], meta: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp_path.open('wb') as f:
        pickle.dump({'payload': cache_payload, 'unit_specs': unit_specs, 'cell_specs': cell_specs, 'meta': meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, cache_path)

def _make_grating_movie(params: Dict[str, Any], tstop_ms: float) -> _MovieSpec:
    frame_rate = float(params.get('frame_rate', 1000.0))
    row_size = float(params['row_size'])
    col_size = float(params['col_size'])
    cpd = float(params.get('cpd', 0.05))
    temporal_f = float(params.get('temporal_f', 4.0))
    theta = float(params.get('theta', 45.0))
    phase = float(params.get('phase', 0.0))
    contrast = float(params.get('contrast', 1.0))
    y_dir = params.get('y_dir', 'down')
    gray_screen_dur = float(params.get('gray_screen_dur', 0.0)) / 1000.0
    t_max = float(tstop_ms) / 1000.0
    degrees_per_pixel = params.get('degrees_per_pixel')
    if degrees_per_pixel is None:
        degrees_per_pixel = 1.0 / (cpd * 10.0)
    degrees_per_pixel = float(degrees_per_pixel)
    row_range = np.linspace(0, row_size, int(row_size / degrees_per_pixel), endpoint=True)
    col_range = np.linspace(0, col_size, int(col_size / degrees_per_pixel), endpoint=True)
    n_grating = int(round(frame_rate * (t_max - gray_screen_dur))) + 1
    time_range = np.linspace(0, t_max - gray_screen_dur, n_grating, endpoint=True)
    (tt, yy, xx) = np.meshgrid(time_range, row_range, col_range, indexing='ij')
    if y_dir == 'up':
        theta_rad = np.deg2rad(theta)
    elif y_dir == 'down':
        theta_rad = np.deg2rad(-theta)
    else:
        raise ValueError("y_dir must be 'up' or 'down'.")
    xy = xx * np.cos(theta_rad) + yy * np.sin(theta_rad)
    data = contrast * np.sin(2 * np.pi * (cpd * xy - temporal_f * tt) + np.deg2rad(phase))
    if params.get('row_size_new') is not None:
        row_range = np.linspace(0, float(params['row_size_new']), data.shape[1], endpoint=True)
    if params.get('col_size_new') is not None:
        col_range = np.linspace(0, float(params['col_size_new']), data.shape[2], endpoint=True)
    if gray_screen_dur > 0.0:
        n_gray = len(np.arange(gray_screen_dur * frame_rate + 1.0))
        gray = np.zeros((n_gray, len(row_range), len(col_range)), dtype=np.float64)
        data = np.concatenate((gray, data[1:]), axis=0)
    t_range = np.arange(data.shape[0], dtype=np.float64) / frame_rate
    return _MovieSpec(data=np.asarray(data, dtype=np.float64), row_range=np.asarray(row_range, dtype=np.float64), col_range=np.asarray(col_range, dtype=np.float64), t_range=t_range, frame_rate=frame_rate, eval_options=dict(params.get('evaluation_options', {})))

def _load_movie_from_config(lgn_config: Dict[str, Any]) -> _MovieSpec:
    run_cfg = lgn_config['simulation']['run']
    inputs = lgn_config['simulation'].get('inputs', {})
    if len(inputs) != 1:
        raise NotImplementedError('The JAX LGN path currently expects one movie input.')
    params = dict(next(iter(inputs.values())))
    input_type = params.pop('input_type', 'movie')
    module = params.pop('module', input_type)
    if input_type != 'movie':
        raise NotImplementedError(f'Unsupported LGN input_type: {input_type}')
    if module == 'grating':
        return _make_grating_movie(params, tstop_ms=float(run_cfg['tstop']))
    if module == 'movie':
        data_file = params.get('data_file')
        if data_file is None:
            data = np.asarray(params['data'], dtype=np.float64)
        else:
            data_path = _resolve_path(data_file, {}, lgn_config['config_dir'])
            data = np.load(data_path)
            if isinstance(data, np.lib.npyio.NpzFile):
                data = data[next(iter(data.keys()))]
        frame_rate = float(params['frame_rate'])
        t_range = params.get('t_range')
        if t_range is None:
            t_range = np.arange(data.shape[0], dtype=np.float64) / frame_rate
        return _MovieSpec(data=np.asarray(data, dtype=np.float64), row_range=np.asarray(params.get('row_range', np.arange(data.shape[1])), dtype=np.float64), col_range=np.asarray(params.get('col_range', np.arange(data.shape[2])), dtype=np.float64), t_range=np.asarray(t_range, dtype=np.float64), frame_rate=frame_rate, eval_options=dict(params.get('evaluation_options', {})))
    raise NotImplementedError(f'Unsupported LGN movie module: {module}')

def _read_node_types(path: Path) -> Dict[int, Dict[str, str]]:
    with open(path, 'r', newline='') as f:
        rows = csv.DictReader(f, delimiter=' ', skipinitialspace=True)
        return {int(row['node_type_id']): row for row in rows}

def _load_filter_params(filter_dir: Path, name: Optional[str]) -> Dict[str, Any]:
    if not name:
        return {}
    return _read_json(filter_dir / name)

def _temporal_kernel_data(weights: Sequence[float], kpeaks: Sequence[float], delays: Sequence[float]) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    kpeaks = np.asarray(kpeaks, dtype=np.float64)
    delays = np.asarray(delays, dtype=np.float64).astype(int)
    b = 0.3
    nkt = 600
    yrnge = np.log(np.asarray([100.0, 200.0]) + b)
    db = yrnge[1] - yrnge[0]
    kt0 = np.arange(0, np.exp(yrnge[1] + 2 * db) - b, 1.0)
    x = np.log(kt0 + b)
    centers = np.log(kpeaks)
    basis = []
    for center in centers:
        phase = np.clip((x - center) * np.pi / db / 2.0, -np.pi, np.pi)
        basis.append((np.cos(phase) + 1.0) / 2.0)
    kbasis = np.flipud(np.stack(basis, axis=1))
    if kbasis.shape[0] < nkt:
        kbasis = np.concatenate((np.zeros((nkt - kbasis.shape[0], 2)), kbasis), axis=0)
    elif kbasis.shape[0] > nkt:
        kbasis = kbasis[-1 - nkt:-1, :]
    kbasis = kbasis / np.sqrt(np.sum(kbasis ** 2, axis=0, keepdims=True))
    first = np.concatenate((kbasis[:, 0], np.zeros((delays[0],), dtype=np.float64)), axis=0)
    second = np.concatenate((kbasis[:, 1], np.zeros((delays[1],), dtype=np.float64)), axis=0)
    second = second[int(delays[1] - delays[0]):]
    delayed = np.stack((first, second), axis=1)
    delayed = delayed / np.sqrt(np.sum(delayed ** 2, axis=0, keepdims=True))
    return (delayed @ weights)[::-1]

def _cross_from_above(values: np.ndarray, threshold: float) -> np.ndarray:
    return np.nonzero((values[:-1] >= threshold) & (values[1:] < threshold))[0] + 1

def _tcross_index(kernel_data: np.ndarray) -> int:
    max_ind = int(np.argmax(kernel_data))
    min_ind = int(np.argmin(kernel_data))
    crossing = _cross_from_above(kernel_data[max_ind:min_ind], 0.0)
    if len(crossing) == 0:
        raise ValueError('Temporal kernel does not cross zero from above.')
    return int(max_ind + crossing[0])

def _two_subunit_temporal(weights: Sequence[float], kpeaks: Sequence[float], delays: Sequence[float], ttp_exp: float) -> Tuple[np.ndarray, float]:
    base = _temporal_kernel_data(weights, kpeaks, delays)
    tcross = _tcross_index(base)
    kernel_sum = float(base[:tcross].sum())
    offset = float(ttp_exp) - tcross
    if offset < 0:
        raise ValueError('Temporal delay offset is negative.')
    return (_temporal_kernel_data(weights, kpeaks, np.asarray(delays, dtype=np.float64) + offset), kernel_sum)

def _temporal_full_from_data(kernel_data: np.ndarray, t_range: np.ndarray) -> np.ndarray:
    from scipy.interpolate import interp1d
    t_support = np.arange(0, len(kernel_data) * 0.001, 0.001)
    interpolation = interp1d(t_support, kernel_data, fill_value=0, bounds_error=False, assume_sorted=True)
    kernel_array = interpolation(t_range)
    nonzero = np.where(np.abs(kernel_array) > 0.0)[0]
    if len(nonzero) == 0:
        return np.zeros(0, dtype=np.float64)
    return kernel_array[:int(nonzero.max()) + 1][::-1]

def _spatial_full(row_range: np.ndarray, col_range: np.ndarray, translate: Tuple[float, float], sigma: Tuple[float, float], rotation: float, amplitude: float) -> np.ndarray:
    from scipy import ndimage
    from skimage import transform
    row_range = np.asarray(row_range, dtype=np.float64)
    col_range = np.asarray(col_range, dtype=np.float64)
    (h, w) = (len(col_range), len(row_range))
    spatial = np.zeros((h, w), dtype=np.float64)
    if h % 2 == 0 and w % 2 == 0:
        for ii in range(2):
            for jj in range(2):
                spatial[int(h / 2) + ii - 1, int(w / 2) + jj - 1] = 0.25
    elif h % 2 == 0 and w % 2 != 0:
        for ii in range(2):
            spatial[int(h / 2) + ii - 1, int(w / 2)] = 0.25
    elif h % 2 != 0 and w % 2 == 0:
        for jj in range(2):
            spatial[int(h / 2), int(w / 2) + jj - 1] = 0.25
    else:
        spatial[int(h / 2), int(w / 2)] = 0.25
    col_step = col_range[1] - col_range[0]
    row_step = row_range[1] - row_range[0]
    spatial = ndimage.gaussian_filter(spatial, (float(sigma[0]) / col_step, float(sigma[1]) / row_step), mode='nearest', cval=0)
    (shift_y, shift_x) = np.asarray(spatial.shape, dtype=np.float64) / 2.0
    rotation_matrix = transform.SimilarityTransform(translation=[-shift_x, -shift_y]) + (transform.SimilarityTransform(rotation=np.deg2rad(rotation)) + transform.SimilarityTransform(translation=[shift_x, shift_y]))
    translation_x = float(translate[1]) / row_step
    translation_y = -float(translate[0]) / col_step
    translation_matrix = transform.SimilarityTransform(translation=[-translation_x, translation_y])
    origin = (0.0, 0.0)
    center_y = -(origin[0] - (col_range[-1] + col_range[0]) / 2.0) / col_step
    center_x = (origin[1] - (row_range[-1] + row_range[0]) / 2.0) / row_step
    translation_matrix += transform.SimilarityTransform(translation=[-center_x, center_y])
    kernel_data = transform.warp(spatial, translation_matrix + rotation_matrix)
    above = np.abs(kernel_data) > 0
    start0 = int(np.argmax(np.max(above, axis=1)))
    end0 = int(above.shape[0] - np.argmax(np.max(above[::-1, :], axis=1)))
    start1 = int(np.argmax(np.max(above, axis=0)))
    end1 = int(above.shape[1] - np.argmax(np.max(above[:, ::-1], axis=0)))
    (col_inds, row_inds) = [values.flatten() for values in np.meshgrid(range(start0, end0), range(start1, end1), indexing='ij')]
    kernel = kernel_data[col_inds, row_inds]
    kernel = kernel / abs(kernel.sum())
    full = np.zeros((len(row_range), len(col_range)), dtype=np.float64)
    full[row_inds, col_inds] = kernel * float(amplitude)
    return full.reshape(-1)

def _node_value(group_data: Dict[str, np.ndarray], name: str, index: int, default: Any=None) -> Any:
    values = group_data.get(name)
    if values is None:
        return default
    return values[index]

def _weights(group_data: Dict[str, np.ndarray], index: int, prefix: str='dom') -> List[float]:
    return [float(_node_value(group_data, f'weight_{prefix}_0', index)), float(_node_value(group_data, f'weight_{prefix}_1', index))]

def _kpeaks(group_data: Dict[str, np.ndarray], index: int, prefix: str='dom') -> List[float]:
    return [float(_node_value(group_data, f'kpeaks_{prefix}_0', index)), float(_node_value(group_data, f'kpeaks_{prefix}_1', index))]

def _delays(group_data: Dict[str, np.ndarray], index: int, prefix: str='dom') -> List[float]:
    return [float(_node_value(group_data, f'delay_{prefix}_0', index)), float(_node_value(group_data, f'delay_{prefix}_1', index))]

def _spontaneous_rate(model_name: str) -> float:
    parts = model_name.split('_')
    cell_type = parts[0]
    tf = parts[1] if len(parts) > 1 else 'TF8'
    key = (cell_type, tf)
    if key not in _SPONT_FR:
        raise NotImplementedError(f'Missing spontaneous firing rate for {model_name}.')
    return float(_SPONT_FR[key])

def _append_unit(unit_specs: List[_UnitSpec], cell_index: int, movie: _MovieSpec, translate: Tuple[float, float], sigma: Tuple[float, float], rotation: float, amplitude: float, temporal: np.ndarray, native_temporal: np.ndarray) -> int:
    spatial = _spatial_full(movie.row_range, movie.col_range, translate, sigma, rotation, amplitude)
    unit_specs.append(_UnitSpec(cell_index=cell_index, spatial=spatial, temporal=temporal, native_temporal=native_temporal))
    return len(unit_specs) - 1

def _build_lgn_specs(lgn_config: Dict[str, Any], movie: _MovieSpec, max_cells: Optional[int]=None, node_indices: Optional[Sequence[int]]=None) -> Tuple[List[_UnitSpec], List[_CellSpec], Dict[str, Any]]:
    node_types = _read_node_types(lgn_config['node_types_file'])
    filter_dir = lgn_config['filter_models_dir']
    unit_specs: List[_UnitSpec] = []
    cell_specs: List[_CellSpec] = []
    filter_cache: Dict[str, Dict[str, Any]] = {}
    with h5py.File(lgn_config['nodes_file'], 'r') as f:
        nodes = f['nodes/lgn']
        node_ids = nodes['node_id'][:]
        node_type_ids = nodes['node_type_id'][:]
        group_ids = nodes['node_group_id'][:]
        group_indices = nodes['node_group_index'][:]
        group_data = {int(group_id): {name: ds[:] for (name, ds) in nodes[str(group_id)].items()} for group_id in np.unique(group_ids)}
    if node_indices is None:
        limit = len(node_ids) if max_cells is None else min(int(max_cells), len(node_ids))
        selected_indices = range(limit)
    else:
        selected_indices = [int(index) for index in node_indices]
    for (cell_index, node_index) in enumerate(selected_indices):
        node_id = int(node_ids[node_index])
        node_type = node_types[int(node_type_ids[node_index])]
        model_name = node_type.get('model_name') or node_type['model_template'].split(':', 1)[1]
        group = group_data[int(group_ids[node_index])]
        group_index = int(group_indices[node_index])
        x = float(_node_value(group, 'x', group_index))
        y = float(_node_value(group, 'y', group_index))
        spatial_size = float(_node_value(group, 'spatial_size', group_index))
        sigma = (spatial_size / 3.0, spatial_size / 3.0)
        rotation = float(_node_value(group, 'spatial_rotation', group_index, 0.0) or 0.0)
        translate = (x, y)
        dynamics_name = node_type.get('dynamics_params')
        if dynamics_name and dynamics_name not in filter_cache:
            filter_cache[dynamics_name] = _load_filter_params(filter_dir, dynamics_name)
        if model_name in ('sONsOFF_001', 'sONsOFF'):
            (son_kernel, son_sum) = _two_subunit_temporal(_weights(group, group_index, 'non_dom'), _kpeaks(group, group_index, 'non_dom'), _delays(group, group_index, 'non_dom'), 121.0)
            (soff_kernel, soff_sum) = _two_subunit_temporal(_weights(group, group_index, 'dom'), _kpeaks(group, group_index, 'dom'), _delays(group, group_index, 'dom'), 115.0)
            spont = 4.0
            amp_on = 1.0
            max_roff = 35.0
            max_ron = 21.0
            amp_off = -(max_roff / max_ron) * (son_sum / soff_sum) * amp_on - spont * (max_roff - max_ron) / (max_ron * soff_sum)
            sf_sep = float(_node_value(group, 'sf_sep', group_index))
            angle = float(_node_value(group, 'tuning_angle', group_index))
            non_dom_translate = (np.cos(angle * np.pi / 180.0) * sf_sep + x, np.sin(angle * np.pi / 180.0) * sf_sep + y)
            dom_unit = _append_unit(unit_specs, cell_index, movie, translate, sigma, rotation, amp_off, _temporal_full_from_data(soff_kernel, movie.t_range), soff_kernel)
            non_dom_unit = _append_unit(unit_specs, cell_index, movie, non_dom_translate, sigma, rotation, amp_on, _temporal_full_from_data(son_kernel, movie.t_range), son_kernel)
            cell_specs.append(_CellSpec(node_id, (dom_unit, non_dom_unit), 'sum_shifted_relu', (0.5 * spont, 0.5 * spont)))
        elif model_name in ('sONtOFF_001', 'sONtOFF'):
            (son_kernel, son_sum) = _two_subunit_temporal(_weights(group, group_index, 'non_dom'), _kpeaks(group, group_index, 'non_dom'), _delays(group, group_index, 'non_dom'), 93.5)
            (toff_kernel, toff_sum) = _two_subunit_temporal(_weights(group, group_index, 'dom'), _kpeaks(group, group_index, 'dom'), _delays(group, group_index, 'dom'), 64.8)
            spont = 5.5
            amp_on = 1.0
            max_roff = 46.0
            max_ron = 31.0
            amp_off = -0.7 * (max_roff / max_ron) * (son_sum / toff_sum) * amp_on - spont * (max_roff - max_ron) / (max_ron * toff_sum)
            sf_sep = float(_node_value(group, 'sf_sep', group_index))
            angle = float(_node_value(group, 'tuning_angle', group_index))
            non_dom_translate = (np.cos(angle * np.pi / 180.0) * sf_sep + x, np.sin(angle * np.pi / 180.0) * sf_sep + y)
            dom_unit = _append_unit(unit_specs, cell_index, movie, translate, sigma, rotation, amp_off, _temporal_full_from_data(toff_kernel, movie.t_range), toff_kernel)
            non_dom_unit = _append_unit(unit_specs, cell_index, movie, non_dom_translate, sigma, rotation, amp_on, _temporal_full_from_data(son_kernel, movie.t_range), son_kernel)
            cell_specs.append(_CellSpec(node_id, (dom_unit, non_dom_unit), 'sum_shifted_relu', (0.5 * spont, 0.5 * spont)))
        else:
            amplitude = 1.0 if 'ON' in model_name else -1.0
            native_temporal = _temporal_kernel_data(_weights(group, group_index, 'dom'), _kpeaks(group, group_index, 'dom'), _delays(group, group_index, 'dom'))
            temporal = _temporal_full_from_data(native_temporal, movie.t_range)
            unit = _append_unit(unit_specs, cell_index, movie, translate, sigma, rotation, amplitude, temporal, native_temporal)
            cell_specs.append(_CellSpec(node_id, (unit,), 'shifted_relu', (_spontaneous_rate(model_name),)))
    meta = {'config': lgn_config, 'n_cells': len(cell_specs), 'n_units': len(unit_specs), 'simulation_time': float(lgn_config['simulation']['run']['tstop'])}
    return (unit_specs, cell_specs, meta)

def _load_lgn_specs(config_file: Union[str, Path], max_cells: Optional[int]=None, node_indices: Optional[Sequence[int]]=None, use_cache: bool=True, rebuild_cache: bool=False, cache_dir: Optional[Union[str, Path]]=None) -> Tuple[_MovieSpec, List[_UnitSpec], List[_CellSpec], Dict[str, Any]]:
    lgn_config = _load_lgn_config(config_file)
    movie = _load_movie_from_config(lgn_config)
    cache_payload = _lgn_spec_cache_payload(lgn_config, movie, max_cells, node_indices)
    cache_path = _spec_cache_path(config_file, cache_payload, cache_dir)
    if use_cache and (not rebuild_cache):
        cached = _load_spec_cache(cache_path, cache_payload)
        if cached is not None:
            (unit_specs, cell_specs, meta) = cached
            meta = dict(meta)
            meta['cache'] = {'hit': True, 'path': str(cache_path)}
            return (movie, unit_specs, cell_specs, meta)
    (unit_specs, cell_specs, meta) = _build_lgn_specs(lgn_config, movie, max_cells=max_cells, node_indices=node_indices)
    meta = dict(meta)
    meta['cache'] = {'hit': False, 'path': str(cache_path) if use_cache else ''}
    if use_cache:
        _save_spec_cache(cache_path, cache_payload, unit_specs, cell_specs, meta)
    return (movie, unit_specs, cell_specs, meta)

def build_lgn_filter_bank(config_file: Union[str, Path], *, frame_shape: Tuple[int, int], num_frames: int, frame_rate: float=60., node_indices: Optional[Sequence[int]]=None, max_cells: Optional[int]=None, row_range: Optional[np.ndarray]=None, col_range: Optional[np.ndarray]=None, use_cache: bool=True, rebuild_cache: bool=False, cache_dir: Optional[Union[str, Path]]=None) -> LgnFilterBank:
    """Build reusable Allen LGN filters for generated in-memory movies."""
    (height, width) = (int(frame_shape[0]), int(frame_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError('frame_shape must contain positive dimensions')
    if int(num_frames) < 2:
        raise ValueError('num_frames must be at least 2')
    if float(frame_rate) <= 0.0:
        raise ValueError('frame_rate must be positive')
    if node_indices is not None and max_cells is not None:
        raise ValueError('node_indices and max_cells are mutually exclusive')
    resolved_rows = np.asarray(np.arange(height, dtype=np.float64) if row_range is None else row_range, dtype=np.float64)
    resolved_cols = np.asarray(np.arange(width, dtype=np.float64) if col_range is None else col_range, dtype=np.float64)
    if resolved_rows.shape != (height,) or resolved_cols.shape != (width,):
        raise ValueError('row_range and col_range must match frame_shape')
    times = np.arange(int(num_frames), dtype=np.float64) / float(frame_rate)
    template = _MovieSpec(data=np.empty((int(num_frames), height, width), dtype=np.float32), row_range=resolved_rows, col_range=resolved_cols, t_range=times, frame_rate=float(frame_rate), eval_options={'separable': True})
    lgn_config = _load_lgn_config(config_file)
    payload = _lgn_spec_cache_payload(lgn_config, template, max_cells, node_indices)
    cache_path = _spec_cache_path(config_file, payload, cache_dir)
    cached = None
    if use_cache and (not rebuild_cache):
        cached = _load_spec_cache(cache_path, payload)
    if cached is None:
        (unit_specs, cell_specs, meta) = _build_lgn_specs(lgn_config, template, max_cells=max_cells, node_indices=node_indices)
        if use_cache:
            _save_spec_cache(cache_path, payload, unit_specs, cell_specs, meta)
        cache_hit = False
    else:
        (unit_specs, cell_specs, meta) = cached
        cache_hit = True
    resolved_meta = dict(meta)
    resolved_meta['simulation_time'] = 1000.0 * float(times[-1])
    resolved_meta['cache'] = {'hit': cache_hit, 'path': str(cache_path) if use_cache else ''}
    return LgnFilterBank(frame_shape=(height, width), num_frames=int(num_frames), frame_rate=float(frame_rate), row_range=resolved_rows, col_range=resolved_cols, t_range=times, unit_specs=unit_specs, cell_specs=cell_specs, meta=resolved_meta)

def _make_lgn_output(spike_data: Dict[int, List[float]], node_ids: Sequence[int], simulation_time: float, runtime: Optional[Dict[str, float]]=None, rates: Optional[np.ndarray]=None) -> Dict[str, Any]:
    virtual_pop_format = {}
    for (node_id, spike_times) in spike_data.items():
        virtual_pop_format[int(node_id)] = {'spike_times': spike_times, 'spike_weights': [1.0] * len(spike_times), 'precise_times': True, 'start_time': 0.0, 'stop_time': None}
    output: Dict[str, Any] = {'virtual_population_format': virtual_pop_format, 'spike_data': spike_data, 'node_ids': sorted(spike_data.keys()), 'all_node_ids': [int(node_id) for node_id in node_ids], 'n_cells': len(spike_data), 'n_total_cells': len(node_ids), 'n_spikes': sum((len(spikes) for spikes in spike_data.values())), 'simulation_time': simulation_time, 'runtime': runtime or {}}
    if rates is not None:
        output['rates'] = rates
    return output

def convert_to_raster_format(lgn_output):
    """Convert an LGN output dictionary into ``{node_id: spike_times_ms}``."""
    raster_format = {}
    spike_data = lgn_output['spike_data']
    for (node_id, spike_times) in spike_data.items():
        raster_format[node_id] = np.array(spike_times, dtype=np.float64)
    return raster_format

def load_spikes_from_h5(h5_file_path: Union[str, Path], population: str='lgn') -> Dict[int, np.ndarray]:
    """Load SONATA spike HDF5 data as ``{node_id: sorted_spike_times_ms}``."""
    raster_data = {}
    with h5py.File(h5_file_path, 'r') as f:
        pop_group = f['spikes'][population]
        node_ids = pop_group['node_ids'][:]
        timestamps = pop_group['timestamps'][:]
        unique_nodes = np.unique(node_ids)
        for node_id in unique_nodes:
            mask = node_ids == node_id
            spike_times = timestamps[mask]
            spike_times = np.sort(spike_times)
            raster_data[int(node_id)] = spike_times
    return raster_data

def evaluate_lgn_filter_bank(filter_bank, movie_data, *, random_seed=42, return_rates=False):
    """Hold visual frames on the 1-ms LGN time grid and evaluate on the GPU."""
    from .lgn_gpu import LgnRuntime
    return LgnRuntime(filter_bank).evaluate(movie_data, random_seed=random_seed, return_rates=return_rates)


def run_lgn_jax_simulation(config_file, *, random_seed=42, max_cells=None,
                           return_rates=False, use_cache=True, rebuild_cache=False,
                           cache_dir=None):
    """Generate Allen LGN responses from a stimulus configuration."""
    movie, units, cells, meta = _load_lgn_specs(config_file, max_cells=max_cells,
        use_cache=use_cache, rebuild_cache=rebuild_cache, cache_dir=cache_dir)
    bank = LgnFilterBank(tuple(movie.data.shape[1:]), len(movie.data), movie.frame_rate,
        movie.row_range, movie.col_range, movie.t_range, units, cells, meta)
    return evaluate_lgn_filter_bank(bank, movie.data, random_seed=random_seed, return_rates=return_rates)

run_lgn_simulation = run_lgn_jax_simulation
