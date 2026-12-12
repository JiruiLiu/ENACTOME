"""Generate tracking stimuli and connected Allen LGN input events."""
from __future__ import annotations

import argparse

import json

import os

import shutil



from enactome.paths import PACKAGE_ROOT, OUTPUTS, EXPERIMENT_DATA

CONFIG = PACKAGE_ROOT / 'configs/tracking_allen.json'

PROTOCOL = PACKAGE_ROOT / 'configs/tracking_protocol.json'

INPUTS = EXPERIMENT_DATA / 'tracking'

DATASET = OUTPUTS / 'tracking/dataset'

CACHE = OUTPUTS / 'model_cache/full_v1.pkl'

def generate(seeds=None, skip_connectivity=False, regenerate=False):
    import numpy as np
    from enactome.sonata import build_processed_cache
    from enactome.inputs import build_bundle
    from enactome.studies.allen_v1.lgn import build_lgn_filter_bank
    from enactome.studies.allen_v1.orientation.stimuli import generate_bkg_spikes
    from .dataset import TrackingTrajectoryRecord, save_trajectory_record
    from .environment import TrackingConfig, generate_dot_trajectory, rollout_expert, control_target_positions, render_model_movie
    from .lgn import connected_lgn_node_indices
    from ..lgn_gpu import LgnRuntime, evaluate_device_lgn_filter_bank
    from .seed_specs import parse_seed_spec
    from .shuffle_v1_connectivity import write_shuffled_cache, INTERVENTION_GLOBAL_DEGREE
    protocol = json.loads(PROTOCOL.read_text())
    config = TrackingConfig(**protocol['trajectory'])
    INPUTS.mkdir(parents=True, exist_ok=True)
    saved_protocol = INPUTS / 'protocol.json'
    if saved_protocol.exists() and json.loads(saved_protocol.read_text()) != protocol:
        raise ValueError('Tracking protocol changed: select a fresh ENACTOME_OUTPUTS directory')
    saved_protocol.write_text(json.dumps(protocol, indent=2) + '\n')
    generate_bkg_spikes(INPUTS / 'background_spikes.h5', duration_ms=config.duration_sec * 1000.0 + 1000.0, seed=42, rate_hz=protocol['background_rate_hz'])
    source = build_processed_cache(model_config_path=CONFIG, cache_dir=CACHE.parent, network_sample_size=None, network_sample_seed=42, dt_ms=1.0, rebuild=False)
    if source.resolve() != CACHE.resolve():
        shutil.copy2(source, CACHE)
    bundle = build_bundle(CACHE, CONFIG)
    node_indices = connected_lgn_node_indices(bundle, CONFIG)
    bank = build_lgn_filter_bank(PACKAGE_ROOT / 'configs/lgn.json', frame_shape=(config.height, config.width), num_frames=config.visual_steps + 1, frame_rate=float(config.visual_fps), node_indices=node_indices, use_cache=True, cache_dir=OUTPUTS / 'tracking/lgn_cache')
    device_bank = LgnRuntime(bank)
    DATASET.mkdir(parents=True, exist_ok=True)
    for (split, specification) in ({'requested': seeds} if seeds else protocol['splits']).items():
        for seed in parse_seed_spec(specification):
            destination = DATASET / f'trajectory_seed{seed:06d}.npz'
            if destination.exists() and (not regenerate):
                continue
            trajectory = generate_dot_trajectory(config, seed)
            expert = rollout_expert(control_target_positions(trajectory, config), config)
            response = evaluate_device_lgn_filter_bank(device_bank, render_model_movie(trajectory, config), random_seed=seed, spike_dt_ms=1.0, return_rates=False)
            record = TrackingTrajectoryRecord(config, trajectory, expert, {int(node): np.asarray(times, dtype=np.float64) for (node, times) in response['spike_data'].items()}, dict(response['runtime']))
            save_trajectory_record(destination, record)
            print(destination, flush=True)
    if skip_connectivity:
        return
    for seed in (20260730, 20260731, 20260732):
        destination = OUTPUTS / 'tracking/connectivity' / f'rewired_{seed-20260729}/network.pkl'
        if not destination.exists():
            write_shuffled_cache(CACHE, destination, seed=seed, intervention=INTERVENTION_GLOBAL_DEGREE)

def main():
    parser=argparse.ArgumentParser(description='Generate visual tracking trajectories and Allen inputs.')
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--seeds',default=None)
    parser.add_argument('--phase',choices=['generate'],default='generate')
    parser.add_argument('--skip-connectivity',action='store_true')
    parser.add_argument('--regenerate',action='store_true')
    args=parser.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    generate(args.seeds,skip_connectivity=args.skip_connectivity,regenerate=args.regenerate)

if __name__=='__main__':main()

