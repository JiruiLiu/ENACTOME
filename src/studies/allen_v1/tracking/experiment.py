"""Complete V1 tracking with a recurrent GLIF3 controller and native Allen inputs."""
from pathlib import Path
from dataclasses import replace
import json
import time
import numpy as np
import jax
import jax.numpy as jnp
from enactome.paths import PACKAGE_ROOT, OUTPUTS
from enactome.sonata import build_processed_cache
from enactome.dynamics import initial_feature_state
from ..lgn import build_lgn_filter_bank
from ..lgn_gpu import LgnRuntime
from .model import build_tracking_network, simulation_l5e_control_features
from .tracking_io import make_stateful_simulation_fn
from .environment import TrackingConfig, generate_dot_trajectory, render_model_movie, control_target_positions
from .lgn import connected_lgn_node_indices, lgn_node_to_column_lookup
from .memory import physical_memory,project_features
from .controller import sequence
from .decoder import select_action
from .background import install
from .device_inputs import prepare

CONDITIONS=('intact','rewired_1','rewired_2','rewired_3')

def protocol():
    settings=json.loads((PACKAGE_ROOT/'configs/tracking_protocol.json').read_text())
    controller=settings['controller']
    for key in ['neurons','components','hidden_populations','neurons_per_population',
                'training_steps','batch_size','window_decisions']:
        if type(controller[key]) is not int or controller[key]<1:
            raise ValueError(f'controller.{key} must be a positive integer.')
    if type(controller['seed']) is not int or controller['seed']<0:
        raise ValueError('controller.seed must be a nonnegative integer.')
    for key in ['learning_rate','velocity_loss_weight']:
        value=controller[key]
        if not isinstance(value,(int,float)) or not np.isfinite(value) or value<0:
            raise ValueError(f'controller.{key} must be finite and nonnegative.')
    if controller['learning_rate']==0:raise ValueError('controller.learning_rate must be positive.')
    if controller['dt_ms']!=1 or controller['control_ms']!=50 or controller['memory_taus_ms']!=[20,60,180,540]:
        raise ValueError('The GLIF3 controller uses 1-ms integration, 50-ms decisions and memory timescales [20,60,180,540] ms.')
    neurons=controller['components']*len(controller['memory_taus_ms'])+controller['hidden_populations']*controller['neurons_per_population']+4
    if controller['neurons']!=neurons:raise ValueError('controller.neurons does not match the population sizes.')
    return settings

def model_path(condition):
    return OUTPUTS/'tracking'/condition/'model.npz'

def graph_path(condition):
    config=PACKAGE_ROOT/'configs/tracking_allen.json'
    source=build_processed_cache(model_config_path=config,cache_dir=OUTPUTS/'model_cache',
        network_sample_size=None,network_sample_seed=42,dt_ms=1.,rebuild=False)
    if condition=='intact':return source
    from .shuffle_v1_connectivity import write_shuffled_cache,INTERVENTION_GLOBAL_DEGREE
    destination=OUTPUTS/'tracking/connectivity'/condition/'network.pkl'
    if not destination.exists():
        destination.parent.mkdir(parents=True,exist_ok=True)
        write_shuffled_cache(source,destination,seed=20260729+int(condition[-1]),intervention=INTERVENTION_GLOBAL_DEGREE)
    return destination

class TrackingSystem:
    """Carry LGN, V1, memory and recurrent-controller states between decisions."""
    def __init__(self,condition='intact',model=None,*,sensory_only=False,event_capacity=262144):
        if condition not in CONDITIONS:raise ValueError('Unknown recurrent wiring condition.')
        settings=protocol();controller=settings['controller']
        self.config=TrackingConfig(**settings['trajectory'])
        self.sensory_only=sensory_only
        if not sensory_only:
            checkpoint=Path(model) if model is not None else model_path(condition)
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Train the {condition} controller first or select a checkpoint with --model: {checkpoint}")
            with np.load(checkpoint) as archive:
                self.model=dict(archive)
            self.parameters={k[6:]:jnp.asarray(v) for k,v in self.model.items() if k.startswith('model_')}
            components=controller['components'];width=controller['hidden_populations']
            if self.model['pca_rotation'].shape[0]!=components:
                raise ValueError('Controller components must match the sensory projection.')
            if self.parameters['encoder'].shape!=(components*(1+len(controller['memory_taus_ms'])),width) or self.parameters['direct'].shape!=(width,4):
                raise ValueError('Controller weights do not match the configured population sizes.')
        config_path=PACKAGE_ROOT/'configs/tracking_allen.json'
        indices=np.load(PACKAGE_ROOT/'configs/tracking_readout.npy')
        self.network=build_tracking_network(cache_file=graph_path(condition),model_config_path=config_path,
            tracking_config=replace(self.config,duration_sec=.05),readout_neurons=len(indices),
            l5e_indices=indices,numerical_quantum=.0001,max_events=event_capacity,
            edge_block_size=128,rate_filter_tau_ms=50.)
        install(self.network)
        self.simulate=make_stateful_simulation_fn(self.network)
        self.weights=jax.device_put(self.network.initial_params.synapse_weights)
        filters=build_lgn_filter_bank(PACKAGE_ROOT/'configs/lgn.json',frame_shape=(120,240),
            num_frames=401,frame_rate=40.,node_indices=connected_lgn_node_indices(self.network.bundle,config_path),
            cache_dir=OUTPUTS/'lgn_cache')
        self.lgn=LgnRuntime(filters)
        self.lookup=lgn_node_to_column_lookup(self.network.bundle,config_path)
        if not sensory_only:
            v=self.model
            if len(v['base_mean'])!=2*len(indices):
                raise ValueError('The sensory transform must match the configured readout cells.')
            self.project=jax.jit(lambda x:project_features(x,v))
            self.memory=jax.jit(lambda x,s:physical_memory(x,jnp.asarray(v['memory_mean']),jnp.asarray(v['memory_scale']),initial_state=s,return_final_state=True))
            self.control=jax.jit(lambda x,s:sequence(self.parameters,x,copies=controller['neurons_per_population'],initial_state=s,return_final_state=True))

    def trial(self,seed,*,steps=200,realtime=False,collect_features=False):
        if not 1<=steps<=200:raise ValueError('steps must be between 1 and 200.')
        trajectory=generate_dot_trajectory(self.config,int(seed));movie=render_model_movie(trajectory,self.config)
        targets=control_target_positions(trajectory,self.config)[:steps]
        stream=self.lgn.stream(random_seed=int(seed),duration_ms=10000)
        pack,background=prepare(self.network,self.lgn.bank,self.lookup,int(seed),control_steps=steps)
        state=initial_feature_state(self.network.constants,self.network.spec,1)
        memory_state=controller_state=None;cursor=np.array([59.5,119.5],np.float32)
        cursors=[cursor.copy()];actions=[];estimates=[];features=[];timing=[]
        origin=time.perf_counter()
        for step in range(steps):
            if realtime:time.sleep(max(0.,origin+step*.05+.025-time.perf_counter()))
            start=time.perf_counter();_,spikes=stream.push_frames(movie[step*2:step*2+2],visual_fps=40.)
            spikes.block_until_ready();lgn_done=time.perf_counter()
            inputs=pack(spikes,background,jnp.asarray(step));inputs.event_indices.block_until_ready();packed=time.perf_counter()
            if int(jnp.max(inputs.row_counts))>inputs.event_indices.shape[-1]:raise RuntimeError('Input event capacity exceeded.')
            result,state=self.simulate(self.weights,inputs,state);result.features.block_until_ready();simulated=time.perf_counter()
            if np.any(np.asarray(result.event_overflow)):raise RuntimeError('V1 event capacity exceeded.')
            raw=simulation_l5e_control_features(result,'rate-membrane')
            if collect_features or self.sensory_only:features.append(np.asarray(raw[0,0]))
            if self.sensory_only:continue
            pc=self.project(raw)
            (inputs,memory_spikes),memory_state=self.memory(pc,memory_state)
            (values,_,head_spikes,_),controller_state=self.control(inputs,controller_state)
            returned=np.asarray(values[0,0]);controlled=time.perf_counter()
            if float(memory_spikes)!=0 or float(head_spikes)!=0:raise RuntimeError('Subthreshold population emitted a spike.')
            action,cursor=select_action(returned[:2]*119.5+np.array([59.5,119.5],np.float32),cursor)
            cursors.append(cursor.copy());actions.append(action);estimates.append(returned);done=time.perf_counter()
            timing.append([1000*(lgn_done-start),1000*(packed-lgn_done),1000*(simulated-packed),1000*(controlled-simulated),1000*(done-controlled)])
        if self.sensory_only:return dict(features=np.asarray(features,np.float32),target_positions_yx=targets)
        cursors=np.asarray(cursors);distances=np.linalg.norm(cursors[1:]-targets,axis=-1)
        result=dict(target_positions_yx=targets,cursor_positions_yx=cursors,actions=np.array(actions),
                    distances_px=distances,estimates=np.asarray(estimates),component_ms=np.asarray(timing))
        if collect_features:result['features']=np.asarray(features,np.float32)
        return result


def extract_features(condition,seeds,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    system=TrackingSystem(condition,sensory_only=True)
    for seed in seeds:
        target=output/f'trajectory_{seed}.npz'
        if target.exists():continue
        trial=system.trial(seed,collect_features=True)
        np.savez_compressed(target,features=trial['features'],positions=trial['target_positions_yx'])
        print('Saved sensory features:',seed,flush=True)
