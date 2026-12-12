"""NEST reference implementation for GLIF3 simulation comparisons."""

import nest
nest.set_verbosity('M_ERROR')
import numpy as np
from typing import Dict, Optional, Tuple, List


class NESTGLIF3Network:
    """NEST GLIF3 network with multiple cell types and BMTK-style edge data."""
    
    def __init__(self, 
                 num_neurons: int,
                 neuron_params: Dict,
                 edge_data: Dict,
                 neuron_types: Optional[List[str]] = None,
                 dt: float = 0.1,
                 virtual_nodes: Optional[Dict] = None,
                 virtual_edge_data: Optional[Dict] = None,
                 use_stdp: bool = False,
                 stdp_params: Optional[Dict] = None):
        """Initialize a NEST network with recurrent and virtual input connections.

        Time step and delays are in milliseconds. Cell parameters may be shared or
        keyed by cell type. Edge data specify source/target IDs, weights, delays,
        synapse counts and receptor types. STDP applies to excitatory recurrent edges.
        """
        self.num_neurons = num_neurons
        self.dt = dt
        self.neuron_params = neuron_params
        self.edge_data = edge_data
        self.neuron_types = neuron_types
        self.virtual_nodes_config = virtual_nodes or {}
        self.virtual_edge_data = virtual_edge_data or {}
        self.use_stdp = use_stdp
        self.stdp_params = stdp_params
        
        nest.ResetKernel()
        nest.resolution = dt
        
        self.neurons = self._create_neurons()

        self.virtual_generators = self._create_virtual_nodes()

        self.weight_recorder = None
        if self.use_stdp:
            self.weight_recorder = nest.Create("weight_recorder")

        self._create_connections()
        
        self.multimeter, self.spike_recorder = self._create_recorders()
        
        self.results = {}
    
    def _create_neurons(self):
        """Create GLIF3 neurons grouped by cell type."""
        neurons_list = []
        
        type_groups = {}
        for i, neuron_type in enumerate(self.neuron_types):
            if neuron_type not in type_groups:
                type_groups[neuron_type] = []
            type_groups[neuron_type].append(i)
        
        for neuron_type, neuron_indices in type_groups.items():
            current_neuron_params = self.neuron_params[neuron_type].copy()
            nest_params = self._convert_params_to_nest_format(current_neuron_params)
            
            if self.use_stdp:
                nest_params['tau_minus'] = self.stdp_params.get('tau_minus')
            
            type_neurons = nest.Create("glif_psc", len(neuron_indices), params=nest_params)
            neurons_list.extend(type_neurons.tolist())
        
        # Restore the requested neuron order after creating type-specific groups.
        all_neurons = []
        for i in range(self.num_neurons):
            neuron_type = self.neuron_types[i]
            type_indices = type_groups[neuron_type]
            type_index = type_indices.index(i)
            
            start_idx = 0
            for prev_type, prev_indices in type_groups.items():
                if prev_type == neuron_type:
                    break
                start_idx += len(prev_indices)
            
            all_neurons.append(neurons_list[start_idx + type_index])
        
        return all_neurons

    def _create_virtual_nodes(self):
        """Create virtual spike generators from configured spike times."""
        virtual_generators = {}
        for node_id, config in self.virtual_nodes_config.items():
            if node_id >= 0:
                raise ValueError(f"虚拟节点ID必须是负数，得到: {node_id}")
            spike_times = config.get('spike_times', [])
            # Sort spike times and convert them to native Python floats.
            if isinstance(spike_times, (list, tuple)):
                times = [float(t) for t in spike_times]
            else:
                try:
                    import numpy as _np
                    times = [float(t) for t in _np.asarray(spike_times).tolist()]
                except Exception:
                    times = []
            times.sort()

            precise_times = bool(config.get('precise_times', True))
            origin = config.get('origin', 0.0)
            start = config.get('start_time', 0.0)
            stop = config.get('stop_time', None)

            sg = nest.Create('spike_generator')
            params = {
                'spike_times': times,
                'precise_times': precise_times,
                'origin': float(origin),
                'start': float(start)
            }
            if stop is not None:
                params['stop'] = float(stop)
            nest.SetStatus(sg, params)
            # Store generator IDs as integers for connection lookup.
            try:
                gid = int(sg.tolist()[0])
            except Exception:
                try:
                    gid = int(nest.GetStatus(sg)[0]['global_id'])
                except Exception:
                    gid = int(nest.GetStatus(sg, 'global_id')[0])
            virtual_generators[node_id] = gid
        return virtual_generators
    
    def _convert_params_to_nest_format(self, neuron_params=None):
        """Convert cell and STDP parameters to NEST format."""
        if neuron_params is None:
            neuron_params = self.neuron_params
        
        nest_params = neuron_params.copy()

        nest_params["spike_dependent_threshold"] = False
        nest_params["after_spike_currents"] = True
        nest_params["adapting_threshold"] = False
        
        return nest_params
    
    def _create_connections(self):
        """Create one-to-one recurrent and virtual connections grouped by receptor type."""
        if hasattr(self.neurons, 'tolist'):
            neuron_ids = list(self.neurons.tolist())
        else:
            neuron_ids = self.neurons
        
        receptor_groups = {}
        
        compiled_edges = []
        for i in range(len(self.edge_data['source_node_ids'])):
            compiled_edges.append({
                'source': self.edge_data['source_node_ids'][i],
                'target': self.edge_data['target_node_ids'][i],
                'weight': self.edge_data['syn_weights'][i],
                'delay': self.edge_data['delays'][i],
                'receptor_type': self.edge_data['receptor_types'][i],
                'is_virtual': False
            })
        if self.virtual_edge_data:
            for i in range(len(self.virtual_edge_data['source_node_ids'])):
                compiled_edges.append({
                    'source': self.virtual_edge_data['source_node_ids'][i],
                    'target': self.virtual_edge_data['target_node_ids'][i],
                    'weight': self.virtual_edge_data['syn_weights'][i] if 'syn_weights' in self.virtual_edge_data else self.virtual_edge_data['weights'][i],
                    'delay': self.virtual_edge_data['delays'][i],
                    'receptor_type': self.virtual_edge_data['receptor_types'][i],
                    'is_virtual': True
                })
        
        for edge in compiled_edges:
            source_id = edge['source']
            target_id = edge['target']
            weight = edge['weight']
            delay = edge['delay']
            receptor_type = edge['receptor_type']
            is_virtual = edge['is_virtual']
            
            if receptor_type not in receptor_groups:
                receptor_groups[receptor_type] = {
                    'source_ids': [],
                    'target_ids': [],
                    'weights': [],
                    'delays': []
                }
            
            # Map virtual sources to generator IDs and network nodes to neuron IDs.
            receptor_groups[receptor_type]['source_ids'].append(source_id)
            receptor_groups[receptor_type]['target_ids'].append(target_id)
            receptor_groups[receptor_type]['weights'].append(weight)
            receptor_groups[receptor_type]['delays'].append(delay)
        
        # Apply STDP only to excitatory recurrent connections.
        static_synapse_model = "static_synapse"
        stdp_synapse_model = None
        
        if self.use_stdp:
            stdp_synapse_model = "stdp_synapse_rec"
            stdp_syn_params = {
                "weight_recorder": self.weight_recorder,
                "tau_plus": self.stdp_params['tau_plus'],
                "lambda": self.stdp_params['lambda'],
                "alpha": self.stdp_params['alpha'],
                "mu_plus": self.stdp_params['mu_plus'],
                "mu_minus": self.stdp_params['mu_minus'],
                "Wmax": self.stdp_params['Wmax']
            }
            nest.CopyModel("stdp_synapse", stdp_synapse_model, stdp_syn_params)
        
        for receptor_type, group_data in receptor_groups.items():
            nest_source_ids = []
            for src_id in group_data['source_ids']:
                if src_id < 0:
                    nid = self.virtual_generators[src_id]
                    nest_source_ids.append(int(nid))
                else:
                    nest_source_ids.append(int(neuron_ids[src_id]))
            nest_target_ids = [int(neuron_ids[trg_id]) for trg_id in group_data['target_ids']]
            
            import numpy as _np
            pre_ids = _np.asarray(nest_source_ids, dtype=int)
            post_ids = _np.asarray(nest_target_ids, dtype=int)
            
            if self.use_stdp:
                exc_stdp_indices = []  
                static_indices = []    

                for i in range(len(group_data['weights'])):
                    source_id = group_data['source_ids'][i]
                    weight = group_data['weights'][i]

                    # Virtual and inhibitory connections use static synapses.
                    if weight > 0 and source_id >= 0:
                        exc_stdp_indices.append(i)
                    else:
                        static_indices.append(i)

                if exc_stdp_indices and stdp_synapse_model:
                    for i in exc_stdp_indices:
                        pre_id = pre_ids[i]
                        post_id = post_ids[i]
                        weight = group_data['weights'][i]

                        syn_spec = {
                            "synapse_model": stdp_synapse_model,
                            "weight": weight,
                            "delay": group_data['delays'][i],
                            "receptor_type": receptor_type
                        }
                        nest.Connect([pre_id], [post_id], syn_spec=syn_spec)

                if static_indices:
                    static_pre_ids = [pre_ids[i] for i in static_indices]
                    static_post_ids = [post_ids[i] for i in static_indices]
                    static_weights = [group_data['weights'][i] for i in static_indices]
                    static_delays = [group_data['delays'][i] for i in static_indices]

                    if len(static_indices) == 1:
                        syn_spec = {
                            "synapse_model": static_synapse_model,
                            "weight": static_weights[0],
                            "delay": static_delays[0],
                            "receptor_type": receptor_type
                        }
                        nest.Connect(static_pre_ids, static_post_ids, syn_spec=syn_spec)
                    else:
                        syn_spec = {
                            "synapse_model": static_synapse_model,
                            "weight": static_weights,
                            "delay": static_delays,
                            "receptor_type": receptor_type
                        }
                        nest.Connect(static_pre_ids, static_post_ids,
                                   conn_spec='one_to_one', syn_spec=syn_spec)
            else:
                syn_spec = {
                    "synapse_model": static_synapse_model,
                    "weight": group_data['weights'],
                    "delay": group_data['delays'],
                    "receptor_type": receptor_type
                }
                nest.Connect(pre_ids, post_ids, conn_spec='one_to_one', syn_spec=syn_spec)
    
    def _create_recorders(self):
        """Create membrane-potential and spike recorders."""
        multimeter = nest.Create("multimeter", params={
            "interval": self.dt,
            "record_from": ["V_m", "I", "I_syn", "threshold", "ASCurrents_sum"]
        })
        
        spike_recorder = nest.Create("spike_recorder")
        
        if hasattr(self.neurons, 'tolist'):
            nest.Connect(multimeter, self.neurons)
            nest.Connect(self.neurons, spike_recorder)
        else:
            # NEST requires ascending node IDs for recorder connections.
            sorted_neurons = sorted(self.neurons)
            nest.Connect(multimeter, sorted_neurons)
            nest.Connect(sorted_neurons, spike_recorder)
        
        return multimeter, spike_recorder
    
    def _create_external_inputs(self, external_input_matrix: np.ndarray):
        """Create step-current generators from a time-by-neuron input matrix."""
        num_steps = external_input_matrix.shape[0]
        
        if hasattr(self.neurons, 'tolist'):
            neuron_ids = list(self.neurons.tolist())
        else:
            neuron_ids = self.neurons
        
        current_generators = []
        
        for neuron_idx in range(self.num_neurons):
            neuron_input = external_input_matrix[:, neuron_idx]
            
            # Convert current changes to NEST generator times aligned with ENACTOME update rows.
            # Schedule changes early to account for event delivery and the post-update current buffer.
            change_times = [self.dt]  
            change_values = [neuron_input[0]]  
            
            for i in range(1, len(neuron_input)):
                if neuron_input[i] != neuron_input[i-1]:
                    change_times.append(max(self.dt, (i - 1) * self.dt))
                    change_values.append(neuron_input[i])
            
            if len(change_times) == 1 and len(change_values) == 1:
                change_times.append((num_steps + 1) * self.dt)
                change_values.append(change_values[0])
            
            generator = nest.Create("step_current_generator", params={
                "amplitude_times": change_times,
                "amplitude_values": change_values
            })
            
            current_generators.append(generator)

            # Use dt as the current-generator connection delay.
            # BMTK reference: bmtk/simulator/pointnet/modules/iclamp.py.
            nest.Connect(generator, [neuron_ids[neuron_idx]],
                        syn_spec={'delay': self.dt})
        
        return current_generators
    
    def simulate(self, 
                 duration: float,
                 external_input_matrix: Optional[np.ndarray]):
        """Simulate for duration milliseconds and return recorded activity.

        external_input_matrix supplies current; syn_input_matrix is handled by network
        connections.
        """
        if external_input_matrix is not None:
            current_generators = self._create_external_inputs(external_input_matrix)
        else:
            current_generators = []
        
        # Simulate an extra max_delay to deliver pending recordings, then clip to duration.
        try:
            flush_delay = float(nest.GetKernelStatus('max_delay'))
        except Exception:
            flush_delay = float(self.dt)
        nest.Simulate(duration + max(flush_delay, float(self.dt)))
        
        multimeter_data = self.multimeter.events
        spike_data = self.spike_recorder.events
        
        # Add an endpoint to hold constant current through the full simulation.
        results = self._process_results(multimeter_data, spike_data, duration)
        
        return results
    
    def _process_results(self, multimeter_data, spike_data, duration):
        """Convert NEST recordings to neuron-indexed time arrays."""
        time_points = multimeter_data.get('times', [])
        senders = multimeter_data.get('senders', [])
        
        num_steps = int(duration / self.dt)
        time_series = np.arange(num_steps) * self.dt
        
        voltage_history = np.zeros((num_steps, self.num_neurons))
        spike_history = np.zeros((num_steps, self.num_neurons))
        
        if 'V_m' in multimeter_data:
            v_m_values = multimeter_data['V_m']
            
            if hasattr(self.neurons, 'tolist'):
                neuron_ids = list(self.neurons.tolist())
            else:
                neuron_ids = self.neurons
            
            # Map right-endpoint timestamps dt, 2*dt, ... to output rows 0, 1, ... .
            for neuron_id in range(self.num_neurons):
                neuron_mask = np.array(senders) == neuron_ids[neuron_id]
                if np.any(neuron_mask):
                    neuron_times = np.array(time_points)[neuron_mask]
                    neuron_voltages = np.array(v_m_values)[neuron_mask]

                    time_indices = np.rint(neuron_times / self.dt).astype(int) - 1
                    valid = (time_indices >= 0) & (time_indices < num_steps)
                    voltage_history[time_indices[valid], neuron_id] = neuron_voltages[valid]
        
        spike_times = spike_data.get('times', [])
        spike_senders = spike_data.get('senders', [])
        
        if hasattr(self.neurons, 'tolist'):
            neuron_ids = list(self.neurons.tolist())
        else:
            neuron_ids = self.neurons
        neuron_id_to_index = {int(nid): idx for idx, nid in enumerate(neuron_ids)}

        for i, (spike_time, sender) in enumerate(zip(spike_times, spike_senders)):
            try:
                neuron_idx = neuron_id_to_index[int(sender)]
                time_idx = int(np.rint(spike_time / self.dt)) - 1
                
                if 0 <= time_idx < num_steps:
                    spike_history[time_idx, neuron_idx] = 1.0
            except KeyError:
                continue
        
        weight_data = None
        if self.use_stdp and self.weight_recorder:
            weight_events = self.weight_recorder.get("events")
            if weight_events:
                weight_data = {
                    'times': weight_events.get('times', []),
                    'senders': weight_events.get('senders', []),
                    'targets': weight_events.get('targets', []),
                    'weights': weight_events.get('weights', []),
                    'ports': weight_events.get('ports', [])
                }
        
        results = {
            'time_points': time_series,
            'duration': duration,
            'dt': self.dt,
            'num_neurons': self.num_neurons,
            'voltage_history': voltage_history,
            'spike_history': spike_history,
            'raw_multimeter_data': multimeter_data,
            'raw_spike_data': spike_data,
            'weight_data': weight_data
        }
        
        return results


def create_edge_data(num_neurons: int, 
                    connection_prob: float = 0.1,
                    weight_range: Tuple[float, float] = (-100.0, 100.0),
                    delay_range: Tuple[float, float] = (1.0, 2.0),
                    self_connections: bool = False,
                    num_receptor_types: int = 4,
                    random_seed: int = 0):
    """Generate random edges with weights, delays, multiplicities and receptor types."""
    np.random.seed(random_seed)
    source_node_ids = []
    target_node_ids = []
    weights = []
    delays = []
    nsyns = []
    syn_weights = []
    receptor_types = []
    
    for source_id in range(num_neurons):
        for target_id in range(num_neurons):
            if not self_connections and source_id == target_id:
                continue
            
            if np.random.random() < connection_prob:
                # Draw 1-7 synapses per connected pair.
                num_synapses = np.random.randint(1, 7)
                
                for _ in range(num_synapses):
                    source_node_ids.append(source_id)
                    target_node_ids.append(target_id)
                    
                    weight = np.random.uniform(weight_range[0], weight_range[1])
                    delay = np.random.uniform(delay_range[0], delay_range[1])
                    nsyn = 1.0
                    syn_weight = weight * nsyn
                    
                    weights.append(weight)
                    delays.append(delay)
                    nsyns.append(nsyn)  
                    syn_weights.append(syn_weight)
                    
                    receptor_type = np.random.randint(1, num_receptor_types + 1)
                    receptor_types.append(receptor_type)
    
    edge_data = {
        'source_node_ids': source_node_ids,
        'target_node_ids': target_node_ids,
        'weights': weights,
        'delays': delays,
        'nsyns': nsyns,
        'syn_weights': syn_weights,
        'receptor_types': receptor_types
    }
    
    return edge_data


