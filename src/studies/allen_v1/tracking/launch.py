"""Run GPU tracking experiments with fixed Allen V1 and recurrent GLIF3 readout."""
import argparse
import json
import os
from pathlib import Path
from enactome.paths import OUTPUTS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','features','train','evaluate','online','controls'])
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--condition',choices=['intact','rewired_1','rewired_2','rewired_3'],default='intact')
    parser.add_argument('--seeds',default=None)
    parser.add_argument('--steps',type=int,default=200,help='Control decisions per test trajectory.')
    parser.add_argument('--training-steps',type=int,default=None)
    parser.add_argument('--batch-size',type=int,default=None)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--features-dir',type=Path)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    from .experiment import TrackingSystem,extract_features,protocol,CONDITIONS
    from .seed_specs import parse_seed_spec
    import numpy as np
    if args.stage=='prepare':
        from .prepare import generate
        generate(seeds=args.seeds,skip_connectivity=True);return
    directory=args.output or (OUTPUTS/'tracking' if args.stage=='controls' else OUTPUTS/'tracking'/args.condition)
    directory.mkdir(parents=True,exist_ok=True)
    seeds=parse_seed_spec(args.seeds or protocol()['splits']['test'])
    if args.stage=='features':
        if args.seeds is None:seeds=sum((parse_seed_spec(v) for v in protocol()['splits'].values()),[])
        extract_features(args.condition,seeds,args.features_dir or directory/'features');return
    if args.stage=='train':
        from .train import prepare_inputs,fit
        data=args.data or directory/'inputs'
        if not (data/'train_inputs.npy').exists():prepare_inputs(args.features_dir or directory/'features',data)
        fit(data,directory,steps=args.training_steps,batch_size=args.batch_size);return
    conditions=CONDITIONS if args.stage=='controls' else [args.condition]
    for condition in conditions:
        output=directory/condition if args.stage=='controls' else directory
        output.mkdir(parents=True,exist_ok=True)
        fitted=output/'model.npz'
        system=TrackingSystem(condition,model=args.model or fitted,
            event_capacity=65536 if args.stage=='online' and condition=='intact' else 262144)
        results=[]
        for seed in seeds:
            result=system.trial(seed,steps=args.steps,realtime=args.stage=='online')
            np.savez_compressed(output/f'trajectory_{seed}.npz',**result)
            results.append(dict(seed=seed,mean_error_px=float(result['distances_px'].mean()),
                within20=float((result['distances_px']<=20).mean()),
                mean_service_ms=float(result['component_ms'][min(10,args.steps-1):].sum(1).mean())))
            print(condition,results[-1],flush=True)
        (output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        del system
        import jax,gc
        jax.clear_caches();gc.collect()

if __name__=='__main__':main()
