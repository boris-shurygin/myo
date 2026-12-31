"""Task-based scalar calibration of an already learned velocity feature."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import torch

from .train_vertical_ppo import write_json
from .train_vertical_hierarchy import load_training_high,save_training_high
from .vertical_hierarchy import Task,tasks,evaluate_high
from .vertical_motion_ppo import parameter_hash


def set_velocity_gain(policy, reference_column, factor):
    layer=policy.mlp_extractor.encoder[0]
    if layer.in_features!=14 or reference_column.shape!=layer.weight[:,13].shape:
        raise ValueError('Expected the14-channel upper actor and its goal-velocity column')
    with torch.no_grad():layer.weight[:,13].copy_(reference_column*factor)


def rank(result):
    return result['failures'],-result['passed'],-min(c['in_tolerance'] for c in result['cases']),result['scored_rmse_m']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--factors',default='1,2,3,3.5,4,4.5,5,6')
    args=parser.parse_args()
    factors=[float(v) for v in args.factors.split(',')]
    if not factors or any(not 0<v<=10 for v in factors):parser.error('Positive factors up to10 required')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    model,env,metadata=load_training_high(args.controller)
    reference=model.policy.mlp_extractor.encoder[0].weight[:,13].detach().clone()
    original=copy.deepcopy(model.policy.state_dict())
    lower=parameter_hash(env.executor.policy)
    catalog=list(tasks('train',1)[14:])
    catalog += [Task(f'calibration_inner_{family}',family,-.02,.02,6.,repeat=True)
                for family in ('oscillate','fast_up','slow_up','sine')]
    summary={'status':'running','parent_sha256':metadata['checkpoint_sha256'],
             'method':'one actor weight column, scalar search by train task outcomes; no PPO SGD or teacher actions',
             'selection':'failures,pass count,worst tolerance fraction,scored RMSE on train only',
             'factors':factors,'catalog':[asdict(t) for t in catalog],
             'ppo_steps_inherited':model.num_timesteps,'native_search_steps':0,'trials':[]}
    started=time.monotonic();best=None
    for factor in factors:
        set_velocity_gain(model.policy,reference,factor)
        result=evaluate_high(model,1,'train',samples=True,task_list=catalog)
        summary['native_search_steps']+=sum(len(c.pop('samples')) for c in result['cases'])
        summary['trials'].append({'factor':factor,'result':result})
        if best is None or rank(result)<rank(best['result']):best={'factor':factor,'result':result}
        write_json(args.output/'search.json',summary)
        print(f"factor={factor:g} train={result['passed']}/{result['total']} q={result['scored_rmse_m']*1000:.3f}mm "
              f"worst={min(c['in_tolerance'] for c in result['cases']):.3f}",flush=True)
    set_velocity_gain(model.policy,reference,best['factor'])
    for key,value in model.policy.state_dict().items():
        if key=='mlp_extractor.encoder.0.weight':
            torch.testing.assert_close(value[:,:13],original[key][:,:13],rtol=0,atol=0)
        else:torch.testing.assert_close(value,original[key],rtol=0,atol=0)
    if parameter_hash(env.executor.policy)!=lower:raise RuntimeError('Frozen lower policy changed')
    model.actor_velocity_calibration={'schema':'myo.upper_velocity_column.v1','factor':best['factor'],
        'parent_sha256':metadata['checkpoint_sha256'],'native_search_steps':summary['native_search_steps'],
        'fit_catalog':[asdict(t) for t in catalog],'selection':'train only; validation/test unopened during search',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    # Do not carry a stale PPO best/plateau rank into any later continuation.
    model.progress={'history':[],'stale':0,'confirmations':0}
    path=args.output/'controller.zip';save_training_high(model,env,path)
    checked,_,_=load_training_high(path)
    if parameter_hash(checked.policy)!=parameter_hash(model.policy):raise RuntimeError('Calibrated reload mismatch')
    train=evaluate_high(checked,1,'train')
    validation=evaluate_high(checked,1,'validation')
    summary.update(status='complete',selected_factor=best['factor'],train=train,validation=validation,
                   elapsed_s=time.monotonic()-started,selection_frozen_before_validation=True)
    write_json(args.output/'search.json',summary)
    print({'factor':best['factor'],'train':train['passed'],'validation':validation['passed'],
           'validation_rmse_m':validation['scored_rmse_m']},flush=True)
    model.get_env().close();checked.get_env().close()


if __name__=='__main__':main()
