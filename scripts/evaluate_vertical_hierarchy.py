"""Frozen selection assessment and continuous long-program tests."""
import argparse
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_hierarchy import Task,load_high,evaluate_high


def movement_metrics(result):
    """Acquisition, overshoot and speed on the saved 20-ms native samples."""
    for case in result['cases']:
        a=np.asarray(case['samples'])
        task=case['task']
        case['peak_speed_m_s']=float(np.max(np.abs(a[:,2])))
        case['mean_activation_squared']=float(np.mean(a[:,7:9]**2))
        case['mean_coactivation']=float(np.mean(np.minimum(a[:,7],a[:,8])))
        if task['family'] not in ('step','reach'):
            continue
        onset=task['onset_s']
        end=onset if task['family']=='step' else onset+task['duration_s']
        direction=np.sign(task['end_m']-task['start_m'])
        moving=a[:,0]>=onset
        case['endpoint_overshoot_m']=float(max(0.,np.max(direction*(a[moving,1]-task['end_m']))))
        good=(abs(a[:,1]-task['end_m'])<=.005)&(abs(a[:,2])<=.03)
        settled=np.logical_and.accumulate(good[::-1])[::-1] & (a[:,0]>=end)
        case['settling_after_reference_s']=float(a[np.flatnonzero(settled)[0],0]-end) if settled.any() else None
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split',choices=('train','validation','test'),default='validation')
    parser.add_argument('--stage',type=int,choices=(0,1,2))
    parser.add_argument('--long',action='store_true')
    parser.add_argument('--pulses',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model,env,metadata=load_high(args.controller)
    stage=env.stage if args.stage is None else args.stage
    result={'controller_sha256':metadata['checkpoint_sha256'],'sample_dt_s':.02,
            'normal':movement_metrics(evaluate_high(model,stage,args.split,samples=True))}
    if args.long:
        programs=[Task('long_hold','hold',.03,.03),Task('long_sine','sine',-.03,.03,5.6,repeat=True),
                  Task('long_fast_up','fast_up',-.03,.03,5.6,repeat=True),
                  Task('long_slow_up','slow_up',-.03,.03,5.6,repeat=True)]
        result['long']=movement_metrics(evaluate_high(model,stage,args.split,samples=True,seconds=30.,task_list=programs))
    if args.pulses:
        holds=[Task(f'pulse_{q}','hold',q,q) for q in (-.025,0.,.025)]
        holds.append(Task('pulse_sine','sine',-.025,.025,5.6,repeat=True))
        result['pulses']={str(force):movement_metrics(evaluate_high(model,stage,args.split,samples=True,task_list=holds,pulse_N=force)) for force in (0.,.5,-.5,2.,-2.)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,result)
    print({key:{k:value[k] for k in ('passed','total','failures','position_rmse_m')} for key,value in result.items() if isinstance(value,dict) and 'passed' in value})
    model.get_env().close()


if __name__=='__main__':main()
