"""Bounded native-planning diagnostic of the frozen code interface, no training."""
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import time

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.train_vertical_hierarchy import load_training_high
from myo.vertical_hierarchy import tasks,HierarchyEnv
from myo.vertical_motion_ppo import parameter_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model,env,metadata=load_training_high(args.controller)
    if env.action_space.shape!=(2,) or env.upper_repeat!=5:
        raise ValueError('This bounded diagnostic uses two coordinates and100ms upper decisions')
    frozen=parameter_hash(model.policy)
    branch=HierarchyEnv(model.executor_bundle,1,upper_repeat=5)
    task=tasks('validation',1)[-1]
    obs,_=env.reset(options={'task':asdict(task)})
    rows=[];choices=[];started=time.monotonic();branches=0
    while not env.done:
        base=env.snapshot();t0=env.physical.time
        q,v=task.reference(t0)
        center,_=model.predict(obs,deterministic=True)
        best=None
        for offset in product((-.1,0.,.1),repeat=2):
            action=np.clip(center+offset,0.,1.)
            branch.restore(base);cost=[]
            for _ in range(2):
                _,_,failed,done,info=branch.step(action)
                for sample in info['lower_samples']:
                    # Only current goal q/v is available, extrapolated linearly.
                    cost.append(((sample[1]-(q+v*(sample[0]-t0)))/.005)**2+
                                ((sample[2]-v)/.03)**2)
                if failed:cost.append(1e6)
                if failed or done:break
            branches+=1
            score=float(np.mean(cost))
            if best is None or score<best[0]:best=(score,action.copy())
        obs,_,failed,_,info=env.step(best[1])
        rows.extend(info['lower_samples']);choices.append([t0,*best[1],best[0]])
        if failed:break
    a=np.asarray(rows);valid=a[:,0]>=.4
    error=a[:,1]-a[:,3];ve=a[:,2]-a[:,4]
    good=(abs(error)<=.005)&(abs(ve)<=.03)
    result={'kind':'diagnostic planner; not a learned upper policy; no network update',
            'checkpoint_sha256':metadata['checkpoint_sha256'],'task':asdict(task),
            'goal_information':'current desired q/v only; linear goal extrapolation, native plant queries',
            'candidates_per_decision':9,'horizon_s':.2,'branches':branches,'elapsed_s':time.monotonic()-started,
            'failed':bool(failed),'position_rmse_m':float(np.sqrt(np.mean(error**2))),
            'in_tolerance':float(good[valid].mean()),'passed':bool(not failed and good[valid].mean()>=.9),
            'samples':a.tolist(),'choices':np.asarray(choices).tolist()}
    assert parameter_hash(model.policy)==frozen
    args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,result)
    print({k:v for k,v in result.items() if k not in ('samples','choices','task')})
    branch.close()
    model.get_env().close()


if __name__=='__main__':main()
