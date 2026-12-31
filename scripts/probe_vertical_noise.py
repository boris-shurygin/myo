"""Compare sampled and mean commands on the same native endpoint tasks."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_motion import Motion,VerticalMotionEnv
from myo.vertical_motion_ppo import load_motion
from myo.vertical_repertoire import RepertoireEnv,load_repertoire


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    metadata=json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    wide=metadata['contract']['environment']['schema']=='myo.vertical_repertoire.v1'
    model,env,_=(load_repertoire if wide else load_motion)(args.controller)
    cases=[]
    for q in (-.035,0.,.026,.035):
        for deterministic,seed in [(True,0),*[(False,k) for k in range(4)]]:
            torch.manual_seed(seed)
            obs,_=env.reset(options={'motion':asdict(Motion('noise_probe',q,q,'hold'))})
            rows=[]
            for _ in range(200):
                action,_=model.predict(obs,deterministic=deterministic)
                obs,_,failed,done,info=env.step(action)
                rows.append([env.physical.time,env.physical.position,env.physical.velocity,
                             *action,*env.physical.activation,*env.physical.forces()])
                if failed or done:break
            a=np.array(rows);tail=a[:,0]>=3.-1e-9
            cases.append({'target_m':q,'deterministic':deterministic,'seed':seed,'failed':bool(failed),
                          'rmse_m':float(np.sqrt(np.mean((a[:,1]-q)**2))),
                          'last_second_position_mean_m':float(a[tail,1].mean()) if tail.any() else None,
                          'last_second_command_mean':a[tail,3:5].mean(0).tolist() if tail.any() else None,
                          'last_second_activation_mean':a[tail,5:7].mean(0).tolist() if tail.any() else None,
                          'samples':a.tolist()})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,{'checkpoint_sha256':metadata['checkpoint_sha256'],'cases':cases})
    for q in (-.035,0.,.026,.035):
        selected=[c for c in cases if c['target_m']==q]
        print({'target_mm':q*1000,'mean_control_mm':selected[0]['last_second_position_mean_m']*1000,
               'sampled_control_mm':[round(c['last_second_position_mean_m']*1000,2) for c in selected[1:]]})
    model.get_env().close()


if __name__=='__main__':main()
