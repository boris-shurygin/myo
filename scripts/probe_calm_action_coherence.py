"""Read-only sample-and-hold exploration probe, not PPO training or a new policy."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmEnv, CLIP_TIMES, SCALES, catalog, features
from myo.vertical_calm_gate import load_gate
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model,old,metadata=load_gate('runs/calm_exploration/calibrated_gate_32k/last.zip')
    before=parameter_hash(model.policy),parameter_hash(model.discriminator)
    env=CalmEnv();model.bind(env)
    if env.physical.contract()!=old.physical.contract():raise ValueError('Physics mismatch')
    rows=[]
    for task in [t for t in catalog('train',0) if t.family!='hold']:
        ref=features(task,.4+CLIP_TIMES)
        q0=float(ref[0]*SCALES[0]);endpoint=float(ref[-2]*SCALES[0])
        for repeat in (1,4,8):
            for mean,seeds in ((True,(0,)),(False,(0,1,2))):
                for seed in seeds:
                    torch.manual_seed(83000+seed)
                    env.reset(seed=84000+seed)
                    env.physical.reset(q0);env.previous=env.physical.excitation.copy()
                    env.history[:]=np.array([q0,0.])/SCALES
                    env.condition=ref.copy();env.next_switch=100000
                    obs=env.observation();actual=[];failed=False
                    for tick in range(100):
                        if tick%repeat==0:action,_=model.predict(obs,deterministic=mean)
                        obs,reward,failure,done,_=env.step(action)
                        actual.append([env.physical.position,env.physical.velocity,reward])
                        if failure or done:failed=bool(failure);break
                    a=np.asarray(actual)
                    rows.append(dict(task=task.name,repeat=repeat,decision_dt_s=.02*repeat,
                        mean=mean,seed=seed,failed=failed,reward_mean=float(a[:,2].mean()),
                        reward_below_001_fraction=float(np.mean(a[:,2]<.001)),
                        progress_fraction=float((a[-1,0]-q0)/(endpoint-q0)),
                        final_error_mm=float(abs(a[-1,0]-endpoint)*1000),
                        velocity_rms_mm_s=float(np.sqrt(np.mean(a[:,1]**2))*1000)))
        print(task.name,flush=True)
    aggregate=[]
    for repeat in (1,4,8):
        for mean in (True,False):
            r=[x for x in rows if x['repeat']==repeat and x['mean']==mean]
            aggregate.append(dict(repeat=repeat,mean=mean,episodes=len(r),
                reward_mean=float(np.mean([x['reward_mean'] for x in r])),
                mean_final_error_mm=float(np.mean([x['final_error_mm'] for x in r])),
                progress_75_to_125_fraction=float(np.mean([.75<=x['progress_fraction']<=1.25 for x in r])),
                failures=sum(x['failed'] for x in r)))
    assert before==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    write_json(args.output,dict(controller_sha256=metadata['checkpoint_sha256'],rows=rows,
        aggregate=aggregate,weights_unchanged=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Native commands remain 20ms/delay40ms; policy decisions slowed by holding sampled action. No training, no PPO likelihood claim.'))
    print(aggregate,flush=True)
    env.close();old.close()


if __name__=='__main__':main()
