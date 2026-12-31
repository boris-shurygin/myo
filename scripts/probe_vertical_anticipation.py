"""Causal same-state response to desired velocity, without a position error."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_hierarchy import Task,load_high


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model,env,metadata=load_high(args.controller)
    obs,_=env.reset(options={'task':asdict(Task('baseline','hold',0.,0.))})
    for _ in range(round(.6/(.02*env.upper_repeat))):
        action=np.full(env.action_space.shape,.5,dtype=np.float32)
        obs,_,failed,done,_=env.step(action)
        if failed or done:raise RuntimeError('Baseline failed')
    saved=env.snapshot();rows=[]
    for velocity in (-.04,0.,.04):
        env.restore(saved)
        obs=env.observation()
        obs[12]=env.physical.position/.1
        obs[13]=velocity/.5
        action,_=model.predict(obs,deterministic=True)
        code=env.executor.code(action)
        excitation=env.executor.excitation(env.state_observation(),code)
        before=env.physical.velocity
        _,_,failed,_,info=env.step(action)
        rows.append({'desired_velocity_m_s':velocity,'coordinates':action.tolist(),'code':code.tolist(),
                     'first_excitation':excitation.tolist(),'physical_velocity_before_m_s':before,
                     'physical_velocity_after_m_s':env.physical.velocity,'failed':bool(failed),
                     'samples':np.asarray(info['lower_samples']).tolist()})
    result={'checkpoint_sha256':metadata['checkpoint_sha256'],'upper_period_s':.02*env.upper_repeat,
            'protocol':'same full native snapshot after600ms fixed chart-center code; desired position equals actual; only desired velocity differs',
            'velocity_response_gain':(rows[2]['physical_velocity_after_m_s']-rows[0]['physical_velocity_after_m_s'])/.08,
            'cases':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,result)
    print({'gain':result['velocity_response_gain'],'velocity_after_mm_s':[round(r['physical_velocity_after_m_s']*1000,3) for r in rows]})
    model.get_env().close()


if __name__=='__main__':main()
