"""Validate the lower-only metric with the existing working physical hierarchy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_hierarchy import load_training_high
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_gate import load_gate
from myo.vertical_hierarchy import Executor
from myo.vertical_motion_ppo import parameter_hash
from evaluate_calm_lower_clips import evaluate_clips


class Teacher:
    def __init__(self,actor,calm):
        self.actor,self.calm=actor,calm
        self.policy=actor.policy
        self.executor=Executor(actor.executor_bundle)

    def get_env(self):return self.actor.get_env()

    def bind(self,env):
        self.env=env
        env.reward_evaluator=self.calm.style_reward

    def predict(self,obs,deterministic=True):
        tick=round(self.env.physical.time/.02)
        if tick%5==0:
            reference=self.env.condition.reshape(21,2)*np.array([.05,.1])
            q=np.interp(self.env.physical.time,np.arange(21)*.1,reference[:,0])
            v=np.interp(self.env.physical.time,np.arange(21)*.1,reference[:,1])
            upper=np.r_[obs[:12],q/.1,v/.5].astype(np.float32)
            action,_=self.actor.predict(upper,deterministic=True)
            self.code=self.executor.code(action)
        return self.executor.excitation(obs[:12],self.code),None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    manifest=json.loads(Path('runs/ase_vertical/stand.json').read_text())
    if hashlib.sha256(Path(manifest['controller']).read_bytes()).hexdigest()!=manifest['checkpoint_sha256']:
        raise ValueError('Working hierarchy identity mismatch')
    actor,old,_=load_training_high(Path(manifest['controller']))
    calm,env,_=load_gate('runs/calm_exploration/calibrated_gate_32k/last.zip')
    teacher=Teacher(actor,calm)
    hashes=parameter_hash(actor.policy),parameter_hash(teacher.executor.policy),parameter_hash(calm.policy),parameter_hash(calm.discriminator)
    results={};traces={}
    for split in ('train','validation'):
        results[split],record=evaluate_clips(teacher,split)
        traces.update(record)
        print(split,{k:v for k,v in results[split].items() if k!='cases'},flush=True)
    assert hashes==(parameter_hash(actor.policy),parameter_hash(teacher.executor.policy),parameter_hash(calm.policy),parameter_hash(calm.discriminator))
    args.output.mkdir(parents=True)
    write_json(args.output/'summary.json',dict(results=results,weights_unchanged=True,
        working_hierarchy_sha256=manifest['checkpoint_sha256'],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Old non-D hierarchy gives native muscle commands, with same resets and lower metric. Not a trained CALM lower.'))
    np.savez_compressed(args.output/'traces.npz',**traces)
    actor.get_env().close();env.close()


if __name__=='__main__':main()
