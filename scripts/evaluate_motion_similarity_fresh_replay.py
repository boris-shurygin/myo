"""Verify reconstructed early MF01 policies against original physical panels."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from myo import motion_similarity_fresh as c
from myo.motion_similarity import sha, write
from scripts.train_motion_similarity_fresh import identical

OUT=c.ROOT/'runs/motion_similarity_fresh_audit/MFA01/replay'


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    lower,identity=c.native.load_lower();data=c.native.read_data();dataset=c.native.ServoDataset()
    old=[json.loads(x) for x in (c.OUT/'evaluations.jsonl').read_text().splitlines()]
    started=time.monotonic();reports=[]
    for step in (24576,32768):
        model,env,_=c.load(c.OUT/'initial.zip',lower,identity)
        path=OUT/f'policy_{step:07d}.pt';state=torch.load(path,map_location='cpu',weights_only=False)
        model.policy.load_state_dict(state['policy'],strict=True);model.num_timesteps=step
        model.concentration=state['k'];model.install_exploration()
        panel=c.native.monitor_panel(model,dataset,lower,identity,data)
        expected=next(p for p in old if p['steps']==step)
        identical(panel,expected)
        reports.append(dict(steps=step,policy_sha=sha(path),exact_physical_panel=True,
            successes=panel['successes'],M=panel['mean_profile_mse']))
        print(json.dumps(reports[-1]),flush=True);env.close()
    write(OUT/'physical_verification.json',dict(panels=reports,physical_steps=2250,
        new_PPO_updates=0,source_sha=sha(Path(__file__)),elapsed_s=time.monotonic()-started))


if __name__=='__main__':main()
