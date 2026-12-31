"""Exactly replay MF01 optimizer updates from immutable stored PPO buffers."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from myo import motion_similarity_fresh as c
from myo.motion_similarity import sha, write
from scripts.train_motion_similarity_fresh import identical

OUT=c.ROOT/'runs/motion_similarity_fresh_audit/MFA01/replay'


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True);OUT.mkdir(exist_ok=False)
    lower,identity=c.native.load_lower()
    model,env,_=c.load(c.OUT/'initial.zip',lower,identity,resume=True)
    model._logger=configure(folder=None,format_strings=[])
    updates=[json.loads(x) for x in (c.OUT/'updates.jsonl').read_text().splitlines()]
    write(OUT/'protocol.json',dict(parent_sha=sha(c.OUT/'initial.zip'),
        source_sha=sha(Path(__file__)),protocol_sha=sha(c.ROOT/'docs/motion-similarity-fresh-audit-protocol.md'),
        cap=32768,method='Replay stored buffers; retain initial NumPy minibatch RNG; no environment stepping'))
    began=time.monotonic();result=[]
    for update in updates:
        step=update['steps']
        if step>32768:break
        data=np.load(c.OUT/f'rollout_{step:07d}.npz')
        b=model.rollout_buffer
        for key in c.ARRAYS:setattr(b,key,data[key].copy())
        b.full=True;b.generator_ready=True;b.pos=1024
        model.num_timesteps=step;model.learning_rate=update['lr'];model._setup_lr_schedule()
        model.concentration=update['k'];model.install_exploration()
        model._current_progress_remaining=1.
        model.train()
        # All recorded old likelihoods, trainable weights and optimizer audit must agree.
        identical(model.last_audit, {key:update[key] for key in model.last_audit})
        if step in (8192,16384,24576,32768):
            path=OUT/f'policy_{step:07d}.pt'
            torch.save(dict(policy=model.policy.state_dict(),optimizer=model.policy.optimizer.state_dict(),
                steps=step,k=model.concentration,LR=model.learning_rate,numpy_rng=np.random.get_state()),path)
        result.append(dict(steps=step,policy_sha=c.native.parameter_hash(model.policy),
            accepted=model.last_audit['accepted_steps'],ratio_error=model.last_audit['ratio_recompute_max_error']))
        print(json.dumps(result[-1]),flush=True)
    write(OUT/'results.json',dict(steps=model.num_timesteps,rows=result,
        all_recorded_audits_exact=True,physical_steps=0,accepted_updates=sum(r['accepted'] for r in result),
        elapsed_s=time.monotonic()-began))
    env.close()


if __name__=='__main__':main()
