"""Matched causal-history vs duplicated-current observations under full CALM PPO."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_stationary import load_stationary
from myo.vertical_calm_history import transfer_history, save_history, load_history
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_motion_ppo import parameter_hash
from evaluate_calm_lower_clips import evaluate_clips


def diagnostics(model):
    return {split:evaluate_clips(model,split)[0] for split in ('train','validation')}


def rank(result):
    r=result['validation'];moving=[c for c in r['cases'] if c['moving_clip']]
    return (r['moving_passed'],float(np.mean([c['compatibility'] for c in moving])),
            -float(np.mean([abs(c['range_fraction']-1) for c in moving])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=Path('runs/calm_stationary/noise729_32k/initial.zip'))
    p.add_argument('--resume',type=Path)
    p.add_argument('--mode',choices=['causal','current'],required=True)
    p.add_argument('--steps',type=int,default=32768)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.steps<=0 or args.steps%1024:p.error('Use complete1024 native transitions')
    torch.set_num_threads(1)
    if args.resume:
        model,env,parent=load_history(args.resume,resume=True)
        if model.history_mode!=args.mode:p.error('History mode must match resume')
    else:
        model,old,parent=load_stationary(args.parent,resume=True)
        env=transfer_history(model,old,args.mode)
    args.output.mkdir(parents=True)
    fixed=parameter_hash(model.policy.mlp_extractor.predictor)
    started=time.monotonic()
    initial=diagnostics(model);best=rank(initial)
    summary=dict(status='running',mode=args.mode,parent_sha256=parent['checkpoint_sha256'],
        initial_steps=model.num_timesteps,requested_additional_steps=args.steps,
        initial_validation=initial,history=[],selection='validation moving passes, moving compatibility, closeness of range ratio to1',
        final_test_opened=False)
    save_history(model,env,args.output/'initial.zip');save_history(model,env,args.output/'best.zip')
    write_json(args.output/'summary.json',summary)
    print(dict(initial={s:(v['passed'],v['moving_passed']) for s,v in initial.items()}),flush=True)
    stop='step_budget'
    for i in range(args.steps//1024):
        try:model.learn(1024,reset_num_timesteps=False,callback=CalmCallback())
        except RewardQualityFailure:stop='discriminator_quality_failure'
        assert fixed==parameter_hash(model.policy.mlp_extractor.predictor)
        row=dict(steps=model.num_timesteps,learning_rate=float(model.learning_rate),
                 ppo=model.last_audit,quality=model.last_quality)
        if (i+1)%8==0 or i==args.steps//1024-1 or stop!='step_budget':
            row['validation']=diagnostics(model)
            candidate=rank(row['validation'])
            if candidate>best:
                best=candidate;save_history(model,env,args.output/'best.zip')
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started)
        save_history(model,env,args.output/'last.zip');write_json(args.output/'summary.json',summary)
        print(dict(steps=model.num_timesteps,accepted=model.last_audit['accepted_steps'],
            validation={s:(v['passed'],v['moving_passed']) for s,v in row.get('validation',{}).items()}),flush=True)
        if stop!='step_budget':break
    summary.update(status='complete',stop_reason=stop,best_selection_score=list(best),
                   predictor_unchanged=True,elapsed_s=time.monotonic()-started)
    write_json(args.output/'summary.json',summary)
    model.get_env().close()


if __name__=='__main__':main()
