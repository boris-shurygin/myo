"""Full CALM PPO with low-speed direction negatives and semantic D readiness."""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_stationary import load_stationary
from myo.vertical_calm_direction import (transfer_direction,save_direction,load_direction,
                                        direction_metrics,direction_contract)
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_motion_ppo import parameter_hash
from train_calm_history import diagnostics,rank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=Path('runs/calm_stationary/noise729_32k/initial.zip'))
    p.add_argument('--resume',type=Path)
    p.add_argument('--r1',type=float,default=5.)
    p.add_argument('--steps',type=int,default=32768)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.steps<=0 or args.steps%1024:p.error('Use complete1024 transitions')
    torch.set_num_threads(1)
    if args.resume:
        model,env,parent=load_direction(args.resume,resume=True)
        if model.coverage_settings.r1!=args.r1:p.error('Explicit R1 must match resume')
    else:
        model,old,parent=load_stationary(args.parent,resume=True)
        model.coverage_settings=replace(model.coverage_settings,r1=args.r1)
        env=transfer_direction(model,old)
    args.output.mkdir(parents=True)
    fixed=parameter_hash(model.policy.mlp_extractor.predictor)
    started=time.monotonic()
    before=parameter_hash(model.policy)
    bootstrap=model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    assert before==parameter_hash(model.policy)
    initial=diagnostics(model);best=rank(initial)
    summary=dict(status='running',parent_sha256=parent['checkpoint_sha256'],
        initial_steps=model.num_timesteps,requested_steps=args.steps,initial_validation=initial,
        direction_training=direction_contract(),r1=args.r1,bootstrap=bootstrap,history=[],final_test_opened=False)
    save_direction(model,env,args.output/'initial.zip');save_direction(model,env,args.output/'best.zip')
    write_json(args.output/'summary.json',summary)
    print(dict(bootstrap_passed=bootstrap['passed'],updates=bootstrap['updates'],direction=bootstrap['direction']),flush=True)
    stop='step_budget' if bootstrap['passed'] else 'bootstrap_direction_quality_failure'
    if bootstrap['passed']:
        for i in range(args.steps//1024):
            try:model.learn(1024,reset_num_timesteps=False,callback=CalmCallback())
            except RewardQualityFailure:stop='discriminator_quality_failure'
            assert fixed==parameter_hash(model.policy.mlp_extractor.predictor)
            row=dict(steps=model.num_timesteps,learning_rate=float(model.learning_rate),
                     ppo=model.last_audit,quality=model.last_quality)
            if (i+1)%8==0 or i==args.steps//1024-1 or stop!='step_budget':
                row['validation']=diagnostics(model)
                candidate=rank(row['validation'])
                if candidate>best:best=candidate;save_direction(model,env,args.output/'best.zip')
            summary['history'].append(row)
            summary.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started)
            save_direction(model,env,args.output/'last.zip');write_json(args.output/'summary.json',summary)
            print(dict(steps=model.num_timesteps,D_updates=model.last_quality['updates'],
                direction=model.last_quality['direction'],
                validation={s:(v['passed'],v['moving_passed']) for s,v in row.get('validation',{}).items()}),flush=True)
            if stop!='step_budget':break
    summary.update(status='complete',stop_reason=stop,best_selection_score=list(best),
                   trained_steps=model.num_timesteps,predictor_unchanged=True,
                   elapsed_s=time.monotonic()-started,final_direction=direction_metrics(model))
    save_direction(model,env,args.output/'last.zip');write_json(args.output/'summary.json',summary)
    model.get_env().close()


if __name__=='__main__':main()
