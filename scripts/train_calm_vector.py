"""Matched1x1024 vs16x64 CALM rollouts; all native environments run sequentially."""
import argparse
from pathlib import Path
import time

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_stationary import load_stationary
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_vector import transfer_vector,save_vector,load_vector,VectorCallback,vector_contract
from myo.vertical_motion_ppo import parameter_hash
from train_calm_history import diagnostics,rank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=Path('runs/calm_stationary/noise729_32k/initial.zip'))
    p.add_argument('--resume',type=Path)
    p.add_argument('--n-envs',type=int,required=True)
    p.add_argument('--steps',type=int,default=32768)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.steps<=0 or args.steps%1024:p.error('Use complete1024 transitions')
    torch.set_num_threads(1)
    if args.resume:
        model,parent=load_vector(args.resume,resume=True)
        if model.n_envs!=args.n_envs:p.error('Vector count must match resume')
    else:
        model,old,parent=load_stationary(args.parent,resume=True)
        transfer_vector(model,old,args.n_envs)
    args.output.mkdir(parents=True)
    initial=diagnostics(model);best=rank(initial)
    fixed=parameter_hash(model.policy.mlp_extractor.predictor)
    started=time.monotonic()
    summary=dict(status='running',parent_sha256=parent['checkpoint_sha256'],vector=vector_contract(model),
        initial_steps=model.num_timesteps,requested_steps=args.steps,initial_validation=initial,history=[],
        final_test_opened=False)
    save_vector(model,args.output/'initial.zip');save_vector(model,args.output/'best.zip')
    write_json(args.output/'summary.json',summary)
    stop='step_budget'
    for i in range(args.steps//1024):
        try:model.learn(1024,reset_num_timesteps=False,callback=VectorCallback())
        except RewardQualityFailure:stop='discriminator_quality_failure'
        assert fixed==parameter_hash(model.policy.mlp_extractor.predictor)
        row=dict(steps=model.num_timesteps,learning_rate=float(model.learning_rate),
                 ppo=model.last_audit,quality=model.last_quality)
        if (i+1)%8==0 or i==args.steps//1024-1 or stop!='step_budget':
            row['validation']=diagnostics(model)
            candidate=rank(row['validation'])
            if candidate>best:best=candidate;save_vector(model,args.output/'best.zip')
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started)
        save_vector(model,args.output/'last.zip');write_json(args.output/'summary.json',summary)
        print(dict(steps=model.num_timesteps,replay=len(model.replay_history),
            validation={s:(v['passed'],v['moving_passed']) for s,v in row.get('validation',{}).items()}),flush=True)
        if stop!='step_budget':break
    summary.update(status='complete',stop_reason=stop,best_selection_score=list(best),
                   predictor_unchanged=True,elapsed_s=time.monotonic()-started)
    write_json(args.output/'summary.json',summary)
    model.get_env().close()


if __name__=='__main__':main()
