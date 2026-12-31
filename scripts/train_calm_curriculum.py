"""Train the canonical lower-skill curriculum with a fixed code per episode."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_stationary import load_stationary
from myo.vertical_calm_curriculum import transfer_curriculum,save_curriculum,load_curriculum,curriculum_contract
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_gate import calibrated_metrics
from myo.vertical_calm_direction import direction_metrics
from myo.vertical_motion_ppo import parameter_hash
from train_calm_history import diagnostics,rank


def stage_rank(result):
    t,v=result['train'],result['validation']
    return (min(t['moving_passed']/t['moving_total'],v['moving_passed']/v['moving_total']),
            min(t['passed']/t['total'],v['passed']/v['total']),
            t['moving_passed']+v['moving_passed'],*rank(result)[1:])


def ready(result):
    return all(r['passed']==r['total'] for r in result.values())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=Path('runs/calm_stationary/noise729_32k/initial.zip'))
    p.add_argument('--resume',type=Path)
    p.add_argument('--stage',type=int,choices=[0,1,2],default=0)
    p.add_argument('--r1',type=float,default=5.)
    p.add_argument('--steps',type=int,default=32768)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.steps<=0 or args.steps%1024:p.error('Use complete1024 transitions')
    torch.set_num_threads(1)
    if args.resume:
        model,env,parent=load_curriculum(args.resume,resume=True)
        if model.curriculum_stage!=args.stage or model.coverage_settings.r1!=args.r1:
            p.error('Explicit stage/R1 must match resume')
    else:
        meta=json.loads(Path(str(args.parent)+'.metadata.json').read_text())
        loader=load_curriculum if 'curriculum_training' in meta else load_stationary
        model,old,parent=loader(args.parent,resume=True)
        model.coverage_settings=replace(model.coverage_settings,r1=args.r1)
        env=transfer_curriculum(model,old,args.stage)
    args.output.mkdir(parents=True)
    started=time.monotonic();fixed=parameter_hash(model.policy.mlp_extractor.predictor)
    if args.resume:
        quality=calibrated_metrics(model);direction=direction_metrics(model)
        bootstrap=dict(passed=quality['passed'] and direction['passed'],updates=0,after=quality,
                       direction=direction,stop_reason='saved_quality')
    else:bootstrap=dict(passed=False)
    if not bootstrap['passed']:
        bootstrap=model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    initial=diagnostics(model);best=stage_rank(initial)
    ready_streak=int(ready(initial))
    summary=dict(status='running',parent_sha256=parent['checkpoint_sha256'],
        curriculum=curriculum_contract(args.stage),initial_steps=model.num_timesteps,requested_steps=args.steps,
        bootstrap=bootstrap,initial_validation=initial,history=[],final_test_opened=False,
        selection='minimum train/development moving pass fraction, overall pass fraction, then validation compatibility/range',
        ready_streak=ready_streak)
    save_curriculum(model,env,args.output/'initial.zip');save_curriculum(model,env,args.output/'best.zip')
    write_json(args.output/'summary.json',summary)
    print(dict(bootstrap=bootstrap['passed'],updates=bootstrap['updates'],direction=bootstrap['direction'],
               initial={s:(v['passed'],v['moving_passed']) for s,v in initial.items()}),flush=True)
    stop='step_budget' if bootstrap['passed'] else 'bootstrap_quality_failure'
    if bootstrap['passed']:
        for i in range(args.steps//1024):
            try:model.learn(1024,reset_num_timesteps=False,callback=CalmCallback())
            except RewardQualityFailure:stop='discriminator_quality_failure'
            assert fixed==parameter_hash(model.policy.mlp_extractor.predictor)
            row=dict(steps=model.num_timesteps,ppo=model.last_audit,quality=model.last_quality)
            if (i+1)%8==0 or i==args.steps//1024-1 or stop!='step_budget':
                row['validation']=diagnostics(model)
                candidate=stage_rank(row['validation'])
                if candidate>best:best=candidate;save_curriculum(model,env,args.output/'best.zip')
                quality_ready=stop=='step_budget' and row['quality']['passed']
                ready_streak=ready_streak+1 if quality_ready and ready(row['validation']) else 0
                summary['ready_streak']=ready_streak
                if ready_streak:
                    save_curriculum(model,env,args.output/'ready.zip')
                if ready_streak>=2:stop='stage_ready'
            summary['history'].append(row)
            summary.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started)
            save_curriculum(model,env,args.output/'last.zip');write_json(args.output/'summary.json',summary)
            print(dict(steps=model.num_timesteps,
                validation={s:(v['passed'],v['moving_passed']) for s,v in row.get('validation',{}).items()}),flush=True)
            if stop!='step_budget':break
    summary.update(status='complete',stop_reason=stop,trained_steps=model.num_timesteps,
                   best_selection_score=list(best),predictor_unchanged=True,elapsed_s=time.monotonic()-started)
    save_curriculum(model,env,args.output/'last.zip');write_json(args.output/'summary.json',summary)
    model.get_env().close()


if __name__=='__main__':main()
