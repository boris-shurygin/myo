"""One physically witnessed acceleration skill, from scratch, with D or direct PPO."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_acceleration_native_single as experiment
from myo.acceleration_fraction_recovery import RecoveryMonitor
from myo.body_predictor import load_predictor
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


class Capture(BaseCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model,self.model.study)

    def _on_step(self):
        info=self.locals['infos'][0]
        if self.model.get_env().envs[0].unwrapped.reward_kind=='discriminator' and info['reward_scored']:
            self.model.pending_h.append(info['amp_history'].copy())
            self.model.pending_r.append(info['amp_reference'].copy())
        return True


def fit_discriminator(model,budget):
    outer=np.random.get_state(); np.random.set_state(model.discriminator_rng)
    try:
        return model.fit_discriminator(maximum_updates=budget)
    finally:
        model.discriminator_rng=np.random.get_state();np.random.set_state(outer)


def compact(panel):
    return {k:v for k,v in panel.items() if k!='cases'}


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);started=time.monotonic()
    protocol=dict(seed=0,reward_kind=args.reward,maximum_steps=args.maximum_steps,
        stage_lrs=[3e-5,1.5e-5,7.5e-6],minimum_stage_steps=32768,patience=8,
        evaluate_every=4096,relative_progress=.02,rollout=1024,epochs=10,concentration=729.,
        success='three mean executions with profile and active NRMSE<=.3 and waveform gain .75..1.25; no q/v',
        data='one exact native witness, one q=v=0 start and one tempo; no out-of-sample claim',
        discriminator='single reference only; unchanged BCE/R1/Adam/T20/gate; separate NumPy RNG from PPO',
        minimum_d_recovery=32768,maximum_d_recovery=131072)
    if args.resume:
        model,env,_=experiment.load(args.resume,resume=True);study=model.study
        if study['protocol']!=protocol:raise ValueError('Sanity protocol resume mismatch')
        started-=study['elapsed_s'];recovery=RecoveryMonitor(**study['d_recovery'])
        prior=Path(study['best_checkpoint'])
        shutil.copy2(prior,args.output/'best.zip')
        shutil.copy2(Path(str(prior)+'.metadata.json'),args.output/'best.zip.metadata.json')
    else:
        predictor,_,identity=load_predictor(args.predictor)
        env=experiment.AccelerationEnv(args.reward)
        model=experiment.make_model(env,predictor,identity)
        study=dict(status='running',protocol=protocol,stage=0,stage_start=0,stale=0,record=None,
            confirmations=0,best_mse=None,best_steps=0,history=[],stop_reason=None,
            trained_steps=0,total_d_updates=0,elapsed_s=0.,
            cpu_affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),torch_threads=1,
            initialization=dict(policy_sha256=parameter_hash(model.policy),discriminator_sha256=parameter_hash(model.discriminator),
                body_predictor_identity=identity),witness_used_as_actions_for_training=False)
        model.study=study;recovery=RecoveryMonitor(minimum_updates=32768)
    study['best_checkpoint']=str((args.output/'best.zip').resolve())
    sources=args.output/'sources';sources.mkdir()
    contract=experiment.contract(env,model.predictor_identity)
    for name in contract['source_hashes']:
        source=Path(experiment.__file__).parent/name
        if not source.exists():source=Path(__file__).parent/name
        shutil.copy2(source,sources/name)
    write_json(sources/'manifest.json',contract['source_hashes'])
    write_json(args.output/'protocol.json',dict(training=protocol,contract=contract))

    def persist(name='last.zip'):
        study.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started,d_recovery=asdict(recovery))
        experiment.save(model,env,args.output/name);write_json(args.output/'summary.json',study)

    if not args.resume:
        initial=experiment.evaluate(model)
        study['best_mse']=study['record']=initial['mean_profile_mse']
        write_json(args.output/'initial_evaluation.json',initial)
        write_json(args.output/'witness_evaluation.json',experiment.evaluate(model,teacher=True))
        write_json(args.output/'witness_sampled_evaluation.json',experiment.evaluate(model,teacher=True,teacher_noise=True,
            seeds=tuple(range(801,817))))
        persist('best.zip')
    persist('start.zip');persist()
    while study['stop_reason'] is None:
        if args.reward=='discriminator':
            fit=fit_discriminator(model,16384)
            study['total_d_updates']+=fit['updates']
            with (args.output/'discriminator.jsonl').open('a') as file:
                file.write(json.dumps(dict(steps=model.num_timesteps,**fit))+'\n')
            if not fit['quality']['passed']:
                if recovery.observe([fit]):study['stop_reason']='single_discriminator_recovery_plateau'
                elif recovery.updates>=131072:study['stop_reason']='single_discriminator_recovery_budget'
                persist();continue
            recovery=RecoveryMonitor(minimum_updates=32768)
        model.bind(env);model.learn(1024,reset_num_timesteps=False,callback=Capture())
        with (args.output/'updates.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps,stage=study['stage'],**model.last_audit))+'\n')
        if model.num_timesteps%4096==0:
            panel=experiment.evaluate(model);mse=panel['mean_profile_mse'];value=panel['cases'][0]
            improved=mse<=.98*study['record']
            if improved:study['record']=mse
            study['stale']=0 if improved else study['stale']+1
            study['confirmations']=study['confirmations']+1 if value['success'] else 0
            row=dict(steps=model.num_timesteps,stage=study['stage'],stale=study['stale'],**compact(panel))
            study['history'].append(row)
            write_json(args.output/f'evaluation_{model.num_timesteps:07d}.json',panel)
            if mse<study['best_mse']:
                study.update(best_mse=mse,best_steps=model.num_timesteps);persist('best.zip')
            print('EVAL',model.num_timesteps,'stage',study['stage'],'MSE',round(mse,5),
                'active',round(value['active_nrmse'],4),'gain',round(value['waveform_gain'],4),
                'stale',study['stale'],flush=True)
            elapsed=model.num_timesteps-study['stage_start']
            if study['confirmations']>=3:study['stop_reason']='single_acceleration_success_three_times'
            elif elapsed>=32768 and study['stale']>=8:
                if study['stage']<2:
                    persist(f"stage{study['stage']}_end.zip")
                    study.update(stage=study['stage']+1,stage_start=model.num_timesteps,stale=0,record=mse)
                    rate=protocol['stage_lrs'][study['stage']]
                    model.learning_rate=rate;model._setup_lr_schedule()
                else:study['stop_reason']='single_acceleration_plateau'
        if model.num_timesteps>=args.maximum_steps:study['stop_reason']='single_explicit_motor_budget'
        persist()
    study['status']='evaluating';persist()
    for label,filename in (('selected','best.zip'),('last','last.zip')):
        candidate,_,_=experiment.load(args.output/filename)
        write_json(args.output/f'{label}_evaluation.json',experiment.evaluate(candidate))
        write_json(args.output/f'{label}_sampled_evaluation.json',experiment.evaluate(candidate,deterministic=False,
            seeds=tuple(range(801,817))))
        write_json(args.output/f'{label}_witness_evaluation.json',experiment.evaluate(candidate,teacher=True))
        if args.reward=='discriminator':
            write_json(args.output/f'{label}_witness_sampled_evaluation.json',experiment.evaluate(candidate,teacher=True,
                teacher_noise=True,seeds=tuple(range(801,817))))
    study['status']='complete';persist()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reward',choices=('discriminator','direct'),default='discriminator')
    parser.add_argument('--predictor',type=Path,default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--maximum-steps',type=int,default=262144)
    parser.add_argument('--resume',type=Path)
    run(parser.parse_args())
