"""Run the gated lower stages of ACC-DIRECT-STYLE-01 without D rewards."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_direct_acceleration as e
from myo.body_predictor import load_predictor
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.train_vertical_ppo import write_json


class Capture(BaseCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model,self.model.study)

    def _on_step(self):
        info = self.locals['infos'][0]
        study = self.model.study
        row = [int(info['physical_episode_id']),float(info['interval_start_s']+info['interval_dt_s']),
               float(info['q_m']),float(info['v_m_s'])]
        if len(study['initial_physical_samples'])<8192:
            study['initial_physical_samples'].append(row)
        study['recent_physical_samples'].append(row)
        study['recent_physical_samples'] = study['recent_physical_samples'][-8192:]
        return True


def configure(model, phase, dataset):
    lr,k = e.baseline.PHASES[phase]
    if dataset=='bank':
        lr,k = {'discovery':(3e-5,81.),'consolidation':(1.5e-5,729.)}.get(phase,(lr,k))
    model.learning_rate = min(float(model.learning_rate),lr)
    model._setup_lr_schedule()
    for group in model.policy.optimizer.param_groups:
        group['lr'] = float(model.learning_rate)
    model.concentration = k
    model.install_exploration()


def summary(study):
    return {k:v for k,v in study.items() if k not in ('initial_physical_samples','recent_physical_samples')}


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    if args.resume:
        model,env,_ = e.load(args.resume,resume=True)
        study = model.study
        if study['stop_reason'] is not None:
            raise ValueError('A finished run requires a versioned continuation, not resume')
        started -= study['elapsed_s']
        prior = Path(study['best_checkpoint'])
        shutil.copy2(prior,args.output/'best.zip')
        shutil.copy2(str(prior)+'.metadata.json',str(args.output/'best.zip')+'.metadata.json')
        study['events'].append(dict(kind='resume',parent=str(args.resume),steps=model.num_timesteps))
    elif args.parent:
        model,env,_ = e.load(args.parent,resume=True)
        parent = copy.deepcopy(model.study)
        parent_summary = json.loads((args.parent.parent/'summary.json').read_text())
        if parent_summary['stop_reason']!='success' or parent['dataset']!='native':
            raise ValueError('The bank requires a successful native parent')
        gate = e.evaluate(model,'native')
        if gate['failures'] or gate['successes']!=gate['total']:
            raise ValueError('The chosen parent itself must pass the native acceleration gate')
        study = fresh_study(model,'bank',parent=str(args.parent))
        env.stage,env.split,env.remaining = 'bank','train',[]
        # A planned data-stage boundary, never replace the goal inside a rollout.
        obs,_ = env.reset()
        model._last_obs = obs[None]
        model._last_episode_starts = np.ones(1,dtype=bool)
        wrapper = model.get_env().envs[0]
        wrapper.needs_reset,wrapper.rewards = False,[]
        model.study = study
        configure(model,'discovery','bank')
    else:
        predictor,_,identity = load_predictor(args.predictor)
        model,env = e.make_model(predictor,identity)
        study = fresh_study(model,'native')
        model.study = study
    dataset = study['dataset']
    stage_start = study['dataset_start_steps']
    monitor = e.baseline.Monitor(**study['monitor'])
    e.baseline.verify_training_configuration(model)
    study['best_checkpoint'] = str((args.output/'best.zip').resolve())
    sources = args.output/'sources';sources.mkdir()
    contract = e.contract(model.predictor_identity)
    for path in contract['sources']:
        destination = sources/path
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,destination)
    shutil.copy2('docs/direct-acceleration-style-protocol.md',sources/'protocol.snapshot.md')
    write_json(args.output/'protocol.json',dict(contract=contract,dataset=dataset,
        dataset_start_steps=stage_start,phase_schedule={phase:(
            {'discovery':(3e-5,81.),'consolidation':(1.5e-5,729.)}.get(phase,pair)
            if dataset=='bank' else pair) for phase,pair in e.baseline.PHASES.items()},
        protocol_snapshot_sha256=hashlib.sha256((sources/'protocol.snapshot.md').read_bytes()).hexdigest()))

    def persist(filename='last.zip'):
        study.update(monitor=asdict(monitor),trained_steps=model.num_timesteps,
                     elapsed_s=time.monotonic()-started)
        e.save(model,env,args.output/filename)
        write_json(args.output/'summary.json',summary(study))

    if not args.resume:
        initial = e.evaluate(model,dataset)
        study['best_key'] = [initial['failures'],initial['mean_profile_mse']]
        monitor.anchor = initial['mean_profile_mse']
        write_json(args.output/'initial_evaluation.json',initial)
        persist('best.zip')
    persist('start.zip');persist()
    while study['stop_reason'] is None:
        model.learn(e.PROTOCOL['rollout'],reset_num_timesteps=False,callback=Capture())
        with (args.output/'updates.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps,phase=monitor.phase,
                learning_rate=float(model.learning_rate),concentration=model.concentration,**model.last_audit))+'\n')
        relative = model.num_timesteps-stage_start
        if relative%e.PROTOCOL['evaluation_interval']==0:
            panel = e.evaluate(model,dataset)
            key = [panel['failures'],panel['mean_profile_mse']]
            old_phase = monitor.phase
            old_phase_start = monitor.phase_start
            probe_anchor = study.get('probe_anchor')
            reason = monitor.observe(relative,panel)
            if old_phase=='probe' and relative-old_phase_start>=e.PROTOCOL['probe_steps'] and reason!='success':
                progressed = key[1]<=probe_anchor*(1-e.PROTOCOL['significant_fraction'])
                reason = None if progressed else 'motor_plateau'
                if progressed:
                    monitor.phase,monitor.phase_start,monitor.stale = 'post_probe',relative,0
            write_json(args.output/f'evaluation_{model.num_timesteps:07d}.json',panel)
            study['history'].append(dict(steps=model.num_timesteps,relative_steps=relative,
                evaluated_phase=old_phase,successes=panel['successes'],total=panel['total'],failures=panel['failures'],
                m=key[1],stale=monitor.stale,lr=float(model.learning_rate),k=model.concentration))
            if key<study['best_key']:
                study['best_key'],study['best_steps'] = key,model.num_timesteps
                persist('best.zip')
            print('EVAL',dataset,model.num_timesteps,old_phase,'M',round(key[1],6),
                'PASS',f"{panel['successes']}/{panel['total']}",'stale',monitor.stale,
                'case',[(round(r['nrmse'],4),round(r['gain'],3)) for r in panel['cases'][:1]],flush=True)
            if not np.isfinite(key[1]):
                reason = 'numerical_failure'
            if old_phase!=monitor.phase:
                persist(old_phase+'_end.zip')
                if monitor.phase=='probe':
                    study['probe_anchor'] = monitor.anchor
                configure(model,monitor.phase,dataset)
                study['events'].append(dict(kind='phase',steps=model.num_timesteps,new=monitor.phase,
                    lr=float(model.learning_rate),k=model.concentration))
                print('PHASE',dataset,monitor.phase,'LR',model.learning_rate,'K',model.concentration,flush=True)
            study['stop_reason'] = reason
            persist()
        if model.num_timesteps>=e.PROTOCOL['motor_budget'] and study['stop_reason'] is None:
            study['stop_reason'] = 'motor_budget'
    study['status'] = 'evaluating';persist()
    for label,filename in (('selected','best.zip'),('last','last.zip')):
        candidate,_,_ = e.load(args.output/filename)
        write_json(args.output/f'{label}_validation.json',e.evaluate(candidate,dataset))
        write_json(args.output/f'{label}_train.json',e.evaluate(candidate,dataset,'train'))
        write_json(args.output/f'{label}_test.json',e.evaluate(candidate,dataset,'test'))
        # Native has one case. A broad panel is sampled over all contexts for the bank.
        write_json(args.output/f'{label}_sampled.json',e.evaluate(candidate,dataset,'test',
            deterministic=False,seeds=tuple(e.PROTOCOL['sampled_seeds'])))
        candidate.get_env().close()
    study['status'] = 'complete';persist()
    print('STOP',dataset,study['stop_reason'],'steps',model.num_timesteps,'best',study['best_steps'],flush=True)


def fresh_study(model,dataset,parent=None):
    return dict(run_id='ADS01-L0' if dataset=='native' else 'ADS01-L1',protocol=e.PROTOCOL,
        dataset=dataset,dataset_start_steps=model.num_timesteps,parent=parent,status='running',
        stop_reason=None,best_steps=model.num_timesteps,trained_steps=model.num_timesteps,
        best_key=None,monitor=asdict(e.baseline.Monitor()),history=[],events=[],elapsed_s=0.,
        initial_physical_samples=[],recent_physical_samples=[],
        cpu_affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),torch_threads=1,
        teacher_actions_for_training=False,discriminator_updates=0)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--predictor',type=Path,default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--parent',type=Path)
    main(parser.parse_args())
