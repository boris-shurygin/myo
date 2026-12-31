"""ADS03: repeat the bank stage with aligned stepwise acceleration errors."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_pointwise as e
from myo import direct_acceleration_manifest as manifest
from myo.train_vertical_ppo import write_json
from scripts.train_direct_acceleration_bank import load_parent_with_ledger
from scripts.train_direct_acceleration_style import Capture,configure,fresh_study,summary

DOCUMENT = Path('docs/acceleration-pointwise-protocol.md')


def start_bank(path):
    model,old_env,meta = load_parent_with_ledger(path,manifest.load_checked)
    old_summary = json.loads((path.parent/'summary.json').read_text())
    if old_summary['stop_reason']!='success' or model.study['dataset']!='native':
        raise ValueError('A successful ADS01 native parent is required')
    old_gate = e.parent.evaluate(model,'native')
    if old_gate['failures'] or old_gate['successes']!=old_gate['total']:
        raise ValueError('The selected parent must pass its original native gate')
    old_policy = e.parent.parameter_hash(model.policy)
    state = old_env.snapshot()
    env = e.DirectEnv()
    env.restore(dict(state,acceleration_normalization=copy.deepcopy(e.METRIC)))
    model.get_env().close()
    model.set_env(env,force_reset=False)
    study = fresh_study(model,'bank',parent=str(path))
    study.update(run_id='ADS03-L1',protocol=copy.deepcopy(e.PROTOCOL),
        warm_start_origin=copy.deepcopy(model.warm_start_origin),
        original_native_gate=old_gate['successes'],initial_policy_sha256=old_policy,
        parent_checkpoint_sha256=meta['checkpoint_sha256'])
    model.study = study
    env.stage,env.split,env.remaining = 'bank','train',[]
    obs,_ = env.reset()
    model._last_obs = obs[None]
    model._last_episode_starts = np.ones(1,dtype=bool)
    wrapper = model.get_env().envs[0]
    wrapper.needs_reset,wrapper.rewards = False,[]
    configure(model,'discovery','bank')
    if e.parent.parameter_hash(model.policy)!=old_policy:
        raise AssertionError('The objective migration changed policy weights')
    return model,env


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    if args.resume:
        model,env,_ = e.load(args.resume,resume=True)
        study = model.study
        if study['stop_reason'] is not None:
            raise ValueError('Finished experiments need a new protocol, not resume')
        started -= study['elapsed_s']
        best = Path(study['best_checkpoint'])
        for suffix in ('','.metadata.json'):
            shutil.copy2(str(best)+suffix,str(args.output/'best.zip')+suffix)
        study['events'].append(dict(kind='resume',parent=str(args.resume),steps=model.num_timesteps))
    else:
        model,env = start_bank(args.parent)
        study = model.study
    monitor = e.baseline.Monitor(**study['monitor'])
    start = study['dataset_start_steps']
    e.baseline.verify_training_configuration(model)
    study['best_checkpoint'] = str((args.output/'best.zip').resolve())
    sources = args.output/'sources'
    sources.mkdir()
    contract = e.contract(model.predictor_identity)
    for path in contract['sources']:
        destination = sources/path
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,destination)
    snapshot = sources/'protocol.snapshot.md'
    shutil.copy2(DOCUMENT if not args.resume else args.resume.parent/'sources/protocol.snapshot.md',snapshot)
    write_json(args.output/'protocol.json',dict(contract=contract,dataset='bank',dataset_start_steps=start,
        phase_schedule={phase:{'discovery':(3e-5,81.),'consolidation':(1.5e-5,729.)}.get(phase,pair)
                        for phase,pair in e.baseline.PHASES.items()},
        protocol_snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))

    def persist(filename='last.zip'):
        study.update(monitor=asdict(monitor),trained_steps=model.num_timesteps,
            elapsed_s=time.monotonic()-started)
        e.save(model,env,args.output/filename)
        write_json(args.output/'summary.json',summary(study))

    if not args.resume:
        initial = e.evaluate(model,'bank')
        study['best_key'] = [initial['failures'],initial['mean_profile_mse']]
        monitor.anchor = initial['mean_profile_mse']
        write_json(args.output/'initial_evaluation.json',initial)
        persist('best.zip')
    persist('start.zip')
    persist()
    while study['stop_reason'] is None:
        model.learn(e.PROTOCOL['rollout'],reset_num_timesteps=False,callback=Capture())
        with (args.output/'updates.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps,phase=monitor.phase,
                learning_rate=float(model.learning_rate),concentration=model.concentration,**model.last_audit))+'\n')
        relative = model.num_timesteps-start
        if relative%e.PROTOCOL['evaluation_interval']==0:
            panel = e.evaluate(model,'bank')
            key = [panel['failures'],panel['mean_profile_mse']]
            previous_phase,previous_start = monitor.phase,monitor.phase_start
            probe_anchor = study.get('probe_anchor')
            reason = monitor.observe(relative,panel)
            if previous_phase=='probe' and relative-previous_start>=e.PROTOCOL['probe_steps'] and reason!='success':
                progressed = key[1]<=probe_anchor*(1-e.PROTOCOL['significant_fraction'])
                reason = None if progressed else 'motor_plateau'
                if progressed:
                    monitor.phase,monitor.phase_start,monitor.stale = 'post_probe',relative,0
            write_json(args.output/f'evaluation_{model.num_timesteps:07d}.json',panel)
            study['history'].append(dict(steps=model.num_timesteps,relative_steps=relative,
                evaluated_phase=previous_phase,successes=panel['successes'],total=panel['total'],failures=panel['failures'],
                m=key[1],stale=monitor.stale,lr=float(model.learning_rate),k=model.concentration))
            if not np.isfinite(key[1]):
                reason = 'numerical_failure'
            if previous_phase!=monitor.phase:
                if monitor.phase=='probe':
                    study['probe_anchor'] = monitor.anchor
                configure(model,monitor.phase,'bank')
                study['events'].append(dict(kind='phase',steps=model.num_timesteps,new=monitor.phase,
                    lr=float(model.learning_rate),k=model.concentration))
                persist(previous_phase+'_end.zip')
            if key<study['best_key']:
                study['best_key'],study['best_steps'] = key,model.num_timesteps
                persist('best.zip')
            print('EVAL',model.num_timesteps,previous_phase,'M',round(key[1],6),
                'PASS',f"{panel['successes']}/{panel['total']}",'stale',monitor.stale,
                'LR',model.learning_rate,'K',model.concentration,flush=True)
            study['stop_reason'] = reason
            persist()
        if model.num_timesteps>=e.PROTOCOL['motor_budget'] and study['stop_reason'] is None:
            study['stop_reason'] = 'motor_budget'
    study['status'] = 'evaluating'
    persist()
    for label,filename in (('selected','best.zip'),('last','last.zip')):
        candidate,_,_ = e.load(args.output/filename)
        for split in ('validation','train','test'):
            write_json(args.output/f'{label}_{split}.json',e.evaluate(candidate,'bank',split))
        write_json(args.output/f'{label}_sampled.json',e.evaluate(candidate,'bank','test',
            deterministic=False,seeds=tuple(e.PROTOCOL['sampled_seeds'])))
        write_json(args.output/f'{label}_native_retention.json',e.evaluate(candidate,'native'))
        candidate.get_env().close()
    study['status'] = 'complete'
    persist()
    print('STOP',study['stop_reason'],'steps',model.num_timesteps,'best',study['best_steps'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--parent',type=Path)
    group.add_argument('--resume',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
