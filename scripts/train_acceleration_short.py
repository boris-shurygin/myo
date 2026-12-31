"""Fresh lower CALM/PPO on nine short acceleration references, with plateau stopping."""
import argparse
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

from myo import vertical_acceleration_short as experiment
from myo.acceleration_fraction_recovery import RecoveryMonitor
from myo.body_predictor import load_predictor
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.train_vertical_ppo import write_json


class Capture(BaseCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model, self.model.study)

    def _on_step(self):
        info = self.locals['infos'][0]
        if info['reward_scored']:
            self.model.pending_h.append(info['amp_history'].copy())
            self.model.pending_r.append(info['amp_reference'].copy())
        return True


def key(panel):
    return [-panel['failures'], -panel['normalized_profile_mse']]


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    protocol = dict(seed=args.seed, evaluate_every=8192, minimum_total_steps=327680,
        stage_minimums=dict(warm=32768, shape=32768, broad=131072, refine=131072),
        stage_lrs=dict(warm=3e-5, shape=3e-5, broad=1.5e-5, refine=7.5e-6),
        patience=8, relative_progress=.02, concentration=729.,
        maximum_steps=args.maximum_steps, maximum_d_recovery_updates=262144,
        discriminator_fit_budget=args.d_updates,
        success='three full train/dev acceleration passes; diagnostics also report waveform gain',
        selection='dev failures, then mean per-case normalized profile MSE; no q/v or D-return criterion',
        stopping='profile-error records and individual dev profiles; no q/v or reward plateau')
    if args.resume:
        model, env, _ = experiment.load(args.resume, resume=True)
        study = model.study
        if study['protocol'] != protocol:
            raise ValueError('Resume training protocol differs from the saved checkpoint')
        started -= study['elapsed_s']
        recovery = RecoveryMonitor(**study['d_recovery'])
    else:
        predictor, _, identity = load_predictor(args.predictor)
        env = experiment.AccelerationEnv()
        model = experiment.make_model(env, predictor, identity, args.seed)
        recovery = RecoveryMonitor(minimum_updates=131072)
        study = dict(status='running', protocol=protocol, phase='warm', phase_start=0,
            records={}, stale=0, confirmations=0, history=[], best_key=None, best_steps=None,
            stop_reason=None, elapsed_s=0., total_d_updates=0, d_fits=0,
            cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0),
            torch_threads=1, test_opened=False, initialization='fresh actor/critic/reference encoder/D/optimizers/value; '
                'same frozen physical encoder as historical architecture')
        model.study = study
    sources = args.output/'sources'; sources.mkdir()
    contract = experiment.contract(env, model.predictor_identity)
    for name in contract['source_hashes']:
        source = Path(experiment.__file__).parent/name
        if not source.exists():
            source = Path(__file__).parent/name
        shutil.copy2(source, sources/name)
    write_json(sources/'manifest.json', contract['source_hashes'])
    write_json(args.output/'protocol.json', dict(training=protocol, contract=contract))

    def persist(name='last.zip'):
        study.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started,
                     d_recovery=asdict(recovery))
        experiment.save(model, env, args.output/name)
        write_json(args.output/'summary.json', study)

    def phase(name):
        study.update(phase=name, phase_start=model.num_timesteps, stale=0, records={})
        model.learning_rate = protocol['stage_lrs'][name]; model._setup_lr_schedule()
        env.broad = name in ('broad', 'refine'); env.remaining = []

    if not args.resume:
        persist('start.zip')
        initial = experiment.evaluate(model, 'validation', True, samples=True)
        write_json(args.output/'initial_evaluation.json', initial)
        study.update(best_key=key(initial), best_steps=0)
        persist('best.zip')
    else:
        # A resumed segment can retain the globally selected checkpoint path.
        selected = Path(study['best_checkpoint']) if study.get('best_checkpoint') else args.resume
        shutil.copy2(selected, args.output/'best.zip')
        shutil.copy2(Path(str(selected)+'.metadata.json'), args.output/'best.zip.metadata.json')
    study['best_checkpoint'] = str((args.output/'best.zip').resolve())
    persist()
    while study['stop_reason'] is None:
        fit = model.fit_discriminator(maximum_updates=2 if args.smoke else args.d_updates)
        study['total_d_updates'] += fit['updates']; study['d_fits'] += 1
        with (args.output/'discriminator.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps, **fit))+'\n')
        print('D', model.num_timesteps, fit['updates'], fit['stop_reason'], round(fit['quality']['score'], 4), flush=True)
        if not fit['quality']['passed'] and not args.smoke:
            plateau = recovery.observe([fit])
            if plateau:
                study['stop_reason'] = 'extended_discriminator_plateau'
            elif recovery.updates >= protocol['maximum_d_recovery_updates']:
                study['stop_reason'] = 'explicit_discriminator_recovery_budget'
            persist()
            continue
        recovery = RecoveryMonitor(minimum_updates=131072)
        model.bind(env)
        model.learn(model.n_steps, reset_num_timesteps=False, callback=Capture())
        with (args.output/'updates.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps, phase=study['phase'], **model.last_audit))+'\n')
        if model.num_timesteps % protocol['evaluate_every'] == 0 or args.smoke:
            panels = {split: experiment.evaluate(model, split, env.broad if split == 'train' else True)
                      for split in ('train', 'validation')}
            neutral = experiment.evaluate(model, 'train', False, samples=True)
            row = dict(steps=model.num_timesteps, phase=study['phase'], panels=panels, neutral=neutral)
            improved = False
            for split, panel in panels.items():
                for case in panel['cases']:
                    # Preserve phase-specific records; no pass-count quantization.
                    name = split+'/'+case['skill']['name']+'/'+str(case['context'])
                    old = study['records'].get(name, float('inf'))
                    value = case['normalized_profile_mse']
                    if value <= .98*old:
                        study['records'][name] = value; improved = True
            study['stale'] = 0 if improved else study['stale']+1
            row['stale'] = study['stale']; study['history'].append(row)
            write_json(args.output/f'evaluation_{model.num_timesteps:07d}.json', row)
            if key(panels['validation']) > study['best_key']:
                study.update(best_key=key(panels['validation']), best_steps=model.num_timesteps)
                persist('best.zip')
            ready = all(p['passed'] == p['total'] and not p['failures'] for p in panels.values()) and env.broad
            study['confirmations'] = study['confirmations']+1 if ready else 0
            print('EVAL', model.num_timesteps, study['phase'],
                {s: [p['passed'], p['total'], round(p['normalized_profile_mse'], 4)] for s,p in panels.items()},
                'neutral', neutral['passed'], 'stale', study['stale'], flush=True)
            elapsed = model.num_timesteps-study['phase_start']
            stage = study['phase']
            if study['confirmations'] >= 3:
                study['stop_reason'] = 'all_train_development_three_times'
            elif elapsed >= protocol['stage_minimums'][stage]:
                if stage in ('warm', 'shape'):
                    persist(stage+'_end.zip'); phase('shape' if stage == 'warm' else 'broad')
                elif study['stale'] >= protocol['patience']:
                    if stage == 'broad':
                        persist('broad_end.zip'); phase('refine')
                    elif model.num_timesteps >= protocol['minimum_total_steps']:
                        study['stop_reason'] = 'acceleration_development_plateau'
        if args.smoke:
            study['stop_reason'] = 'smoke_only'
        elif args.maximum_steps and model.num_timesteps >= args.maximum_steps:
            study['stop_reason'] = 'explicit_motor_budget'
        persist()
    study['status'] = 'evaluating'; persist()
    best, _, _ = experiment.load(args.output/'best.zip')
    selected = {split: experiment.evaluate(best, split, True, samples=True)
                for split in ('train', 'validation', 'test')}
    write_json(args.output/'selected_evaluation.json', selected)
    sampled = experiment.evaluate(best, 'validation', True, samples=True,
        deterministic=False, seeds=(701, 702, 703, 704))
    write_json(args.output/'selected_sampled_evaluation.json', sampled)
    study.update(status='complete', test_opened=True, selected_summary={split:
        {k:v for k,v in panel.items() if k != 'cases'} for split,panel in selected.items()})
    persist()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--d-updates', type=int, default=16384)
    parser.add_argument('--maximum-steps', type=int, default=1048576)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
