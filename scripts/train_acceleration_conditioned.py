"""Fresh phase-conditioned acceleration CALM; external train/dev plateau stop."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_acceleration_conditioned as experiment
from myo.body_predictor import load_predictor
from myo.train_vertical_ppo import write_json


class Capture(BaseCallback):
    def _on_rollout_start(self):
        from myo.train_vertical_hierarchy import backoff_rejected_rollout
        backoff_rejected_rollout(self.model, self.model.study)

    def _on_step(self):
        info = self.locals['infos'][0]
        self.model.pending_h.append(info['amp_history'].copy())
        self.model.pending_r.append(info['amp_reference'].copy())
        return True


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.monotonic()
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.resume:
        model, env, _ = experiment.load(args.resume, resume=True)
        summary = model.study
        if summary['runner_sha256'] != runner:
            raise ValueError('Training runner changed; explicit migration required')
        start -= summary['elapsed_s']
    else:
        predictor, _, identity = load_predictor(args.predictor)
        env = experiment.AccelerationEnv()
        model = experiment.make_model(env, predictor, identity, args.seed)
        summary = dict(status='running', seed=args.seed, phase='warm', phase_start=0,
            records={}, stale=0, confirmations=0, best_key=None, best_steps=None, history=[],
            runner_sha256=runner, elapsed_s=0., stop_reason=None,
            cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=1,
            plateau='evaluate8192; minimum warm32768, shape32768, broad131072, refine65536; six stale checks; 2% RMSE',
            test_opened=False)
        model.study = summary

    def persist(name='last.zip'):
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-start)
        experiment.save(model, env, args.output/name)
        write_json(args.output/'summary.json', summary)

    def phase(name, lr, k, broad):
        summary.update(phase=name, phase_start=model.num_timesteps, stale=0, records={})
        model.learning_rate = lr; model._setup_lr_schedule()
        model.concentration = k; model.install_exploration()
        env.broad = broad; env.remaining = []

    stop = None
    while stop is None:
        recovery = model.fit_discriminator(maximum_updates=args.d_updates)
        with (args.output/'discriminator.jsonl').open('a') as f:
            f.write(json.dumps(dict(steps=model.num_timesteps, **recovery))+'\n')
        print('D', model.num_timesteps, recovery['updates'], recovery['stop_reason'],
              round(recovery['quality']['score'], 3), flush=True)
        persist()
        if not recovery['quality']['passed']:
            if recovery['stop_reason'] == 'maximum_updates' and not args.smoke:
                continue
            stop = 'discriminator_'+recovery['stop_reason']
            break
        model.bind(env)
        model.learn(1024, reset_num_timesteps=False, callback=Capture())
        with (args.output/'updates.jsonl').open('a') as f:
            f.write(json.dumps(dict(steps=model.num_timesteps, phase=summary['phase'], **model.last_audit))+'\n')
        if model.num_timesteps % 8192 == 0 or args.smoke:
            # D is still the rollout D, E has changed. Physical error assessment
            # does not depend on D quality or its changing reward scale.
            panel = {s: experiment.evaluate(model, s, env.broad) for s in ('train', 'validation')}
            improved = False
            for split, p in panel.items():
                old = summary['records'].setdefault(split, dict(passed=-1, rmse=1e9))
                if p['passed'] > old['passed']:
                    old['passed'] = p['passed']; improved = True
                if p['acceleration_rmse_m_s2'] <= .98*old['rmse']:
                    old['rmse'] = p['acceleration_rmse_m_s2']; improved = True
            summary['stale'] = 0 if improved else summary['stale']+1
            key = [-panel['validation']['failures'], panel['validation']['passed']/panel['validation']['total'],
                   -panel['validation']['acceleration_rmse_m_s2']]
            row = dict(steps=model.num_timesteps, phase=summary['phase'], panel=panel, stale=summary['stale'])
            summary['history'].append(row)
            # Select from the broad evaluation only, so a simple warm task
            # cannot outrank the later transfer experiment.
            if env.broad and (summary['best_key'] is None or key > summary['best_key']):
                summary.update(best_key=key, best_steps=model.num_timesteps)
                persist('best.zip')
            print('EVAL', model.num_timesteps, summary['phase'],
                  [(s, p['passed'], p['total'], round(p['acceleration_rmse_m_s2'], 5)) for s, p in panel.items()],
                  'stale', summary['stale'], flush=True)
            elapsed = model.num_timesteps-summary['phase_start']
            ready = all(p['passed'] == p['total'] and not p['failures'] for p in panel.values()) and env.broad
            summary['confirmations'] = summary['confirmations']+1 if ready else 0
            if summary['confirmations'] >= 2:
                stop = 'all_train_development_twice'
            elif summary['phase'] == 'warm' and elapsed >= 32768:
                persist('warm_end.zip'); phase('shape', 3e-5, 729., False)
            elif summary['phase'] == 'shape' and elapsed >= 32768:
                persist('shape_end.zip'); phase('broad', 1.5e-5, 729., True)
            elif summary['phase'] == 'broad' and elapsed >= 131072 and summary['stale'] >= 6:
                persist('broad_end.zip'); phase('refine', 7.5e-6, 729., True)
            elif summary['phase'] == 'refine' and elapsed >= 65536 and summary['stale'] >= 6:
                persist('refine_end.zip'); phase('probe', 7.5e-6, 729., True)
            elif summary['phase'] == 'probe' and elapsed >= 8192:
                if improved:
                    phase('explore', 7.5e-6, 729., True)
                else:
                    stop = 'train_development_plateau_after_probe'
            elif summary['phase'] == 'explore' and elapsed >= 65536 and summary['stale'] >= 6:
                stop = 'train_development_plateau'
            if args.smoke:
                stop = 'smoke_only'
        if args.maximum_steps and model.num_timesteps >= args.maximum_steps:
            stop = 'explicit_debug_budget'
        persist()
    summary.update(status='complete', stop_reason=stop)
    persist()
    if (args.output/'best.zip').exists():
        best, _, _ = experiment.load(args.output/'best.zip')
        selected = {s: experiment.evaluate(best, s, True, samples=True) for s in ('train', 'validation', 'test')}
        write_json(args.output/'selected_evaluation.json', selected)
        summary['test_opened'] = True
    summary['elapsed_s'] = time.monotonic()-start
    write_json(args.output/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--d-updates', type=int, default=8192)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--maximum-steps', type=int, default=0, help='Debug only, zero disables budget stop')
    run(parser.parse_args())
