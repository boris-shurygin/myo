"""Learn task-level selection of a small frozen adversarial code repertoire."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import (CompactEnv, bundle_from_value, make_compact,
    save_compact, load_compact, evaluate_compact)
from myo.vertical_motion_ppo import parameter_hash


def rank(result):
    return result['failures'], -result['passed'], result['scored_rmse_m']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lower', type=Path, default=Path('runs/calm_value_protocol/stage0/ready.zip'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--stage', type=int, choices=(0, 1), default=0)
    p.add_argument('--learning-rate', type=float)
    p.add_argument('--max-steps', type=int, default=32768, help='Upper decisions; reaching cap is not a plateau')
    p.add_argument('--block', type=int, default=2048)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.block <= 0 or args.block % 256 or args.max_steps <= 0 or args.max_steps % args.block:
        p.error('Use complete 256-decision rollout blocks')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.resume:
        model, env, parent = load_compact(args.resume, resume=True)
        if getattr(model, 'compact_runner_sha256', None) != runner_hash:
            raise ValueError('Explicit runner migration required')
        if env.stage != args.stage:
            if args.stage != env.stage+1 or model.progress.get('confirmations', 0) < 2:
                raise ValueError('Advance only after two full upper-stage gates')
            env.stage = args.stage
            model._last_obs = None
            model.progress = dict(history=[], stale=0, confirmations=0)
        if args.learning_rate is not None:
            model.learning_rate = args.learning_rate
            model._setup_lr_schedule()
    else:
        if args.stage != 0:
            raise ValueError('Fresh upper begins on stage0')
        env = CompactEnv(bundle_from_value(args.lower), stage=0)
        model = make_compact(env, learning_rate=args.learning_rate or 1e-4)
    model.compact_runner_sha256 = runner_hash
    progress = model.progress
    initial_steps = model.num_timesteps
    frozen = parameter_hash(env.executor.policy)
    training = evaluate_compact(model, 'train')
    validation = evaluate_compact(model)
    same_stage = bool(progress['history'])
    if 'best_key' not in progress:
        progress.update(best_key=list(rank(validation)), anchor=list(rank(validation)),
                        best_steps=model.num_timesteps, best_validation=validation)
    save_compact(model, env, args.output/'initial.zip')
    if same_stage:
        parent_best = args.resume if progress['best_steps'] == initial_steps else args.resume.parent/'best.zip'
        meta = json.loads(Path(str(parent_best)+'.metadata.json').read_text())
        if (meta['trained_steps'] != progress['best_steps'] or meta['contract'] != env.contract()
                or meta['checkpoint_sha256'] != hashlib.sha256(parent_best.read_bytes()).hexdigest()):
            raise ValueError('Previous best identity mismatch')
        shutil.copyfile(parent_best, args.output/'best.zip')
        shutil.copyfile(Path(str(parent_best)+'.metadata.json'), args.output/'best.zip.metadata.json')
    else:
        save_compact(model, env, args.output/'best.zip')
    summary = dict(status='running', stage=env.stage, initial_steps=initial_steps,
        initial_train=training, initial_validation=validation, learning_rate=model.learning_rate,
        lower_sha256=model.executor_bundle['parent_sha256'], lower_weights_sha256=frozen,
        runner_sha256=runner_hash, progress=progress, updates=[],
        upper_dt_s=env.upper_repeat*.02, lower_dt_s=.02, maximum_additional_upper_steps=args.max_steps,
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
        objective='existing task q/v reward; lower, E, predictor immutable; no D in upper reward',
        gamma=model.gamma, gae_lambda=model.gae_lambda, normalized_value=True,
        chart=model.executor_bundle['chart'])
    started = time.monotonic()
    stop = 'step_cap'

    class Audit(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_start(self):
            if model.last_audit:
                if not summary['updates'] or summary['updates'][-1]['steps'] != model.num_timesteps:
                    summary['updates'].append(dict(steps=model.num_timesteps, **model.last_audit))
                backoff_rejected_rollout(model, progress)

    print(f'initial train={training["passed"]}/{training["total"]} dev={validation["passed"]}/{validation["total"]}', flush=True)
    write_json(args.output/'summary.json', summary)
    for _ in range(args.max_steps//args.block):
        model.learn(args.block, reset_num_timesteps=False, callback=Audit())
        if not summary['updates'] or summary['updates'][-1]['steps'] != model.num_timesteps:
            summary['updates'].append(dict(steps=model.num_timesteps, **model.last_audit))
        assert parameter_hash(env.executor.policy) == frozen
        training = evaluate_compact(model, 'train')
        validation = evaluate_compact(model)
        key = rank(validation)
        improved = key < tuple(progress['best_key'])
        if improved:
            progress.update(best_key=list(key), best_steps=model.num_timesteps, best_validation=validation)
        anchor = progress['anchor']
        meaningful = (key[:2] < tuple(anchor[:2]) or
                      (key[:2] == tuple(anchor[:2]) and anchor[2]-key[2] >= max(.00005, .02*anchor[2])))
        if meaningful:
            progress.update(anchor=list(key), stale=0)
        else:
            progress['stale'] += 1
        ready = all(r['passed'] == r['total'] for r in (training, validation))
        progress['confirmations'] = progress['confirmations']+1 if ready else 0
        progress['history'].append(dict(steps=model.num_timesteps, train=training, validation=validation))
        if improved:
            save_compact(model, env, args.output/'best.zip')
        save_compact(model, env, args.output/'last.zip')
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started,
                       lower_control_steps_added=(model.num_timesteps-initial_steps)*env.upper_repeat,
                       current_learning_rate=model.learning_rate)
        write_json(args.output/'summary.json', summary)
        print(f'steps={model.num_timesteps} train={training["passed"]}/{training["total"]} '
              f'dev={validation["passed"]}/{validation["total"]} rmse={validation["scored_rmse_m"]*1000:.3f}mm '
              f'stale={progress["stale"]} lr={model.learning_rate:g} elapsed={time.monotonic()-started:.1f}s', flush=True)
        if progress['confirmations'] >= 2:
            stop = 'ready_twice'
            save_compact(model, env, args.output/'ready.zip')
            break
        if model.num_timesteps-initial_steps >= 8192 and progress['stale'] >= 4:
            stop = 'development_plateau'
            break
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started, lower_weights_unchanged=parameter_hash(env.executor.policy) == frozen)
    write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    main()
