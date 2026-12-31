"""Matched native-budget pilot: alternating task PPO versus upper-only PPO."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo.compact_velocity_reward import load_velocity_compact
from myo.vertical_alternating import (AdaptiveExecutor, attach_lower, evaluate,
    load_pair, make_lower, save_pair, source_identity)
from myo.vertical_calm import CLIP_TIMES, features
from myo.vertical_calm_compact import compact_tasks
from myo.vertical_calm_tempo import tempo_bank
from myo.vertical_motion import VerticalMotionEnv
from myo.vertical_motion_ppo import parameter_hash
from myo.train_vertical_hierarchy import backoff_rejected_rollout


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def compact(result):
    return {key: value for key, value in result.items() if key != 'cases'}


def retention(upper, lower, split):
    """Read-only fixed-code replay of all nine original canonical skills."""
    env = VerticalMotionEnv()
    executor = AdaptiveExecutor(upper.executor_bundle, lower)
    cases = []
    for task in tempo_bank(0, split)['tasks']:
        clip = features(task, CLIP_TIMES)
        with torch.no_grad():
            code = lower.policy.mlp_extractor.encoder(torch.tensor(clip[None])).numpy()[0]
        env.physical.reset(task.start_m)
        env.previous = env.physical.excitation.copy()
        rows = []
        for _ in range(100):
            action = executor.excitation(env.state_observation(), code)
            env.physical.step(action)
            env.previous = action.copy()
            q, v = task.reference(env.physical.time)
            rows.append((env.physical.position-q, env.physical.velocity-v))
        a = np.asarray(rows)
        cases.append(dict(task=asdict(task), position_rmse_m=float(np.sqrt(np.mean(a[:, 0]**2))),
                          velocity_rmse_m_s=float(np.sqrt(np.mean(a[:, 1]**2)))))
    env.close()
    return dict(position_rmse_m=float(np.mean([c['position_rmse_m'] for c in cases])), cases=cases)


class Audit(BaseCallback):
    def __init__(self, path, phase):
        super().__init__(); self.path = path; self.phase = phase

    def _on_step(self):
        return True

    def report(self):
        if self.model.last_audit:
            progress = getattr(self.model, 'alternating_progress', {})
            self.model.alternating_progress = progress
            if progress.get('last_logged_step') == self.model.num_timesteps:
                return
            backoff_rejected_rollout(self.model, progress)
            progress['last_logged_step'] = self.model.num_timesteps
            row = dict(phase=self.phase, steps=self.model.num_timesteps, **self.model.last_audit)
            row['learning_rate'] = float(self.model.learning_rate)
            with self.path.open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')

    def _on_rollout_start(self):
        self.report()

    def _on_training_end(self):
        self.report()


def train(args, branch):
    directory = args.output/branch
    directory.mkdir()
    upper, original, metadata = load_velocity_compact(args.parent, resume=True)
    lower, lower_env = make_lower(upper.executor_bundle, upper.policy,
        learning_rate=args.lower_lr, prior_weight=args.prior_weight)
    upper.learning_rate = args.upper_lr
    upper._setup_lr_schedule()
    upper.last_audit = {}
    upper_env = attach_lower(upper, lower)
    original.close()
    frozen_encoder = parameter_hash(lower.policy.mlp_extractor.encoder)
    frozen_predictor = parameter_hash(lower.policy.mlp_extractor.predictor)
    initial_upper, initial_lower = parameter_hash(upper.policy), parameter_hash(lower.policy)
    started = time.monotonic()
    summary = dict(branch=branch, status='running', sources=source_identity(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parent=str(args.parent), parent_sha256=metadata['checkpoint_sha256'],
        initial_upper_sha256=initial_upper, initial_lower_sha256=initial_lower,
        upper_start_steps=upper.num_timesteps, contract=lower.task_contract,
        upper_lr=args.upper_lr, lower_lr=args.lower_lr, rounds=args.rounds,
        upper_block=args.upper_steps, lower_block=args.lower_steps,
        native_budget_matching='control extra upper decisions = lower block /5',
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
        note='One-seed bounded pilot; no claim of convergence or plateau', history=[])

    def record(round_index, phase):
        results = {s: evaluate(upper, lower, s) for s in ('train', 'validation')}
        old = {s: retention(upper, lower, s) for s in ('train', 'validation')}
        row = dict(round=round_index, phase=phase, upper_steps=upper.num_timesteps,
            lower_steps=lower.num_timesteps, results=results, retention=old,
            lower_sha256=parameter_hash(lower.policy), upper_sha256=parameter_hash(upper.policy),
            lower_accepted_updates=lower.accepted_steps,
            upper_accepted_updates=upper.accepted_steps,
            lower_learning_progress=getattr(lower, 'alternating_progress', {}),
            upper_learning_progress=getattr(upper, 'alternating_progress', {}),
            elapsed_s=time.monotonic()-started)
        summary['history'].append(row)
        write(directory/'summary.json', summary)
        print(branch, round_index, phase,
            {s: compact(results[s]) for s in results}, 'elapsed', round(row['elapsed_s'], 1), flush=True)
        save_pair(upper, lower, directory/f'round{round_index}_{phase}')
        assert parameter_hash(lower.policy.mlp_extractor.encoder) == frozen_encoder
        assert parameter_hash(lower.policy.mlp_extractor.predictor) == frozen_predictor

    record(0, 'initial')
    for i in range(1, args.rounds+1):
        if branch == 'alternating':
            before = parameter_hash(upper.policy)
            lower_env.rig.case_index = 0
            lower._last_obs = None
            lower.last_audit = {}
            lower.learn(args.lower_steps, reset_num_timesteps=False,
                        callback=Audit(directory/'updates.jsonl', 'lower'))
            assert parameter_hash(upper.policy) == before
            record(i, 'lower')
            upper_env = attach_lower(upper, lower)
            steps = args.upper_steps
        else:
            # Equal number of additional native20ms plant transitions.
            steps = args.upper_steps+args.lower_steps//5
            upper_env = attach_lower(upper, lower)
        frozen = parameter_hash(lower.policy)
        upper.last_audit = {}
        upper.learn(steps, reset_num_timesteps=False,
                    callback=Audit(directory/'updates.jsonl', 'upper'))
        assert parameter_hash(lower.policy) == frozen
        record(i, 'upper')
    if branch == 'upper_only':
        assert parameter_hash(lower.policy) == initial_lower
    # Test is read only after the last round; not used to choose hyperparameters.
    summary.update(status='complete_budget', elapsed_s=time.monotonic()-started,
        test=evaluate(upper, lower, 'test'),
        native_steps_added=(upper.num_timesteps-summary['upper_start_steps'])*5+lower.num_timesteps,
        final_lower_sha256=parameter_hash(lower.policy), final_upper_sha256=parameter_hash(upper.policy))
    write(directory/'summary.json', summary)
    save_pair(upper, lower, directory/'last')
    restored_upper, restored_lower, restored_env = load_pair(directory/'last')
    replay = evaluate(restored_upper, restored_lower, 'test')
    assert replay == summary['test']
    summary['pair_reload_exact'] = True
    write(directory/'summary.json', summary)
    restored_env.close(); upper_env.close(); lower_env.close()
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path,
        default=Path('runs/calm_staged_upper/position_focused_lr/best.zip'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=('both', 'alternating', 'upper_only'), default='both')
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--lower-steps', type=int, default=10240)
    p.add_argument('--upper-steps', type=int, default=2048)
    p.add_argument('--upper-lr', type=float, default=1e-5)
    p.add_argument('--lower-lr', type=float, default=1e-5)
    p.add_argument('--prior-weight', type=float, default=.1)
    args = p.parse_args()
    if args.lower_steps % 5120 or args.upper_steps % 1024:
        p.error('Use complete1024 rollouts and native-budget matching multiples')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    branches = ('alternating', 'upper_only') if args.mode == 'both' else (args.mode,)
    results = {name: train(args, name) for name in branches}
    write(args.output/'comparison.json', {name: dict(
        initial={s: compact(r['history'][0]['results'][s]) for s in ('train', 'validation')},
        final={s: compact(r['history'][-1]['results'][s]) for s in ('train', 'validation')},
        test=compact(r['test']), native_steps_added=r['native_steps_added'],
        elapsed_s=r['elapsed_s'], exact_reload=r['pair_reload_exact']) for name, r in results.items()})


if __name__ == '__main__':
    main()
