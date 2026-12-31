"""Matched hierarchical PPO: mixed, consistent, and annealed motor execution."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from experiment_vertical_alternating import retention
from myo.compact_velocity_reward import load_velocity_compact
from myo.vertical_adaptation_precision import adopt_precision
from myo.vertical_adaptation_study import StudySettings, make_study
from myo.vertical_alternating import save_pair
from myo.vertical_consistent_exploration import (adopt_consistent, attach, evaluate,
    load_pair, set_exploration, sources)
from myo.vertical_motion_ppo import parameter_hash


STAGES = [dict(lower=4096, upper=2048, actor_lr=2.5e-6, annealed_ratio=1.),
          dict(lower=3072, upper=1024, actor_lr=2.5e-6/3, annealed_ratio=9.),
          dict(lower=3072, upper=1024, actor_lr=2.5e-6/9, annealed_ratio=81.)]
NARROW_STAGES = [dict(lower=4096, upper=2048, actor_lr=6.25e-7, annealed_ratio=9.),
                 dict(lower=3072, upper=1024, actor_lr=6.25e-7/math.sqrt(3), annealed_ratio=27.),
                 dict(lower=3072, upper=1024, actor_lr=6.25e-7/3, annealed_ratio=81.)]
BRANCHES = ('mixed_constant', 'consistent_constant', 'consistent_annealed')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def brief(result):
    return {k: v for k, v in result.items() if k != 'cases'}


class Trace(BaseCallback):
    def __init__(self, directory, stage, phase):
        super().__init__()
        self.directory, self.stage, self.phase = directory, stage, phase
        self.logged = None

    def _on_training_start(self):
        env = self.model.get_env().envs[0].unwrapped
        self.rig = env.rig if hasattr(env, 'rig') else env
        self.task = self.rig.motion
        self.exposure = {}

    def report(self):
        if self.model.last_audit and self.logged != self.model.num_timesteps:
            self.logged = self.model.num_timesteps
            row = dict(stage=self.stage, phase=self.phase, steps=self.model.num_timesteps,
                actor_lr=float(self.model.learning_rate), **self.model.last_audit)
            if self.model.last_audit['accepted_steps'] == 0:
                if self.phase == 'lower':
                    e = self.model.task_contract['exploration']
                    set_exploration(self.model, e['ratio'], self.model.learning_rate/2, e['critic_lr'])
                else:
                    self.model.learning_rate /= 2
                    self.model._setup_lr_schedule()
                row['backoff_to'] = float(self.model.learning_rate)
            with (self.directory/'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')

    def _on_rollout_start(self):
        self.report()

    def _on_step(self):
        info = self.locals['infos'][0]
        self.exposure[self.task.name] = self.exposure.get(self.task.name, 0)+len(info.get('lower_samples', [0]))
        if self.locals['dones'][0]:
            self.task = self.rig.motion
        return True

    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        np.savez_compressed(self.directory/f'{self.phase}_{self.model.num_timesteps}.npz',
            observations=b.observations, actions=b.actions, rewards=b.rewards,
            values=b.values, advantages=b.advantages, returns=b.returns,
            episode_starts=b.episode_starts, log_probs=b.log_probs)

    def _on_training_end(self):
        self.report()
        with (self.directory/'task_exposure.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(stage=self.stage, phase=self.phase,
                native_by_task=self.exposure))+'\n')


def construct(args, branch, data):
    upper, original, meta = load_velocity_compact(args.parent, resume=True)
    dataset_meta = json.loads((args.data/'dataset.json').read_text())
    if dataset_meta['checkpoint_sha256'] != meta['checkpoint_sha256']:
        raise ValueError('Critic dataset parent mismatch')
    lower, env = make_study(upper.executor_bundle, upper.policy,
        StudySettings(calibration='warm'), data)
    weights = lower.policy.state_dict()
    weights.update(torch.load(args.data/'critic_warm.pt', weights_only=True))
    lower.policy.load_state_dict(weights)
    adopt_precision(lower)
    adopt_consistent(lower, sampled_upper_environment=branch != 'mixed_constant')
    initial_ratio = args.stages[0]['annealed_ratio'] if branch == 'consistent_annealed' else 1.
    set_exploration(lower, initial_ratio, args.stages[0]['actor_lr'], 2.5e-6)
    lower.task_contract['experiment'] = dict(branch=branch, profile=args.profile, stages=copy.deepcopy(args.stages),
        parent_sha256=meta['checkpoint_sha256'], critic_sha256=sha(args.data/'critic_warm.pt'),
        training_seed=90000, upper_lr=1e-5, critic_lr=2.5e-6,
        encoder='fixed', chart='fixed', physical_predictor='fixed',
        phase_boundary='new physical episode; continue task index; preserve weights/optimizer/value statistics')
    upper.learning_rate = 1e-5
    upper._setup_lr_schedule()
    upper.last_audit = {}
    original.close()
    assert all(s['lower'] % lower.n_steps == s['upper'] % upper.n_steps == 0 for s in args.stages)
    return upper, lower, env


def train(args, branch, data, baseline):
    directory = args.output/branch
    directory.mkdir()
    upper, lower, low_env = construct(args, branch, data)
    initial_upper_steps = upper.num_timesteps
    initial_upper_updates = upper.accepted_steps
    initial = dict(upper=parameter_hash(upper.policy), lower=parameter_hash(lower.policy))
    frozen = dict(encoder=parameter_hash(lower.policy.mlp_extractor.encoder),
                  predictor=parameter_hash(lower.policy.mlp_extractor.predictor))
    started = time.monotonic()
    if baseline is None:
        baseline = dict(hashes=initial, mean=evaluate(upper, lower),
                        sample=evaluate(upper, lower, sampled=True, seeds=(33000,33001,33002)))
        write(args.output/'baseline.json', baseline)
    else:
        assert baseline['hashes'] == initial
    summary = dict(status='running', branch=branch, profile=args.profile, sources=sources(),
        runner_sha256=sha(__file__), contract=copy.deepcopy(lower.task_contract),
        initial_hashes=initial, baseline='shared baseline.json; identical initial weights',
        stages=args.stages, history=[], cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=torch.get_num_threads(), note='One training seed; test only after fixed plan; no plateau claim')
    write(directory/'summary.json', summary)
    save_pair(upper, lower, directory/'initial')
    random.seed(90000); np.random.seed(90000); torch.manual_seed(90000)
    upper_env = None
    upper_case_index = 0
    for stage, settings in enumerate(args.stages, 1):
        ratio = settings['annealed_ratio'] if branch == 'consistent_annealed' else 1.
        set_exploration(lower, ratio, settings['actor_lr'], 2.5e-6)
        lower._last_obs = None; lower.last_audit = {}
        frozen_upper = parameter_hash(upper.policy)
        lower.learn(settings['lower'], reset_num_timesteps=False,
                    callback=Trace(directory, stage, 'lower'))
        assert parameter_hash(upper.policy) == frozen_upper
        after_lower = dict(upper=parameter_hash(upper.policy), lower=parameter_hash(lower.policy))
        if stage == 1:
            summary['first_lower_hashes'] = after_lower
        save_pair(upper, lower, directory/f'stage{stage}_lower')
        if upper_env is not None:
            upper_env.close()
        upper_env = attach(upper, lower, sampled=branch != 'mixed_constant', case_index=upper_case_index)
        upper.last_audit = {}
        upper.learn(settings['upper'], reset_num_timesteps=False,
                    callback=Trace(directory, stage, 'upper'))
        assert parameter_hash(lower.policy) == after_lower['lower']
        upper_case_index = upper_env.case_index
        result = {mode:evaluate(upper, lower, sampled=mode=='sample') for mode in ('mean', 'sample')}
        row = dict(stage=stage, exploration=copy.deepcopy(lower.task_contract['exploration']),
            results=result, lower_steps=lower.num_timesteps,
            upper_steps=upper.num_timesteps-initial_upper_steps,
            lower_accepted=lower.accepted_steps, upper_accepted=upper.accepted_steps-initial_upper_updates,
            elapsed_s=time.monotonic()-started)
        summary['history'].append(row)
        write(directory/'summary.json', summary)
        save_pair(upper, lower, directory/f'stage{stage}_upper')
        print(branch, 'stage', stage, {k:brief(v) for k,v in result.items()},
              'elapsed', round(row['elapsed_s'], 1), flush=True)
    assert parameter_hash(lower.policy.mlp_extractor.encoder) == frozen['encoder']
    assert parameter_hash(lower.policy.mlp_extractor.predictor) == frozen['predictor']
    summary.update(status='complete_budget', native_steps=lower.num_timesteps+5*(upper.num_timesteps-initial_upper_steps),
        final=dict(train_mean=evaluate(upper, lower, 'train'),
            validation_mean=summary['history'][-1]['results']['mean'],
            validation_sample=evaluate(upper, lower, sampled=True, seeds=(33000,33001,33002)),
            test_mean=evaluate(upper, lower, 'test'),
            test_sample=evaluate(upper, lower, 'test', sampled=True, seeds=(33000,33001,33002))),
        old9_mean=retention(upper, lower, 'validation'),
        elapsed_s=time.monotonic()-started)
    assert summary['native_steps'] == 30720
    write(directory/'summary.json', summary)
    save_pair(upper, lower, directory/'last')
    a,b,c = load_pair(directory/'last', sampled=True)
    for sampled in (False, True):
        replay = evaluate(a,b,'test',sampled=sampled,seeds=(33000,33001,33002) if sampled else (33000,))
        assert replay == summary['final']['test_sample' if sampled else 'test_mean']
    summary['reload_exact'] = dict(mean=True, sample=True)
    summary['elapsed_s'] = time.monotonic()-started
    write(directory/'summary.json', summary)
    print(branch, 'complete', {k:brief(v) for k,v in summary['final'].items()}, flush=True)
    for env in (c, upper_env, low_env):
        env.close()
    return baseline, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/vertical_consistent_exploration'))
    p.add_argument('--data', type=Path, default=Path('runs/vertical_adaptation_study'))
    p.add_argument('--parent', type=Path, default=Path('runs/calm_staged_upper/position_focused_lr/best.zip'))
    p.add_argument('--branches', nargs='+', choices=BRANCHES, default=list(BRANCHES))
    p.add_argument('--profile', choices=('matched','narrow_start'), default='matched')
    args = p.parse_args()
    if args.profile == 'narrow_start' and args.branches != ['consistent_annealed']:
        p.error('narrow_start is a single practical consistent_annealed branch')
    args.stages = NARROW_STAGES if args.profile == 'narrow_start' else STAGES
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=False)
    plan = dict(stages=args.stages, profile=args.profile, branches=args.branches, sources=sources(),
        runner_sha256=sha(__file__), parent_sha256=sha(args.parent),
        data_sha256=sha(args.data/'dataset.npz'), critic_sha256=sha(args.data/'critic_warm.pt'),
        budget_native_per_branch=30720, training_seed=90000,
        comparison=('Same LR/critic/prior/architecture/physics; lower execution law and motor noise only'
                    if args.profile == 'matched' else
                    'Practical narrow-start noise+LR package, not a one-factor control'))
    write(args.output/'plan.json', plan)
    (args.output/'runner.py').write_text(Path(__file__).read_text())
    data = dict(np.load(args.data/'dataset.npz'))
    baseline, summaries = None, []
    for branch in args.branches:
        baseline, summary = train(args, branch, data, baseline)
        summaries.append(summary)
    if len(summaries) > 1:
        assert all(s['first_lower_hashes'] == summaries[0]['first_lower_hashes'] for s in summaries)
    write(args.output/'completed.json', dict(branches=args.branches,
        total_native_steps=sum(s['native_steps'] for s in summaries),
        first_lower_identical=True if len(summaries)>1 else None))


if __name__ == '__main__':
    main()
