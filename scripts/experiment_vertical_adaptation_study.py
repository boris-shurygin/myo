"""One-parent controls for hierarchical adaptation; screen then alternate."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiment_vertical_alternating import Audit, retention as old_retention
from myo.compact_temporal_exploration import score
from myo.compact_velocity_reward import load_velocity_compact, VelocityCompactEnv
from myo.vertical_adaptation_study import (StudySettings, StudyExecutor, attach,
    calibrate, make_study, load_study_pair, value_metrics, sources)
from myo.vertical_alternating import save_pair
from myo.vertical_alternating import TaskLowerEnv
from myo.vertical_calm_exploration import ConcentratedBeta
from myo.vertical_adaptation_precision import adopt_precision, load_precise_pair
from myo.vertical_calm_compact import compact_tasks
from myo.vertical_calm_value import ValuePPO, critic_parameter
from myo.vertical_motion_ppo import parameter_hash


RECIPES = dict(
    cold=StudySettings(),
    constant=StudySettings(calibration='constant'),
    warm=StudySettings(calibration='warm'),
    fast_critic=StudySettings(calibration='warm', critic_ratio=40.),
    actor_moments=StudySettings(inherit_actor_optimizer=True),
    rehearsal=StudySettings(calibration='warm', rehearsal_fraction=.5),
    strong_prior=StudySettings(calibration='warm', prior_weight=1.),
    wide_noise=StudySettings(calibration='warm', concentration_ratio=1/9),
    goal_actor=StudySettings(calibration='warm', goal_actor=True),
    small_actor=StudySettings(calibration='warm', actor_lr=6.25e-7, critic_ratio=4.),
    lambda_one=StudySettings(calibration='warm'),
    large_batch=StudySettings(calibration='warm'),
    few_epochs=StudySettings(calibration='warm'),
    entropy_zero=StudySettings(calibration='warm'),
    wide_matched=StudySettings(calibration='warm', concentration_ratio=1/9),
    reward_center=StudySettings(calibration='constant'),
    narrow_noise=StudySettings(calibration='warm', actor_lr=6.25e-7, critic_ratio=4., concentration_ratio=9.),
    narrow_strength=StudySettings(calibration='warm', actor_lr=6.25e-7, critic_ratio=4.,
        concentration_ratio=9., prior_weight=.1/9),
    warm_precise=StudySettings(calibration='warm'),
    narrow_precise=StudySettings(calibration='warm', actor_lr=6.25e-7, critic_ratio=4.,
        concentration_ratio=9., prior_weight=.1/9))


class RewardCenteredEnv(TaskLowerEnv):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return obs, reward-self.reward_center, terminated, truncated, info


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def brief(result):
    return {k: v for k, v in result.items() if k != 'cases'}


def action_stats(lower, data):
    x = torch.tensor(data['observations'][::7])
    with torch.no_grad():
        current = lower.policy.get_distribution(x).distribution
        anchor = lower.anchor_policy.get_distribution(x).distribution
        return dict(mean=current.mean.mean(0).tolist(), std=current.stddev.mean(0).tolist(),
            mean_abs_command_change=float((current.mean-anchor.mean).abs().mean()),
            mean_anchor_kl=float(torch.distributions.kl_divergence(anchor, current).sum(-1).mean()))


def mc_metrics(lower, data):
    mask = data['split'] == 'validation'
    return value_metrics(lower.policy, torch.tensor(data['observations'][mask]),
                         np.asarray(data['targets'][mask], dtype=np.float32)
                         -getattr(lower, 'reward_shift', 0.)/(1-.99))


def evaluate(upper, lower, split='validation'):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = VelocityCompactEnv(upper.executor_bundle, split=split)
    env.executor = StudyExecutor(upper.executor_bundle, lower, env)
    cases = []
    try:
        for task in compact_tasks(split):
            obs, _ = env.reset(options={'task': asdict(task)})
            rows = []
            while not env.done:
                action, _ = upper.predict(obs, deterministic=True)
                obs, _, failed, _, info = env.step(action)
                rows.extend(info['lower_samples'])
            result = score(task, rows, failed)
            a = np.asarray(rows)
            acceleration = np.diff(np.r_[0., a[:, 2]])/.02
            jerk = np.diff(acceleration)/.02
            valid = a[:, 0] >= (task.onset_s+1 if task.family == 'step' else .4)
            result.update(jerk_rms_m_s3=float(np.sqrt(np.mean(jerk**2))),
                signed_error_m=float((a[valid, 1]-a[valid, 3]).mean()),
                samples=a.tolist())
            cases.append(result)
    finally:
        env.close()
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases),
        failures=sum(c['failed'] for c in cases),
        scored_rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])),
        signed_error_m=float(np.mean([c['signed_error_m'] for c in cases])),
        jerk_rms_m_s3=float(np.mean([c['jerk_rms_m_s3'] for c in cases])), cases=cases)


def prepare(args, data):
    path = args.root/'critic_warm.pt'
    if path.exists():
        return
    upper, original, _ = load_velocity_compact(args.parent)
    lower, env = make_study(upper.executor_bundle, upper.policy, RECIPES['warm'], data)
    report = calibrate(lower, data, 'warm')
    weights = {name: tensor for name, tensor in lower.policy.state_dict().items()
               if critic_parameter(name)}
    torch.save(weights, path)
    write(args.root/'critic_preparation.json', report)
    historical = ValuePPO.load('runs/calm_staged_normalized_extended/seed0/controller/best.zip', device='cpu')
    assert parameter_hash(historical.policy) == upper.executor_bundle['parent_policy_sha256']
    states = {name: copy.deepcopy(historical.policy.optimizer.state[p])
              for name, p in historical.policy.named_parameters()
              if not critic_parameter(name) and p in historical.policy.optimizer.state}
    torch.save(states, args.root/'actor_optimizer.pt')
    original.close(); env.close()
    print('critic preparation', report['before']['validation'], '->', report['after']['validation'], flush=True)


class Capture(Audit):
    def _on_training_start(self):
        self.tasks = []
        self.exposure = {}
        for wrapper in self.model.get_env().envs:
            env = wrapper.unwrapped
            self.tasks.append((env.rig if hasattr(env,'rig') else env).motion)

    def _on_step(self):
        for i,(done,info) in enumerate(zip(self.locals['dones'],self.locals['infos'])):
            task = self.tasks[i]
            key=task.name
            self.exposure[key]=self.exposure.get(key,0)+len(info.get('lower_samples',[0]))
            if done:
                env=self.model.get_env().envs[i].unwrapped
                self.tasks[i]=(env.rig if hasattr(env,'rig') else env).motion
        return True

    def _on_training_end(self):
        super()._on_training_end()
        with (self.path.parent/'task_exposure.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(phase=self.phase,steps=self.model.num_timesteps,
                native_by_task=self.exposure))+'\n')

    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        np.savez_compressed(self.path.parent/f'{self.phase}_{self.model.num_timesteps}.npz',
            observations=b.observations, actions=b.actions, rewards=b.rewards,
            values=b.values, advantages=b.advantages, returns=b.returns,
            episode_starts=b.episode_starts, log_probs=b.log_probs)


def construct(args, name, data):
    upper, original, meta = load_velocity_compact(args.parent, resume=True)
    setting = RECIPES.get(name, StudySettings())
    states = torch.load(args.root/'actor_optimizer.pt', weights_only=True)
    lower, env = make_study(upper.executor_bundle, upper.policy, setting, data, actor_optimizer=states)
    if setting.calibration == 'constant':
        calibrate(lower, data, 'constant')
    elif setting.calibration == 'warm':
        weights = lower.policy.state_dict()
        weights.update(torch.load(args.root/'critic_warm.pt', weights_only=True))
        lower.policy.load_state_dict(weights)
    if name == 'lambda_one':
        lower.gae_lambda = 1.; lower.rollout_buffer.gae_lambda = 1.
    elif name == 'large_batch':
        lower.batch_size = 1024
    elif name == 'few_epochs':
        lower.n_epochs = 1
    elif name == 'entropy_zero':
        lower.ent_coef = 0.
    elif name in ('wide_matched', 'narrow_noise', 'narrow_strength', 'narrow_precise'):
        lower.anchor_policy.action_dist = ConcentratedBeta(2, lower.policy.concentration)
    elif name == 'reward_center':
        constant = float(lower.policy.value_net.mean)
        lower.policy.value_net.mean.zero_()
        lower.reward_shift = (1-.99)*constant
        env.__class__ = RewardCenteredEnv
        env.reward_center = lower.reward_shift
    lower.task_contract['algorithm'] = dict(gae_lambda=lower.gae_lambda,
        batch_size=lower.batch_size, n_epochs=lower.n_epochs, ent_coef=lower.ent_coef,
        lower_reward_shift=getattr(lower, 'reward_shift', 0.),
        matched_noise_prior=name in ('wide_matched', 'narrow_noise', 'narrow_strength', 'narrow_precise'))
    lower.task_contract['phase_task_cycle'] = 'Continue task index across phases; new physical episode; partial episode discarded'
    if name in ('warm_precise', 'narrow_precise'):
        adopt_precision(lower)
    original.close()
    upper.learning_rate = 1e-5; upper._setup_lr_schedule(); upper.last_audit = {}
    return upper, lower, env, meta


def train(args, name, data):
    directory = args.root/(args.series or args.phase)/name
    directory.mkdir(parents=True)
    upper, lower, env, meta = construct(args, name, data)
    upper_start = upper.num_timesteps
    initial_upper = parameter_hash(upper.policy)
    frozen_e = parameter_hash(lower.policy.mlp_extractor.encoder)
    frozen_p = parameter_hash(lower.policy.mlp_extractor.predictor)
    started = time.monotonic()
    setting = RECIPES.get(name, StudySettings())
    summary = dict(status='running', phase=args.phase, recipe=name, settings=asdict(setting),
        parent_sha256=meta['checkpoint_sha256'], sources=sources(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        initial_mc_critic=mc_metrics(lower, data),
        algorithm=lower.task_contract['algorithm'],
        initial_action_stats=action_stats(lower, data),
        historical_retention_comparable=not setting.goal_actor,
        history=[], training_budget_native=None, note='One parent; whole-episode held-out critic labels; no test selection')
    save_pair(upper, lower, directory/'initial')
    if args.phase == 'screen':
        lower_blocks, upper_block = [4096], 0
    elif name == 'upper_only':
        lower_blocks, upper_block = [0, 0], 3072
    elif args.short:
        lower_blocks, upper_block = [2048, 3072, 2048, 3072], 1024
    else:
        lower_blocks, upper_block = [args.lower_block]*args.rounds, args.upper_block
    torch.manual_seed(90000); np.random.seed(90000); random.seed(90000)
    upper_case_index = 0

    def record(index, phase):
        final = index == len(lower_blocks) and phase == ('upper' if upper_block else 'lower')
        splits = ('train','validation') if final or args.phase=='screen' else ('validation',)
        results = {s: evaluate(upper, lower, s) for s in splits}
        # For privileged-actor control, these goal-zero old-code probes are
        # recorded but explicitly not used as a comparable retention score.
        if phase=='upper' and summary['history']:
            retained=summary['history'][-1]['retention']
        else:
            old_splits = ('train','validation') if index==len(lower_blocks) or args.phase=='screen' else ('validation',)
            retained = {s: old_retention(upper, lower, s) for s in old_splits}
        row = dict(round=index, phase=phase, results=results, retention=retained,
            mc_critic=mc_metrics(lower, data), lower_steps=lower.num_timesteps,
            action_stats=action_stats(lower, data),
            upper_steps=upper.num_timesteps, lower_accepted=lower.accepted_steps,
            lower_weights_sha256=parameter_hash(lower.policy), upper_weights_sha256=parameter_hash(upper.policy),
            elapsed_s=time.monotonic()-started)
        summary['history'].append(row)
        write(directory/'summary.json', summary)
        print(args.phase, name, index, phase, {s: brief(results[s]) for s in results},
              'MC', row['mc_critic']['rmse'], 'elapsed', round(row['elapsed_s'], 1), flush=True)
        save_pair(upper, lower, directory/f'round{index}_{phase}')

    for i, lower_block in enumerate(lower_blocks, 1):
        before = parameter_hash(upper.policy)
        lower._last_obs = None; lower.last_audit = {}
        if lower_block:
            lower.learn(lower_block, reset_num_timesteps=False,
                        callback=Capture(directory/'updates.jsonl', 'lower'))
        assert parameter_hash(upper.policy) == before
        if lower_block:
            record(i, 'lower')
        if upper_block:
            upper_env = attach(upper, lower)
            upper_env.case_index = upper_case_index
            frozen_lower = parameter_hash(lower.policy)
            upper.last_audit = {}
            upper.learn(upper_block, reset_num_timesteps=False,
                        callback=Capture(directory/'updates.jsonl', 'upper'))
            assert parameter_hash(lower.policy) == frozen_lower
            upper_case_index = upper_env.case_index
            record(i, 'upper')
            upper_env.close()
    assert parameter_hash(lower.policy.mlp_extractor.encoder) == frozen_e
    assert parameter_hash(lower.policy.mlp_extractor.predictor) == frozen_p
    if args.phase == 'screen':
        assert parameter_hash(upper.policy) == initial_upper
    summary.update(status='complete_budget', elapsed_s=time.monotonic()-started,
        training_budget_native=lower.num_timesteps+5*(upper.num_timesteps-upper_start),
        final_lower_audit=lower.last_audit)
    if args.phase != 'screen':
        summary['test'] = evaluate(upper, lower, 'test')
    write(directory/'summary.json', summary)
    save_pair(upper, lower, directory/'last')
    loader = load_precise_pair if name in ('warm_precise', 'narrow_precise') else load_study_pair
    a, b, c = loader(directory/'last')
    reference = summary.get('test', summary['history'][-1]['results']['validation'])
    replay = evaluate(a, b, 'test' if 'test' in summary else 'validation')
    assert replay == reference
    summary['reload_exact'] = True
    write(directory/'summary.json', summary)
    c.close(); env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/vertical_adaptation_study'))
    p.add_argument('--parent', type=Path, default=Path('runs/calm_staged_upper/position_focused_lr/best.zip'))
    p.add_argument('--phase', choices=('prepare', 'screen', 'alternate'), default='screen')
    p.add_argument('--series')
    p.add_argument('--recipes', nargs='+', default=list(RECIPES))
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--lower-block', type=int, default=5120)
    p.add_argument('--upper-block', type=int, default=2048)
    p.add_argument('--short', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    data = dict(np.load(args.root/'dataset.npz'))
    prepare(args, data)
    if args.phase != 'prepare':
        for name in args.recipes:
            train(args, name, data)


if __name__ == '__main__':
    main()
