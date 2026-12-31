"""Joint ordinary/fast lower repertoire with the original phase-free skill gate."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from evaluate_calm_lower_clips import evaluate_clips
from myo.body_predictor import load_predictor
from myo.calm_training_protocol import Progress
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback, make_calm
from myo.vertical_calm_timing import TimedCalmEnv
from myo.vertical_calm_quality import RewardQuality, RewardQualityFailure, enable_quality
from myo.vertical_calm_coverage import CoverageSettings, transfer_coverage
from myo.vertical_calm_exploration import ExplorationSettings, transfer_exploration
from myo.vertical_calm_gate import transfer_gate
from myo.vertical_calm_curriculum import transfer_curriculum
from myo.vertical_calm_value import ValueSettings, transfer_value
from myo.vertical_calm_tempo import tempo_bank, transfer_tempo, load_tempo, save_tempo
from myo.vertical_motion_ppo import parameter_hash


def fresh(predictor, identity, *, seed=0, learning_rate=3e-5):
    env = TimedCalmEnv()
    model = make_calm(env, predictor, identity, seed=seed, learning_rate=learning_rate)
    enable_quality(model, RewardQuality(maximum_updates=8192, plateau_checks=256,
                                       consecutive_passes=1))
    env.reset(seed=seed)
    env = transfer_coverage(model, env, CoverageSettings(maximum_d_updates=8192))
    env = transfer_exploration(model, env, ExplorationSettings(True, 729.))
    env = transfer_gate(model, env)
    env = transfer_curriculum(model, env, 0)
    env = transfer_value(model, env, ValueSettings(True))
    env = transfer_tempo(model, env)
    assert model.num_timesteps == 0 and not model.policy.optimizer.state
    assert not model.disc_optimizer.state and float(model.policy.value_net.count) == 0
    return model, env


def evaluate(model):
    result = {}
    for split in ('train', 'validation'):
        r, traces = evaluate_clips(model, split, bank=tempo_bank(0, split))
        for i, c in enumerate(r['cases']):
            c['passed'] = c['phase_free_passed']
            if c['moving_clip']:
                a = traces[f'{split}_True_{i}_0']
                task = c['task']; sign = np.sign(task['end_m']-task['start_m'])
                reached = sign*(a[:, 1]-task['start_m']) >= .9*abs(task['end_m']-task['start_m'])
                c['first_90_percent_s'] = float(a[reached, 0][0]) if reached.any() else None
                c['peak_directional_speed_mm_s'] = float(np.max(sign*a[:, 2])*1000)
                c['overshoot_mm'] = float(max(0., np.max(sign*(a[:, 1]-task['end_m'])))*1000)
        r['ordinary_passed'] = sum(c['passed'] for c in r['cases'][:7])
        r['fast_passed'] = sum(c['passed'] for c in r['cases'][7:])
        # Tempo contrast is diagnostic, never an extra success requirement.
        r['tempo_comparison'] = [dict(direction=direction,
            ordinary_peak_mm_s=r['cases'][ordinary]['peak_directional_speed_mm_s'],
            fast_peak_mm_s=r['cases'][fast]['peak_directional_speed_mm_s'],
            ordinary_t90_s=r['cases'][ordinary]['first_90_percent_s'],
            fast_t90_s=r['cases'][fast]['first_90_percent_s'])
            for direction, ordinary, fast in (('up', 3, 7), ('down', 5, 8))]
        result[split] = r
    return result


def rank(result):
    return (min(r['passed'] for r in result.values()),
            sum(r['passed'] for r in result.values()),
            -result['validation']['mean_position_rmse_mm'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--learning-rate', type=float, default=3e-5)
    p.add_argument('--max-steps', type=int, default=262144)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.max_steps <= 0 or args.max_steps % 8192:
        p.error('Use complete 8192-step evaluation blocks')
    args.output.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
    started = time.monotonic()
    if args.resume:
        model, env, parent = load_tempo(args.resume, resume=True)
        if not hasattr(model, 'tempo_joint_progress'):
            raise ValueError('Resume requires this joint training protocol')
        state = copy.deepcopy(model.tempo_joint_progress)
    else:
        predictor, _, identity = load_predictor(args.predictor)
        model, env = fresh(predictor, identity, seed=args.seed, learning_rate=args.learning_rate)
        parent = None
        state = dict(initialization='random E/actor/critic/D and fresh optimizers; frozen pretrained body predictor',
                     seed=args.seed, phase='normal', exploration_used=False, stage_start_steps=0)
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    evaluator = hashlib.sha256(Path(__file__).with_name('evaluate_calm_lower_clips.py').read_bytes()).hexdigest()
    if state.get('runner_sha256', runner) != runner or state.get('evaluator_sha256', evaluator) != evaluator:
        raise ValueError('Joint training/evaluation source mismatch')
    state.update(runner_sha256=runner, evaluator_sha256=evaluator)
    progress = Progress(**state['progress']) if 'progress' in state else Progress()
    initial_steps = model.num_timesteps
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    bootstrap = model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    initial = evaluate(model); progress.observe(initial, initial=True)
    state.setdefault('best_key', list(rank(initial))); state.setdefault('best_steps', model.num_timesteps)
    best = tuple(state['best_key'])
    summary = dict(status='running', initial_steps=initial_steps, initialization=state['initialization'],
        parent_sha256=parent['checkpoint_sha256'] if parent else None, seed=state['seed'],
        bootstrap=bootstrap, initial_validation=initial, history=[], final_test_opened=False,
        learning_rate=float(model.learning_rate), gamma=model.gamma, gae_lambda=model.gae_lambda,
        concentration=model.exploration_settings.concentration_multiplier,
        skill_gate='original phase-free compatibility>=90%; >=75% range; all9 train/dev twice',
        tempo_metrics='peak, first90 and overshoot are diagnostics only',
        runner_sha256=runner, evaluator_sha256=evaluator)

    def save(name):
        state['progress'] = progress.state(); model.tempo_joint_progress = copy.deepcopy(state)
        save_tempo(model, env, args.output/name)

    save('initial.zip')
    if args.resume:
        source = args.resume if state['best_steps'] == initial_steps else args.resume.parent/'best.zip'
        meta = json.loads(Path(str(source)+'.metadata.json').read_text())
        if (meta['trained_steps'] != state['best_steps'] or
                meta['checkpoint_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()):
            raise ValueError('Historical best identity mismatch')
        for suffix in ('', '.metadata.json'):
            shutil.copyfile(str(source)+suffix, str(args.output/'best.zip')+suffix)
    else:
        save('best.zip')
    stop = None if bootstrap['passed'] else 'bootstrap_quality_failure'
    print('bootstrap', bootstrap['passed'], 'initial', {s:r['passed'] for s,r in initial.items()}, flush=True)
    write_json(args.output/'summary.json', summary)
    blocks = 0
    while stop is None and model.num_timesteps-initial_steps < args.max_steps:
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            stop = 'discriminator_quality_failure'
        blocks += 1
        assert fixed == parameter_hash(model.policy.mlp_extractor.predictor)
        row = dict(steps=model.num_timesteps, ppo=model.last_audit, quality=model.last_quality, phase=state['phase'])
        if blocks % 8 == 0 or stop:
            result = evaluate(model); improved, _ = progress.observe(result)
            row['validation'] = result
            if rank(result) > best:
                best = rank(result); state.update(best_key=list(best), best_steps=model.num_timesteps)
                save('best.zip')
            if progress.ready_streak >= 2 and not stop:
                stop = 'ready_twice'; save('ready.zip')
            if not stop and state['phase'] == 'exploration_probe':
                if not improved:
                    stop = 'plateau_after_exploration_probe'
                else:
                    state['phase'] = 'expanded_exploration'; progress.stale = 0
            # A fresh network gets at least the old successful cumulative budget.
            if not stop and model.num_timesteps-state['stage_start_steps'] >= 196608 and progress.stale >= 4:
                if state['exploration_used']:
                    stop = 'train_development_plateau'
                else:
                    model.exploration_settings = replace(model.exploration_settings, concentration_multiplier=81.)
                    env.exploration = model.exploration_settings; model.install_exploration()
                    state.update(phase='exploration_probe', exploration_used=True); progress.stale = 0
            print('steps', model.num_timesteps,
                  {s:(r['ordinary_passed'],r['fast_passed']) for s,r in result.items()},
                  'stale', progress.stale, 'stop', stop, flush=True)
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
        save('last.zip'); write_json(args.output/'summary.json', summary)
    summary.update(status='complete', stop_reason=stop or 'step_cap', trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started, predictor_unchanged=True, progress=progress.state())
    save('last.zip'); write_json(args.output/'summary.json', summary); model.get_env().close()


if __name__ == '__main__':
    main()
