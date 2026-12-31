"""Matched continuation with moving versus frozen E/D, periodic motor diagnostics."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_gate import load_gate
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_stationary import (StationarySettings, transfer_stationary,
    save_stationary, load_stationary, stationary_contract)
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_coverage import evaluate


def evaluate_both(model):
    return dict(mean=evaluate(model, deterministic=True), sampled=evaluate(model))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, default=Path('runs/calm_exploration/calibrated_gate_32k/last.zip'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--motion-sampling', action='store_true')
    p.add_argument('--learning-rate', type=float, default=1.5e-5)
    p.add_argument('--r1', type=float, help='Explicit D gradient penalty experiment; parent coordinates retained')
    p.add_argument('--concentration', type=float, help='Explicit Beta variance experiment; mean command preserved')
    p.add_argument('--steps', type=int, default=32768)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps <= 0 or args.steps % 1024:
        p.error('Use complete 1024-transition rollouts')
    torch.set_num_threads(1)
    settings = StationarySettings(args.freeze)
    save_checkpoint = save_stationary
    if args.motion_sampling:
        if args.freeze:
            p.error('Motion sampling uses joint training')
        from myo.vertical_calm_motion_sampling import (transfer_motion_sampling,
            load_motion_sampling, save_motion_sampling)
        save_checkpoint = save_motion_sampling
    if args.resume:
        loader = load_motion_sampling if args.motion_sampling else load_stationary
        model, env, parent = loader(args.resume, resume=True)
        if model.stationary_settings != settings:
            p.error('Settings must match resume contract')
    else:
        model, old, parent = load_gate(args.parent, resume=True)
        env = (transfer_motion_sampling(model, old) if args.motion_sampling
               else transfer_stationary(model, old, settings))
    if args.r1 is not None:
        if args.r1 < 0:
            p.error('R1 must be nonnegative')
        model.coverage_settings = replace(model.coverage_settings, r1=args.r1)
        env.coverage_settings = model.coverage_settings
    if args.concentration is not None:
        model.exploration_settings = replace(model.exploration_settings,
                                             concentration_multiplier=args.concentration)
        env.exploration = model.exploration_settings
        model.install_exploration()
    model.learning_rate = args.learning_rate
    model.lr_schedule = lambda _: args.learning_rate
    for group in model.policy.optimizer.param_groups:
        group['lr'] = args.learning_rate
    args.output.mkdir(parents=True)
    started = time.monotonic()
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    initial = evaluate_both(model)
    best = (initial['mean']['phase_free_passed'], -initial['mean']['mean_rmse_mm'])
    summary = dict(status='running', parent_sha256=parent['checkpoint_sha256'],
        initial_steps=model.num_timesteps, requested_steps=args.steps,
        settings=stationary_contract(settings), initial_validation=initial, history=[],
        initial_lr=args.learning_rate, threads=torch.get_num_threads(),
        discriminator_r1=model.coverage_settings.r1,
        concentration_multiplier=model.exploration_settings.concentration_multiplier,
        cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0),
        final_test_opened=False)
    save_checkpoint(model, env, args.output/'initial.zip')
    save_checkpoint(model, env, args.output/'best.zip')
    write_json(args.output/'summary.json', summary)
    print(json.dumps(dict(initial=initial)), flush=True)
    stop = 'step_budget'
    for i in range(args.steps//1024):
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            stop = 'discriminator_quality_failure'
        assert fixed == parameter_hash(model.policy.mlp_extractor.predictor)
        row = dict(steps=model.num_timesteps, learning_rate=float(model.learning_rate),
                   ppo=model.last_audit, quality=model.last_quality)
        if (i+1) % 8 == 0 or i == args.steps//1024-1 or stop != 'step_budget':
            row['validation'] = evaluate_both(model)
            score = (row['validation']['mean']['phase_free_passed'],
                     -row['validation']['mean']['mean_rmse_mm'])
            if score > best:
                best = score
                save_checkpoint(model, env, args.output/'best.zip')
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
        save_checkpoint(model, env, args.output/'last.zip')
        write_json(args.output/'summary.json', summary)
        print(json.dumps(dict(steps=model.num_timesteps, accepted=model.last_audit['accepted_steps'],
                              reward=model.last_audit['reward_mean'], validation=row.get('validation'))), flush=True)
        if stop != 'step_budget':
            break
    summary.update(status='complete', stop_reason=stop, elapsed_s=time.monotonic()-started,
                   best_selection_score=list(best), predictor_unchanged=True)
    write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    main()
