"""Matched raw/normalized-value continuation; unchanged native CALM curriculum."""
import argparse
import json
from pathlib import Path
import time

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_curriculum import load_curriculum
from myo.vertical_calm_value import ValueSettings, transfer_value, save_value, load_value, value_contract
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_gate import calibrated_metrics
from myo.vertical_calm_direction import direction_metrics
from myo.vertical_motion_ppo import parameter_hash
from train_calm_history import diagnostics
from train_calm_curriculum import stage_rank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, default=Path('runs/calm_curriculum/stage1_32k/initial.zip'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--mode', choices=['raw', 'normalized'], required=True)
    p.add_argument('--steps', type=int, default=32768)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps <= 0 or args.steps % 1024:
        p.error('Use complete 1024-transition rollouts')
    torch.set_num_threads(1)
    settings = ValueSettings(args.mode == 'normalized')
    if args.resume:
        model, env, parent = load_value(args.resume, resume=True)
        if model.value_settings != settings:
            p.error('Mode must match resume checkpoint')
    else:
        model, old, parent = load_curriculum(args.parent, resume=True)
        env = transfer_value(model, old, settings)
    args.output.mkdir(parents=True)
    started = time.monotonic(); fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    quality = calibrated_metrics(model); direction = direction_metrics(model)
    bootstrap = dict(passed=quality['passed'] and direction['passed'], updates=0,
                     after=quality, direction=direction, stop_reason='saved_quality')
    if not bootstrap['passed']:
        bootstrap = model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    initial = diagnostics(model); best = stage_rank(initial)
    summary = dict(status='running', mode=args.mode, parent_sha256=parent['checkpoint_sha256'],
        value_training=value_contract(settings), initial_steps=model.num_timesteps,
        requested_steps=args.steps, bootstrap=bootstrap, initial_validation=initial,
        history=[], final_test_opened=False,
        selection='minimum train/dev moving fraction, overall fraction, then compatibility/range')
    save_value(model, env, args.output/'initial.zip'); save_value(model, env, args.output/'best.zip')
    write_json(args.output/'summary.json', summary)
    print(dict(mode=args.mode, bootstrap=bootstrap['passed'], updates=bootstrap['updates'],
               initial={s:(v['passed'], v['moving_passed']) for s,v in initial.items()}), flush=True)
    stop = 'step_budget' if bootstrap['passed'] else 'bootstrap_quality_failure'
    if bootstrap['passed']:
        for i in range(args.steps//1024):
            try:
                model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
            except RewardQualityFailure:
                stop = 'discriminator_quality_failure'
            assert fixed == parameter_hash(model.policy.mlp_extractor.predictor)
            row = dict(steps=model.num_timesteps, ppo=model.last_audit, quality=model.last_quality)
            if (i+1)%8 == 0 or i == args.steps//1024-1 or stop != 'step_budget':
                row['validation'] = diagnostics(model)
                candidate = stage_rank(row['validation'])
                if candidate > best:
                    best = candidate; save_value(model, env, args.output/'best.zip')
            summary['history'].append(row)
            summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
            save_value(model, env, args.output/'last.zip'); write_json(args.output/'summary.json', summary)
            print(dict(steps=model.num_timesteps, accepted=model.last_audit['accepted_steps'],
                raw_mse=model.last_audit['value_raw_mse'],
                actor_grad=model.last_audit['gradient_actor_norm_mean'],
                critic_grad=model.last_audit['gradient_critic_norm_mean'],
                validation={s:(v['passed'], v['moving_passed']) for s,v in row.get('validation',{}).items()}), flush=True)
            if stop != 'step_budget':
                break
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps,
        best_selection_score=list(best), predictor_unchanged=True, elapsed_s=time.monotonic()-started)
    save_value(model, env, args.output/'last.zip'); write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    main()
