"""Full adversarial PPO ablation: reference-aligned starts and Beta variance."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_coverage import load_coverage
from myo.vertical_calm_quality import RewardQualityFailure, reward_metrics
from myo.vertical_calm_exploration import (ExplorationSettings, transfer_exploration,
    save_exploration, load_exploration, exploration_contract)
from myo.vertical_calm_gate import (calibrated_metrics, transfer_gate, save_gate, load_gate, gate_contract)
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_coverage import evaluate
from probe_calm_exploration import collect


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, default=Path('runs/calm_coverage/coverage_32k/initial.zip'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--aligned-reset', action='store_true')
    p.add_argument('--concentration', type=float, default=1.)
    p.add_argument('--learning-rate', type=float, default=3e-5)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=8192)
    p.add_argument('--max-d-updates', type=int, default=8192)
    p.add_argument('--calibrated-gate', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps <= 0 or args.steps % 1024 or args.learning_rate <= 0:
        p.error('Use positive LR and complete 1024-transition rollouts')
    torch.set_num_threads(1)
    settings = ExplorationSettings(args.aligned_reset, args.concentration)
    save_checkpoint = save_gate if args.calibrated_gate else save_exploration
    if args.resume:
        loader = load_gate if args.calibrated_gate else load_exploration
        model, env, parent = loader(args.resume, resume=True)
        if model.exploration_settings != settings:
            p.error('Explicit settings must match saved exploration contract')
        if model.coverage_settings.maximum_d_updates != args.max_d_updates:
            p.error('D cap must match saved contract on resume')
    elif args.calibrated_gate and json.loads(Path(str(args.parent)+'.metadata.json').read_text())[
            'contract']['environment']['schema'] == 'myo.vertical_calm_exploration.v1':
        model, old, parent = load_exploration(args.parent, resume=True)
        if model.exploration_settings != settings or model.coverage_settings.maximum_d_updates != args.max_d_updates:
            p.error('Gate-only transfer must preserve exploration settings and D cap')
        before = parameter_hash(model.policy), parameter_hash(model.discriminator)
        env = transfer_gate(model, old)
        assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    else:
        model, old, parent = load_coverage(args.parent, resume=True)
        if args.max_d_updates < model.coverage_settings.bootstrap_updates:
            p.error('D cap must cover the bootstrap minimum')
        model.coverage_settings = replace(model.coverage_settings, maximum_d_updates=args.max_d_updates)
        before = parameter_hash(model.policy), parameter_hash(model.discriminator)
        env = transfer_exploration(model, old, settings)
        if args.calibrated_gate:
            env = transfer_gate(model, env)
        assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    model.learning_rate = args.learning_rate
    model.lr_schedule = lambda _: args.learning_rate
    for group in model.policy.optimizer.param_groups:
        group['lr'] = args.learning_rate
    args.output.mkdir(parents=True)
    started = time.monotonic()
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    summary = dict(status='running', parent_sha256=parent['checkpoint_sha256'],
        initial_steps=model.num_timesteps, maximum_additional_steps=args.steps, seed=model.seed,
        protocol=exploration_contract(model), learning_rate=args.learning_rate,
        calibrated_gate=gate_contract() if args.calibrated_gate else None,
        torch_threads=torch.get_num_threads(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        nice=os.getpriority(os.PRIO_PROCESS, 0), final_test_opened=False,
        initial_policy_sha256=parameter_hash(model.policy), history=[])
    ready = (calibrated_metrics(model) if args.calibrated_gate else
             reward_metrics(model, model._development_panel, model.reward_quality))
    bootstrap = dict(passed=True, updates=0, after=ready)
    if not ready['passed']:
        bootstrap = model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    summary['bootstrap'] = bootstrap
    save_checkpoint(model, env, args.output/'initial.zip')
    write_json(args.output/'summary.json', summary)
    stop = 'step_budget' if bootstrap['passed'] else 'bootstrap_quality_failure'
    if bootstrap['passed']:
        for _ in range(args.steps//1024):
            try:
                model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
            except RewardQualityFailure:
                stop = 'discriminator_quality_failure'
            assert parameter_hash(model.policy.mlp_extractor.predictor) == fixed
            row = dict(steps=model.num_timesteps, ppo=model.last_audit, quality=model.last_quality)
            summary['history'].append(row)
            summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
            save_checkpoint(model, env, args.output/'last.zip')
            write_json(args.output/'summary.json', summary)
            q = row['quality']['after']
            print(json.dumps(dict(steps=model.num_timesteps, d_updates=row['quality']['updates'],
                d_passed=row['quality']['passed'], real=q['real_accuracy'], wrong=q['wrong_accuracy'],
                accepted=model.last_audit['accepted_steps'], reward=model.last_audit['reward_mean'],
                action_std=model.last_audit['action_std'],
                code_drift=model.last_audit['encoder_code_drift_mean'])), flush=True)
            if stop != 'step_budget':
                break
    # Save before read-only diagnostics: those must not change resume RNG/state.
    save_checkpoint(model, env, args.output/'last.zip')
    summary['sampled_validation'] = evaluate(model)
    summary['mean_validation'] = evaluate(model, deterministic=True)
    rng = torch.get_rng_state()
    mode = model.policy.training
    summary['fresh_native'] = collect(model, settings, 4)
    torch.set_rng_state(rng); model.policy.set_training_mode(mode)
    model.bind(env)
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started,
                   frozen_predictor_unchanged=parameter_hash(model.policy.mlp_extractor.predictor) == fixed)
    write_json(args.output/'summary.json', summary)
    print(json.dumps(dict(stop_reason=stop, trained_steps=model.num_timesteps,
        elapsed_s=summary['elapsed_s'], sampled=summary['sampled_validation'],
        mean=summary['mean_validation'], fresh=summary['fresh_native'])), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
