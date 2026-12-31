"""Matched native PPO continuation with a fixed E/D and tempered style reward."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_quality import quality_bank, reward_metrics
from myo.vertical_calm_reward import (RewardMapping, enable_reward_mapping, frozen_hashes,
                                      load_reward, reward_contract, save_reward, signal_metrics)
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_quality import load_quality, sampled_diagnostics
from audit_vertical_calm_quality import audit_known_holds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--temperature', type=float, default=20.)
    parser.add_argument('--steps', type=int, default=32768)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    mapping = RewardMapping(args.temperature)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps <= 0 or args.steps % 1024:
        raise ValueError('Use complete 1024-transition rollouts')
    torch.set_num_threads(1)
    if args.resume:
        model, env, meta = load_reward(args.parent, resume=True)
        if model.reward_mapping != mapping:
            raise ValueError('Cannot silently change reward mapping on resume')
    else:
        model, env, meta = load_quality(args.parent, resume=True)
        enable_reward_mapping(model, mapping)
    panel = quality_bank(env.stage, 'validation', model.reward_quality)
    calibration = reward_metrics(model, panel, model.reward_quality)
    if not calibration['passed']:
        raise ValueError('Parent discriminator failed its original calibration checks')
    initial_hashes = frozen_hashes(model)
    args.output.mkdir(parents=True)
    start = time.monotonic()
    summary = {'status': 'running', 'parent_sha256': meta['checkpoint_sha256'],
               'initial_policy_sha256': parameter_hash(model.policy),
               'initial_steps': model.num_timesteps, 'additional_steps': args.steps,
               'reward_contract': reward_contract(model), 'original_calibration': calibration,
               'calibration_note': 'Original T=1 margin is a D calibration diagnostic, not the new PPO reward',
               'ppo': {'learning_rate': model.learning_rate, 'gamma': model.gamma,
                       'gae_lambda': model.gae_lambda, 'n_epochs': model.n_epochs,
                       'entropy_coefficient': model.ent_coef, 'seed': model.seed},
               'torch_threads': torch.get_num_threads(), 'cpu_affinity': sorted(os.sched_getaffinity(0)),
               'nice': os.getpriority(os.PRIO_PROCESS, 0), 'test_opened': False, 'history': []}
    # Diagnostics restore Torch RNG; neither arm gets extra training examples.
    summary['initial_validation'] = sampled_diagnostics(model)
    save_reward(model, env, args.output/'initial.zip')
    write_json(args.output/'summary.json', summary)
    best = (summary['initial_validation']['passed'], -summary['initial_validation']['mean_rmse_mm'])
    save_reward(model, env, args.output/'best.zip')
    for _ in range(args.steps//1024):
        model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        if frozen_hashes(model) != initial_hashes:
            raise RuntimeError('A frozen network changed')
        # The buffer contains the exact received reward, including failure and
        # SB3 time-limit bootstrapping. No retrospective rewards are substituted.
        row = {'steps': model.num_timesteps, 'ppo': model.last_audit}
        if (model.num_timesteps-summary['initial_steps']) % 8192 == 0:
            row['sampled_validation'] = sampled_diagnostics(model)
            score = (row['sampled_validation']['passed'], -row['sampled_validation']['mean_rmse_mm'])
            if score > best:
                best = score
                save_reward(model, env, args.output/'best.zip')
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-start)
        save_reward(model, env, args.output/'last.zip')
        write_json(args.output/'summary.json', summary)
        print(json.dumps(row), flush=True)
    summary['sampled_validation'] = sampled_diagnostics(model)
    summary['known_code_holds'] = audit_known_holds(model)
    # Read the recent replay-free rollout through the same stationary mapping.
    # Callback resets the pending lists each rollout; train consumes them, so
    # obtain a separate read-only native panel, with RNG restored below.
    summary['native_signal'] = native_signal(model)
    summary['final_frozen_hashes'] = frozen_hashes(model)
    summary.update(status='complete', elapsed_s=time.monotonic()-start)
    save_reward(model, env, args.output/'last.zip')
    write_json(args.output/'summary.json', summary)
    print(json.dumps({'validation': summary['sampled_validation'],
                      'elapsed_s': summary['elapsed_s']}), flush=True)
    model.get_env().close()


def native_signal(model):
    from myo.vertical_calm_timing import TimedCalmEnv
    rng = torch.get_rng_state()
    histories, references = [], []
    failures = 0
    try:
        for seed in range(40000, 40013):
            torch.manual_seed(seed)
            env = TimedCalmEnv(0, 'validation')
            env.reward_evaluator = model.style_reward
            obs, _ = env.reset(seed=seed)
            for _ in range(300):
                action, _ = model.predict(obs, deterministic=False)
                obs, _, failed, truncated, info = env.step(action)
                histories.append(info['amp_history']); references.append(info['amp_reference'])
                if failed or truncated:
                    failures += int(failed); break
            env.close()
        result = signal_metrics(model, histories, references)
        result['failures'] = failures
        return result
    finally:
        torch.set_rng_state(rng)


if __name__ == '__main__':
    main()
