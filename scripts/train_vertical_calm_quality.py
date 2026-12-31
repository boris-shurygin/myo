"""Train only while the conditional discriminator passes development checks."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from myo.body_predictor import load_predictor
from myo.pretrained_vertical import predictor_identity
from myo.train_vertical_calm import load_training_calm, save_training_calm
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback, make_calm
from myo.vertical_calm_timing import TimedCalmEnv
from myo.vertical_calm_quality import (RewardQuality, RewardQualityFailure, enable_quality,
                                      quality_contract, quality_bank, reward_metrics)
from myo.vertical_motion_ppo import parameter_hash


def save_quality(model, env, path):
    # CalmEnv inherits an unstarted Motion placeholder carrying `stage`, while
    # its restore expects Task. Canonicalize only this pre-first-rollout case.
    from myo.vertical_motion import Motion
    from myo.vertical_hierarchy import Task
    if model.num_timesteps == 0 and env.done and isinstance(env.motion, Motion):
        placeholder = asdict(env.motion)
        placeholder.pop('stage')
        env.motion = Task(**placeholder)
    save_training_calm(model, env, path)
    meta_path = Path(str(path) + '.metadata.json')
    meta = json.loads(meta_path.read_text())
    meta['reward_quality_contract'] = quality_contract(model.reward_quality)
    write_json(meta_path, meta)


def load_quality(path, *, resume=False):
    model, env, meta = load_training_calm(path, resume=resume, allow_quality_resume=True)
    if 'reward_quality_contract' not in meta:
        raise ValueError('Not a quality-gated checkpoint')
    enable_quality(model)
    if meta['reward_quality_contract'] != quality_contract(model.reward_quality):
        raise ValueError('Discriminator quality contract changed')
    return model, env, meta


def sampled_diagnostics(model, stage=0):
    """Native sampled lower execution; aligned tracking is only a diagnostic."""
    from dataclasses import asdict
    from myo.vertical_calm import catalog
    rng = torch.get_rng_state()
    cases = []
    try:
        for i, task in enumerate(catalog('validation', stage)):
            torch.manual_seed(10000 + i)
            env = TimedCalmEnv(stage, 'validation')
            env.reward_evaluator = model.style_reward
            obs, _ = env.reset(seed=10000+i, options={'tracking': True, 'task': asdict(task)})
            rows = []; failed = False
            for _ in range(300):
                action, _ = model.predict(obs, deterministic=False)
                obs, _, failure, truncated, _ = env.step(action)
                target, velocity = task.reference(env.physical.time)
                rows.append((env.physical.position-target, env.physical.velocity-velocity))
                if failure or truncated:
                    failed = bool(failure); break
            data = np.asarray(rows)
            valid = data[50:] if len(data) > 50 else data
            good = (abs(valid[:, 0]) <= .005) & (abs(valid[:, 1]) <= .03)
            cases.append({'task': task.name, 'family': task.family, 'failed': failed,
                          'passed': bool(not failed and good.mean() >= .9),
                          'rmse_mm': float(np.sqrt(np.mean(valid[:, 0]**2))*1000),
                          'velocity_rmse_mm_s': float(np.sqrt(np.mean(valid[:, 1]**2))*1000)})
            env.close()
    finally:
        torch.set_rng_state(rng)
    return {'passed': sum(c['passed'] for c in cases), 'total': len(cases),
            'failures': sum(c['failed'] for c in cases),
            'mean_rmse_mm': float(np.mean([c['rmse_mm'] for c in cases])), 'cases': cases,
            'meaning': 'sampled native execution, fixed validation noise, phase-aligned diagnostic; no goal-test'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    p.add_argument('--steps', type=int, default=32768)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-d-updates', type=int, default=8192)
    p.add_argument('--r1', type=float, help='Explicit R1 setting/transfer; fresh default5')
    p.add_argument('--plateau-checks', type=int, help='Development patience, fresh default256 checks; resume preserves')
    p.add_argument('--consecutive-passes', type=int, help='Required successful checks; fresh default1, resume preserves')
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--fit-only', action='store_true')
    p.add_argument('--freeze-encoder', action='store_true', help='Diagnostic: keep the accepted code representation fixed')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.steps < 0 or args.steps % 1024 or args.max_d_updates < 32 or
            (args.plateau_checks is not None and args.plateau_checks < 1) or
            (args.consecutive_passes is not None and args.consecutive_passes < 1) or
            (args.r1 is not None and args.r1 < 0)):
        p.error('Complete PPO rollouts and at least32 D updates required')
    torch.set_num_threads(1)
    quality = RewardQuality(maximum_updates=args.max_d_updates, r1=args.r1 if args.r1 is not None else 5.,
                            plateau_checks=args.plateau_checks if args.plateau_checks is not None else 256,
                            consecutive_passes=args.consecutive_passes if args.consecutive_passes is not None else 1)
    parent = None
    if args.resume:
        model, env, parent = load_quality(args.resume, resume=True)
        previous = model.reward_quality
        if args.plateau_checks is not None or args.r1 is not None or args.consecutive_passes is not None:
            model.reward_quality = replace(previous,
                plateau_checks=args.plateau_checks if args.plateau_checks is not None else previous.plateau_checks,
                r1=args.r1 if args.r1 is not None else previous.r1,
                consecutive_passes=args.consecutive_passes if args.consecutive_passes is not None else previous.consecutive_passes)
            model.quality_setting_transfer = {'parent': asdict(previous), 'new': asdict(model.reward_quality)}
        quality = replace(quality, plateau_checks=model.reward_quality.plateau_checks, r1=model.reward_quality.r1,
                          consecutive_passes=model.reward_quality.consecutive_passes)
        if model.reward_quality != quality:
            p.error('Resume must preserve the stored quality settings')
    else:
        body, _, metadata = load_predictor(args.predictor)
        env = TimedCalmEnv(hold_steps=(50, 150))
        model = make_calm(env, body, predictor_identity(metadata), seed=args.seed,
                          learning_rate=args.learning_rate)
        enable_quality(model, quality)
        if args.plateau_checks is not None:
            quality = replace(quality, plateau_checks=args.plateau_checks)
            model.reward_quality = quality
    if args.freeze_encoder:
        model.encoder_frozen = True
        model.policy.mlp_extractor.encoder.requires_grad_(False)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    summary = {'status': 'running', 'method': 'pure adversarial lower PPO, quality-gated D',
               'seed': model.seed, 'initial_steps': model.num_timesteps,
               'maximum_additional_steps': args.steps, 'quality_contract': quality_contract(quality),
               'initial_learning_rate': model.learning_rate, 'fit_only': args.fit_only,
               'parent_sha256': parent['checkpoint_sha256'] if parent else None,
               'torch_threads': torch.get_num_threads(), 'cpu_affinity': sorted(os.sched_getaffinity(0)),
               'nice': os.getpriority(os.PRIO_PROCESS, 0), 'test_opened': False, 'history': []}
    summary['encoder_frozen'] = getattr(model, 'encoder_frozen', False)
    summary['quality_setting_transfer'] = getattr(model, 'quality_setting_transfer', None)
    write_json(args.output/'summary.json', summary)
    frozen = parameter_hash(model.policy.mlp_extractor.predictor)
    policy = parameter_hash(model.policy)
    ready = reward_metrics(model, quality_bank(model.calm_stage, 'validation', quality), quality)
    if ready['passed'] and quality.consecutive_passes == 1:
        bootstrap = {'passed': True, 'stop_reason': 'already_acceptable', 'updates': 0,
                     'selected_updates': 0, 'before': ready, 'after': ready,
                     'trace': [{'updates': 0, 'development': ready}], 'elapsed_s': 0.}
    else:
        bootstrap = model.fit_discriminator()
    model.quality_history.append(bootstrap)
    summary['bootstrap'] = bootstrap
    assert parameter_hash(model.policy) == policy
    write_json(args.output/'summary.json', summary)
    save_quality(model, env, args.output/'initial.zip')
    stop = 'fit_only' if args.fit_only else 'step_budget'
    if not bootstrap['passed']:
        stop = 'bootstrap_' + bootstrap['stop_reason']
    elif not args.fit_only:
        for _ in range(args.steps//1024):
            try:
                model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
            except RewardQualityFailure as error:
                stop = 'discriminator_' + str(error)
                summary['history'].append({'steps': model.num_timesteps, 'quality': model.last_quality,
                                           'ppo': model.last_audit})
                break
            assert parameter_hash(model.policy.mlp_extractor.predictor) == frozen
            row = {'steps': model.num_timesteps, 'quality': model.last_quality, 'ppo': model.last_audit}
            if model.num_timesteps % 8192 == 0:
                row['sampled_validation'] = sampled_diagnostics(model)
            summary['history'].append(row)
            summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
            write_json(args.output/'summary.json', summary)
            save_quality(model, env, args.output/'last.zip')
            m = model.last_quality['after']
            print(f"steps={model.num_timesteps} D_updates={model.last_quality['updates']} "
                  f"real={m['real_accuracy']:.3f} wrong={m['wrong_accuracy']:.3f} "
                  f"rank={m['ranking_accuracy']:.3f}", flush=True)
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started)
    summary['final_development'] = reward_metrics(model, quality_bank(0, 'validation', quality), quality)
    if model.num_timesteps:
        summary['sampled_validation'] = sampled_diagnostics(model)
    save_quality(model, env, args.output/'last.zip')
    write_json(args.output/'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('stop_reason', 'trained_steps', 'elapsed_s', 'final_development')}), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
