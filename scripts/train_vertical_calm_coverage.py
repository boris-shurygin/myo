"""Matched full PPO: historical coverage versus broader references and D units."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback, SCALES
from myo.vertical_calm_timing import TimedCalmEnv
from myo.vertical_calm_quality import RewardQualityFailure, reward_metrics
from myo.vertical_calm_coverage import (CoverageSettings, transfer_coverage, save_coverage,
    load_coverage, coverage_contract, validation_tasks)
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_quality import load_quality, sampled_diagnostics
from audit_vertical_calm_quality import audit_known_holds


def evaluate(model, *, deterministic=False):
    """New task parameters, sampled commands; both phase and phase-free diagnostics."""
    rng = torch.get_rng_state()
    mode = model.policy.training
    cases = []
    try:
        for i, task in enumerate(validation_tasks()):
            torch.manual_seed(76000+i)
            env = TimedCalmEnv(0, 'validation')
            env.reward_evaluator = model.style_reward
            obs, _ = env.reset(seed=76000+i, options={'tracking': True, 'task': asdict(task)})
            rows, histories, references = [], [], []
            failed = False
            for _ in range(300):
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, _, failure, done, info = env.step(action)
                q, v = task.reference(env.physical.time)
                rows.append([env.physical.time, env.physical.position, env.physical.velocity, q, v])
                histories.append(info['amp_history']); references.append(info['amp_reference'])
                if failure or done:
                    failed = bool(failure); break
            a = np.array(rows)
            selected = a[:, 0] >= 1.-1e-9
            if not selected.any():
                selected = np.ones(len(a), dtype=bool)
            error = a[:, 1]-a[:, 3]; velocity_error = a[:, 2]-a[:, 4]
            tolerance = (abs(error) <= .005) & (abs(velocity_error) <= .03)
            h, r = torch.tensor(np.array(histories)[selected]), torch.tensor(np.array(references)[selected])
            distances = []
            with torch.no_grad():
                for start in range(0, len(h), 256):
                    native = F.interpolate(r[start:start+256].reshape(-1, 21, 2).transpose(1, 2),
                                           size=101, mode='linear', align_corners=True)
                    windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
                    delta = (windows-h[start:start+256].reshape(-1, 1, 10, 2))*torch.tensor(SCALES/[.005, .03])
                    distances.extend(delta.square().mean((-1, -2)).min(-1).values.sqrt().tolist())
            compatibility = float(np.mean(np.array(distances) <= 1.))
            excursion = float(np.ptp(a[selected, 1]))
            desired_excursion = float(np.ptp(a[selected, 3]))
            moving = a[selected, 2]
            signs = np.sign(moving[abs(moving) > .005])
            reversals = int(np.sum(np.diff(signs) != 0)) if len(signs) else 0
            coverage = task.family == 'hold' or excursion >= .75*desired_excursion
            if task.family not in ('hold', 'reach'):
                coverage = coverage and reversals >= 1
            cases.append(dict(task=task.name, family=task.family, failed=failed,
                passed=bool(not failed and tolerance[selected].mean() >= .9),
                phase_free_passed=bool(not failed and compatibility >= .9 and coverage),
                compatibility=compatibility, reversals=reversals,
                excursion_mm=excursion*1000, desired_excursion_mm=desired_excursion*1000,
                rmse_mm=float(np.sqrt(np.mean(error[selected]**2))*1000),
                velocity_rmse_mm_s=float(np.sqrt(np.mean(velocity_error[selected]**2))*1000)))
            env.close()
        return dict(passed=sum(c['passed'] for c in cases), phase_free_passed=sum(c['phase_free_passed'] for c in cases),
            total=len(cases), failures=sum(c['failed'] for c in cases),
            mean_rmse_mm=float(np.mean([c['rmse_mm'] for c in cases])),
            mean_compatibility=float(np.mean([c['compatibility'] for c in cases])), cases=cases,
            execution='mean' if deterministic else 'sampled',
            note='development: new whole trajectory parameters; phase-free adds range and cycle reversal checks')
    finally:
        torch.set_rng_state(rng)
        model.policy.set_training_mode(mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, default=Path('runs/calm_quality/joint_32k/last.zip'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--mode', choices=('control', 'coverage'), default='coverage')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=32768)
    p.add_argument('--max-d-updates', type=int)
    p.add_argument('--learning-rate', type=float, help='Explicit additional LR experiment; resume default preserves')
    p.add_argument('--fit-only', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps <= 0 or args.steps % 1024:
        p.error('Use complete 1024-transition PPO rollouts')
    torch.set_num_threads(1)
    d_budget_transfer = None
    if args.resume:
        model, env, parent = load_coverage(args.resume, resume=True)
        if model.coverage_settings.expanded != (args.mode == 'coverage'):
            raise ValueError('Mode does not match the saved data/normalization contract')
        if args.max_d_updates is not None and args.max_d_updates != model.coverage_settings.maximum_d_updates:
            previous = model.coverage_settings
            if args.max_d_updates < max(previous.minimum_d_updates, previous.bootstrap_updates):
                p.error('D cap must cover the required minimum updates')
            model.coverage_settings = replace(previous, maximum_d_updates=args.max_d_updates)
            env.coverage_settings = model.coverage_settings
            d_budget_transfer = dict(previous=asdict(previous), new=asdict(model.coverage_settings),
                                     unchanged_weights_optimizer_statistics_physics=True)
    else:
        model, old, parent = load_quality(args.parent, resume=True)
        policy = parameter_hash(model.policy)
        full = args.mode == 'coverage'
        settings = CoverageSettings(expanded=full, normalize_discriminator=full,
                                    maximum_d_updates=args.max_d_updates or 4096)
        env = transfer_coverage(model, old, settings)
        assert parameter_hash(model.policy) == policy
    learning_rate_transfer = None
    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            p.error('Learning rate must be positive')
        previous = model.learning_rate
        rate = float(args.learning_rate)
        model.learning_rate = rate
        model.lr_schedule = lambda _: rate
        for group in model.policy.optimizer.param_groups:
            group['lr'] = rate
        learning_rate_transfer = dict(previous=previous, new=rate)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    summary = dict(status='running', mode=args.mode, parent_sha256=parent['checkpoint_sha256'],
        initial_steps=model.num_timesteps, maximum_additional_steps=args.steps, seed=model.seed,
        coverage=coverage_contract(model), initial_learning_rate=model.learning_rate,
        learning_rate_transfer=learning_rate_transfer,
        d_budget_transfer=d_budget_transfer,
        torch_threads=torch.get_num_threads(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        nice=os.getpriority(os.PRIO_PROCESS, 0), final_test_opened=False,
        discriminator_adam='fresh for both arms on initial transfer; exact optimizer on resume', history=[])
    summary['initial_validation'] = evaluate(model)
    before = parameter_hash(model.policy)
    ready = reward_metrics(model, model._development_panel, model.reward_quality)
    if args.resume and ready['passed']:
        bootstrap = dict(passed=True, updates=0, after=ready, stop_reason='saved_quality_passed')
    else:
        bootstrap = model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    assert parameter_hash(model.policy) == before
    summary['bootstrap'] = bootstrap
    save_coverage(model, env, args.output/'initial.zip')
    save_coverage(model, env, args.output/'best.zip')
    best = (summary['initial_validation']['phase_free_passed'], -summary['initial_validation']['mean_rmse_mm'])
    write_json(args.output/'summary.json', summary)
    print(json.dumps(dict(bootstrap=bootstrap, initial_validation=summary['initial_validation'])), flush=True)
    stop = 'fit_only' if args.fit_only else 'step_budget'
    if not bootstrap['passed']:
        stop = 'bootstrap_quality_failure'
    elif not args.fit_only:
        for i in range(args.steps//1024):
            try:
                model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
            except RewardQualityFailure:
                stop = 'discriminator_quality_failure'
            assert parameter_hash(model.policy.mlp_extractor.predictor) == fixed
            row = dict(steps=model.num_timesteps, ppo=model.last_audit, quality=model.last_quality)
            if (i+1) % 16 == 0 or stop != 'step_budget':
                row['validation'] = evaluate(model)
                score = (row['validation']['phase_free_passed'], -row['validation']['mean_rmse_mm'])
                if score > best:
                    best = score; save_coverage(model, env, args.output/'best.zip')
            summary['history'].append(row)
            summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
            save_coverage(model, env, args.output/'last.zip')
            write_json(args.output/'summary.json', summary)
            q = row['quality']['after']
            print(json.dumps(dict(steps=model.num_timesteps, d_updates=row['quality']['updates'],
                d_passed=row['quality']['passed'], real=q['real_accuracy'], wrong=q['wrong_accuracy'],
                accepted=model.last_audit['accepted_steps'], reward=model.last_audit['reward_mean'],
                validation=row.get('validation'))), flush=True)
            if stop != 'step_budget':
                break
    summary['validation'] = evaluate(model)
    final_score = (summary['validation']['phase_free_passed'], -summary['validation']['mean_rmse_mm'])
    if final_score > best:
        best = final_score
        save_coverage(model, env, args.output/'best.zip')
    summary['best_selection_score'] = list(best)
    summary['legacy_validation'] = sampled_diagnostics(model)
    summary['known_holds'] = audit_known_holds(model)
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started,
                   frozen_predictor_unchanged=parameter_hash(model.policy.mlp_extractor.predictor) == fixed)
    save_coverage(model, env, args.output/'last.zip')
    write_json(args.output/'summary.json', summary)
    print(json.dumps(dict(stop_reason=stop, trained_steps=model.num_timesteps, elapsed_s=summary['elapsed_s'],
                         validation=summary['validation'])), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
