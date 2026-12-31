"""Fresh fifty-skill PPO with occupancy-matched windows and paired code priors, stopped by external train/dev progress."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import time

import torch

from myo.body_predictor import load_predictor
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_quality import RewardQualityFailure
from myo import vertical_calm_covered as expanded


def record(panel):
    result = {}
    for split, r in panel.items():
        result[split] = dict(passed=r['passed'], rmse=r['position_rmse_m'],
                            fractions=[c['compatibility'] for c in r['cases']],
                            families={k: v['passed'] for k, v in r['families'].items()})
    return result


def observe(state, panel):
    candidate = record(panel)
    if not state['records']:
        state['records'] = candidate
        return True
    improved = False
    for split, r in candidate.items():
        best = state['records'][split]
        if r['passed'] > best['passed']:
            best['passed'] = r['passed']; improved = True
        if r['rmse'] <= best['rmse']*.98:
            best['rmse'] = r['rmse']; improved = True
    state['stale'] = 0 if improved else state['stale']+1
    return improved


def set_phase(model, env, state, phase, lr, concentration):
    state.update(phase=phase, phase_start=model.num_timesteps, stale=0)
    env.phase = phase
    model.learning_rate = lr; model._setup_lr_schedule()
    model.concentration = concentration; model.install_exploration()


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.resume:
        model, env, _ = expanded.load(args.resume, resume=True)
        state = model.expanded_progress
        if state['runner_sha256'] != runner:
            raise ValueError('Runner changed; explicit migration required')
    else:
        predictor, _, identity = load_predictor(args.predictor)
        model, env = expanded.fresh(predictor, identity, args.seed)
        state = dict(phase='warm', phase_start=0, records={}, stale=0, confirmations=0,
                     runner_sha256=runner, best_key=None, best_steps=None, events=[])
        model.expanded_progress = state
    summary = dict(status='running', initial_steps=model.num_timesteps, seed=args.seed,
                   phases='warm32768 k1 LR3e-4; shape32768 k81 LR3e-5; canonical k729 LR1.5e-5; refine LR7.5e-6; probe k81',
                   plateau=dict(check_every=8192, canonical_minimum=131072, refine_minimum=65536,
                                patience=6, rmse_fraction=.02),
                   cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
                   reused='only frozen body predictor; fresh E, actor, critic, D, optimizers',
                   final_test_opened=False, state=state, history=[])
    summary['plateau'].update(mode='aggregate pass/RMSE only; compensated per-case gains do not reset plateau')
    if args.history_from:
        inherited = json.loads(args.history_from.read_text())
        summary['history'] = inherited['history']
        summary['inherited_history'] = str(args.history_from)
        summary['prior_elapsed_s'] = inherited['elapsed_s']
        started -= inherited['elapsed_s']
        for name in ('updates.jsonl', 'discriminator.jsonl'):
            if (args.history_from.parent/name).exists():
                shutil.copy2(args.history_from.parent/name, args.output/name)
        for name in ('best.zip', 'best.zip.metadata.json'):
            shutil.copy2(args.history_from.parent/name, args.output/name)

    def persist(name='last.zip'):
        expanded.save(model, env, args.output/name)
        summary.update(trained_steps=model.num_timesteps, value_count=int(model.policy.value_net.count),
                       elapsed_s=time.monotonic()-started, episode_counts=env.episode_counts.tolist())
        write_json(args.output/'summary.json', summary)

    def fit_until_quality():
        total = 0
        while True:
            result = model.fit_discriminator()
            total += result['updates']; model.last_quality = result
            with (args.output/'discriminator.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(steps=model.num_timesteps, phase=state['phase'], **result))+'\n')
            if result['passed'] or result['stop_reason'] == 'development_plateau':
                return result, total
            persist()

    initial, _ = fit_until_quality(); summary['bootstrap'] = initial
    persist('initial.zip')
    stop = None if initial['passed'] else 'discriminator_development_plateau'
    while stop is None:
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            failed = model.last_quality
            with (args.output/'discriminator.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(steps=model.num_timesteps, phase=state['phase'], **failed))+'\n')
            if failed['stop_reason'] == 'development_plateau':
                stop = 'discriminator_development_plateau'
            else:
                result, _ = fit_until_quality()
                if not result['passed']:
                    stop = 'discriminator_development_plateau'
        audit = {k: v for k, v in model.last_audit.items() if k != 'discriminator'}
        with (args.output/'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(steps=model.num_timesteps, phase=state['phase'], ppo=audit,
                                        discriminator=model.last_quality))+'\n')
        if int(model.policy.value_net.count) != model.num_timesteps:
            raise RuntimeError('Lost normalized train-return statistics')
        elapsed = model.num_timesteps-state['phase_start']
        if model.num_timesteps % 8192 == 0 or stop:
            panel = {s: expanded.evaluate(model, s) for s in ('train', 'validation')}
            improved = observe(state, panel)
            ready = all(r['passed'] == 50 and r['failures'] == 0 for r in panel.values())
            state['confirmations'] = state['confirmations']+1 if ready else 0
            key = [panel['validation']['passed'], -panel['validation']['failures'],
                   -panel['validation']['position_rmse_m']]
            row = dict(steps=model.num_timesteps, phase=state['phase'], improved=improved,
                       stale=state['stale'], panel=panel, plateau_mode='aggregate')
            summary['history'].append(row)
            if state['best_key'] is None or key > state['best_key']:
                state.update(best_key=key, best_steps=model.num_timesteps)
                persist('best.zip')
            print('EVAL', model.num_timesteps, state['phase'],
                  [(s, r['passed'], round(r['position_rmse_m']*1000, 3), r['families']) for s, r in panel.items()],
                  'stale', state['stale'], flush=True)
            if state['phase'] == 'warm' and elapsed >= 32768:
                persist('warm_end.zip'); set_phase(model, env, state, 'shape', 3e-5, 81.)
            elif state['phase'] == 'shape' and elapsed >= 32768:
                persist('shape_end.zip'); set_phase(model, env, state, 'canonical', 1.5e-5, 729.)
            elif state['phase'] == 'canonical' and elapsed >= 131072 and state['stale'] >= 6:
                persist('canonical_end.zip'); set_phase(model, env, state, 'refine', 7.5e-6, 729.)
            elif state['phase'] == 'refine' and elapsed >= 65536 and state['stale'] >= 6:
                persist('refine_end.zip'); set_phase(model, env, state, 'probe', 7.5e-6, 81.)
                state['probe_improved'] = False
            elif state['phase'] == 'probe':
                state['probe_improved'] |= improved
                if elapsed >= 8192:
                    if state['probe_improved']:
                        set_phase(model, env, state, 'expanded', 7.5e-6, 81.)
                    else:
                        stop = 'train_development_plateau_after_probe'
            elif state['phase'] == 'expanded' and elapsed >= 65536 and state['stale'] >= 6:
                stop = 'train_development_plateau'
            persist()
        elif model.num_timesteps % 2048 == 0:
            print('steps', model.num_timesteps, state['phase'], 'D', model.last_quality['updates'], flush=True)
            persist()
    summary.update(status='complete', stop_reason=stop)
    persist()
    # Test is opened only after selecting the lower, and never controls stopping.
    if (args.output/'best.zip').exists():
        best, best_env, _ = expanded.load(args.output/'best.zip')
        selected = {s: expanded.evaluate(best, s, samples=True) for s in ('train', 'validation', 'test')}
        write_json(args.output/'selected_evaluation.json', selected)
        summary['selected_steps'] = best.num_timesteps; summary['final_test_opened'] = True
        best.get_env().close()
    summary['elapsed_s'] = time.monotonic()-started
    write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--history-from', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
