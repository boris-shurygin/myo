"""Continue K5S01 with per-skill progress and complete noise cycles."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from myo import vertical_five_skills_reference_start as c
from myo.five_skill_continuation import SETTINGS, CycleMonitor, configure, family_errors, rank
from scripts.train_five_skills_reference_start import Callback, append, compact, finish

PARENT = c.ROOT/'runs/five_skills/K5S01/main/last.zip'
PROTOCOL = c.ROOT/'docs/five-skills-continuation-protocol.md'
OWN_SOURCES = [PROTOCOL, Path(__file__), c.ROOT/'src/myo/five_skill_continuation.py']
ARRAYS = ('observations', 'actions', 'rewards', 'values', 'advantages', 'returns',
          'log_probs', 'episode_starts')


def identity():
    return dict(settings=SETTINGS, parent_path=str(PARENT), parent_sha=c.sha256(PARENT),
                sources={str(p.relative_to(c.ROOT)): c.sha256(p) for p in OWN_SOURCES})


def snapshot_sources(out, contract):
    for name in set(contract['sources'])|set(identity()['sources']):
        dest = out/'sources'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((c.ROOT/name).read_bytes())


def start(out, lower, lower_id, data):
    model, env, meta = c.load(PARENT, lower, lower_id, resume=True)
    assert model.num_timesteps == 188416 and model.concentration == 81.
    old = copy.deepcopy(model.study)
    initial = c.monitor_panel(model, env.dataset, lower, lower_id, data)
    monitor = CycleMonitor.start(model.num_timesteps, initial)
    model.study = dict(status='running', stop_reason=None, continuation=identity(),
        parent_study=old, origin_steps=model.num_timesteps, origin_D=model.disc_updates,
        origin_PPO=model.accepted_steps, best_rank=rank(initial, monitor.protected),
        best_steps=model.num_timesteps, monitor=asdict(monitor), events=[], elapsed_s=0.)
    configure(model, monitor.phase)
    config = dict(**identity(), parent_contract=meta['contract'], parent_study=old,
        parent_D=model.disc_updates, parent_PPO=model.accepted_steps,
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        CPU=sorted(os.sched_getaffinity(0)), nice=os.nice(0), threads=torch.get_num_threads())
    c.write(out/'protocol.json', config)
    snapshot_sources(out, meta['contract'])
    append(out/'evaluations.jsonl', initial)
    c.write(out/'best_monitor.json', initial)
    for tag in ('initial', 'best', 'last'):
        c.save(model, env, out/f'{tag}.zip')
    print('INITIAL '+json.dumps(compact(initial)), flush=True)
    return model, env, monitor


def resume(path, lower, lower_id):
    model, env, _ = c.load(path, lower, lower_id, resume=True)
    if model.study.get('continuation') != identity():
        raise ValueError('Continuation protocol/source/parent mismatch')
    monitor = CycleMonitor(**model.study['monitor'])
    if model.concentration != SETTINGS['concentration'][monitor.phase]:
        raise ValueError('Continuation phase/noise mismatch')
    return model, env, monitor


def learn_one(model, out):
    cb = Callback()
    native_fit = model.fit_discriminator
    def recorded_fit():
        # Preserve the collected transitions even if the native D recovery fails.
        np.savez_compressed(out/f'rollout_{model.num_timesteps:07d}.npz',
            rows=np.array(cb.rows), **{k: getattr(model.rollout_buffer, k) for k in ARRAYS})
        return native_fit()
    model.fit_discriminator = recorded_fit
    try:
        model.learn(1024, reset_num_timesteps=False, callback=cb)
    finally:
        del model.fit_discriminator
    return cb


def preflight(out, lower, lower_id, data):
    model, env, monitor = start(out, lower, lower_id, data)
    learn_one(model, out)
    assert model.last_audit['accepted_steps'] > 0
    path = out/'checkpoint.zip'
    c.save(model, env, path)
    learn_one(model, out)
    expected = {k: getattr(model.rollout_buffer, k).copy() for k in ARRAYS}
    hashes = c.parameter_hash(model.policy), c.parameter_hash(model.discriminator)
    physical, audit = env.physical.state().copy(), copy.deepcopy(model.last_audit)
    other, oe, restored = resume(path, lower, lower_id)
    assert asdict(restored) == asdict(monitor)
    learn_one(other, out)
    assert hashes == (c.parameter_hash(other.policy), c.parameter_hash(other.discriminator))
    assert other.last_audit == audit
    assert other.disc_updates == model.disc_updates and other.accepted_steps == model.accepted_steps
    for k in ARRAYS:
        np.testing.assert_array_equal(expected[k], getattr(other.rollout_buffer, k))
    np.testing.assert_array_equal(physical, oe.physical.state())
    assert c.parameter_hash(lower.policy) == lower_id['policy_sha256']
    result = dict(status='complete', new_transitions_per_branch=2048,
        exact_next_1024_PPO_D=True, concentration=other.concentration,
        accepted_PPO=model.accepted_steps-model.study['origin_PPO'],
        D_updates=model.disc_updates-model.study['origin_D'], lower_unchanged=True)
    c.write(out/'result.json', result)
    env.close(); oe.close()
    print('PREFLIGHT '+json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=c.ROOT/'runs/five_skills/K5C01/main')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--resume', type=Path)
    p.add_argument('--finalize', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    lower, lower_id = c.load_lower(); data = c.read_data()
    if not args.resume:
        if (out/'protocol.json').exists():
            raise FileExistsError('Preserve prior run; use --resume')
        if args.preflight:
            return preflight(out, lower, lower_id, data)
        model, env, monitor = start(out, lower, lower_id, data)
    else:
        model, env, monitor = resume(args.resume, lower, lower_id)
        if args.finalize:
            finish(out, model, env, env.dataset, lower, lower_id, data)
            env.close(); return
        if model.study['stop_reason'] not in (None, 'interrupted'):
            raise ValueError('Completed continuation requires explicit protocol revision')
    began = time.monotonic(); prior = model.study['elapsed_s']; stop = None
    try:
        while stop is None:
            if model.pending_h:
                model.fit_discriminator()
            tick = time.monotonic()
            cb = learn_one(model, out)
            audit = dict(steps=model.num_timesteps, phase=monitor.phase, cycle=monitor.cycle,
                lr=float(model.learning_rate), concentration=model.concentration,
                elapsed_s=time.monotonic()-tick, burnin=env.burnin_transitions,
                clipped_commands=int(np.array(cb.rows)[:,9].sum()),
                reference_transitions=int(np.array(cb.rows)[:,10].sum()),
                reference_episodes=env.reference_episodes, **model.last_audit)
            append(out/'updates.jsonl', audit)
            print('UPDATE '+json.dumps(audit), flush=True)
            if audit['accepted_steps'] == 0:
                model.learning_rate = max(1e-7, float(model.learning_rate)/2)
                configure(model, monitor.phase)
                model.study['events'].append(dict(kind='KL_backoff', steps=model.num_timesteps,
                                                   lr=float(model.learning_rate)))
            if model.num_timesteps % SETTINGS['interval']:
                continue
            panel = c.monitor_panel(model, env.dataset, lower, lower_id, data)
            previous_phase = monitor.phase
            stop = monitor.observe(model.num_timesteps, panel)
            candidate_rank = rank(panel, monitor.protected)
            improved_best = candidate_rank < model.study['best_rank']
            if improved_best:
                model.study.update(best_rank=candidate_rank, best_steps=model.num_timesteps)
                c.write(out/'best_monitor.json', panel)
            append(out/'evaluations.jsonl', panel)
            event = dict(steps=model.num_timesteps, evaluated_phase=previous_phase,
                following_phase=monitor.phase, family_M=family_errors(panel),
                progress=monitor.last_progress, rank=candidate_rank, monitor=asdict(monitor))
            append(out/'monitor.jsonl', event)
            print('EVAL '+json.dumps({**compact(panel), **event}), flush=True)
            if monitor.phase != previous_phase:
                configure(model, monitor.phase)
                model.study['events'].append(dict(kind='phase', steps=model.num_timesteps,
                    phase=monitor.phase, cycle=monitor.cycle, concentration=model.concentration,
                    lr=float(model.learning_rate)))
            if model.num_timesteps >= SETTINGS['motor_cap'] and stop is None:
                stop = 'motor_budget'
            model.study.update(monitor=asdict(monitor), elapsed_s=prior+time.monotonic()-began,
                status='complete' if stop else 'running', stop_reason=stop)
            if improved_best:
                c.save(model, env, out/'best.zip')
            c.save(model, env, out/'last.zip')
            c.write(out/'progress.json', model.study)
    except KeyboardInterrupt:
        stop = 'interrupted'
    except c.base.DiscriminatorFailure as error:
        stop = 'discriminator_plateau' if 'plateau' in str(error) else 'discriminator_budget'
        model.study['error'] = str(error)
    except (FloatingPointError, AssertionError) as error:
        stop = 'numerical_failure'; model.study['error'] = repr(error)
        raise
    finally:
        model.study.update(monitor=asdict(monitor), elapsed_s=prior+time.monotonic()-began,
            status='interrupted' if stop=='interrupted' else 'complete', stop_reason=stop,
            last_steps=model.num_timesteps, D_updates=model.disc_updates,
            accepted_PPO=model.accepted_steps,
            new_transitions=model.num_timesteps-model.study['origin_steps'],
            new_D=model.disc_updates-model.study['origin_D'],
            new_PPO=model.accepted_steps-model.study['origin_PPO'])
        c.save(model, env, out/'last.zip'); c.write(out/'summary.json', model.study)
    assert c.parameter_hash(lower.policy) == lower_id['policy_sha256']
    assert c.sha256(PARENT) == model.study['continuation']['parent_sha']
    if stop != 'interrupted':
        finish(out, model, env, env.dataset, lower, lower_id, data)
    print('STOP '+str(stop), flush=True)
    env.close()


if __name__ == '__main__':
    main()
