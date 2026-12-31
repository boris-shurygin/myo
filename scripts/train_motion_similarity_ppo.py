"""Matched stationary LS/identity-S/family-S reward comparison in real PPO."""
from __future__ import annotations

import argparse
import copy
from collections import deque
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from myo import motion_similarity_ppo as c
from myo import motion_similarity as s
from scripts.train_five_skills_reference_start import Callback, append, compact


def identical(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            identical(a[key], b[key])
    elif isinstance(a, (list, tuple, deque)):
        assert len(a) == len(b)
        for aa, bb in zip(a, b):
            identical(aa, bb)
    elif hasattr(a, '__dict__'):
        assert type(a) is type(b)
        identical(vars(a), vars(b))
    else:
        assert a == b

ROOT = c.ROOT
OUT = ROOT/'runs/motion_similarity_ppo/MP02'


def rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_rng(saved):
    random.setstate(saved[0]); np.random.set_state(saved[1]); torch.set_rng_state(saved[2])


def initialize(out, arm, dataset, lower, lower_id, data):
    model, env = c.fresh(arm, dataset, lower, lower_id, data)
    panel = c.native.monitor_panel(model, dataset, lower, lower_id, data)
    monitor = c.StudyMonitor.start(panel)
    model.study.update(monitor=monitor.state(), best_rank=c.rank(panel, monitor.cycle.protected),
        best_steps=0, frozen=c.reward_hashes(model), origin=model.origin)
    c.configure(model)
    obs, _ = env.reset(seed=0)
    model._last_obs = obs[None]; model._last_episode_starts = np.ones(1, dtype=bool)
    model.get_env().envs[0].needs_reset = False
    config = dict(contract=c.contract(dataset, lower_id), arm=arm, origin=model.origin,
        initialization_policy_sha=c.native.parameter_hash(model.policy),
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        CPU=sorted(os.sched_getaffinity(0)), nice=os.nice(0), threads=torch.get_num_threads())
    s.write(out/'protocol.json', config)
    for name in set(config['contract']['sources']) | set(config['contract']['native_contract']['sources']):
        p = ROOT/name
        dest = out/'sources'/name
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(p.read_bytes())
    append(out/'evaluations.jsonl', panel); s.write(out/'best_monitor.json', panel)
    for tag in ('initial', 'best', 'last'):
        c.save(model, env, out/f'{tag}.zip')
    print('INITIAL '+json.dumps(dict(arm=arm, **compact(panel))), flush=True)
    return model, env


def learn_one(model, directory):
    callback = Callback()
    model.learn(1024, reset_num_timesteps=False, callback=callback)
    if not model.last_audit['accepted_steps']:
        model.learning_rate = max(1e-7, float(model.learning_rate)/2)
        model.study['events'].append(dict(kind='KL_backoff', steps=model.num_timesteps,
                                         lr=float(model.learning_rate)))
        c.configure(model)
    np.savez_compressed(directory/f'rollout_{model.num_timesteps:07d}.npz',
        rows=np.array(callback.rows), **{k: getattr(model.rollout_buffer, k) for k in c.ARRAYS})
    if c.reward_hashes(model) != model.study['frozen']:
        raise AssertionError('Frozen reward changed during PPO')
    return callback


def preflight(out, dataset, lower, lower_id, data):
    report = {}; initials = []; first_rollouts = []
    for arm in c.ARMS:
        directory = out/arm; directory.mkdir()
        model, env = initialize(directory, arm, dataset, lower, lower_id, data)
        initials.append(copy.deepcopy(model.policy.state_dict()))
        oracle = {split: c.native.evaluate(model, dataset, lower, lower_id, data, split, oracle=True)
                  for split in ('train', 'dev')}
        assert all(p['successes'] == p['total'] and not p['failures'] for p in oracle.values())
        frozen = c.reward_hashes(model)
        learn_one(model, directory)
        first_rollouts.append({k: getattr(model.rollout_buffer, k).copy()
                               for k in ('observations', 'actions')})
        print('PREFLIGHT UPDATE '+json.dumps(model.last_audit), flush=True)
        path = directory/'checkpoint.zip'; c.save(model, env, path)
        learn_one(model, directory)
        expected = {k: getattr(model.rollout_buffer, k).copy() for k in c.ARRAYS}
        weights, optimizer = copy.deepcopy(model.policy.state_dict()), copy.deepcopy(model.policy.optimizer.state_dict())
        audit, state = copy.deepcopy(model.last_audit), env.snapshot()
        other, oe, _ = c.load(path, lower, lower_id, resume=True)
        learn_one(other, directory)
        for k in c.ARRAYS:
            np.testing.assert_array_equal(expected[k], getattr(other.rollout_buffer, k))
        assert model.accepted_steps > 0
        identical(weights, other.policy.state_dict()); identical(optimizer, other.policy.optimizer.state_dict())
        identical(audit, other.last_audit); identical(state, oe.snapshot())
        assert c.reward_hashes(other) == frozen
        assert c.native.parameter_hash(lower.policy) == lower_id['policy_sha256']
        assert other.num_timesteps == model.num_timesteps == 2048
        report[arm] = dict(exact_resume=True, frozen_reward=True, lower_unchanged=True,
            accepted_PPO=model.accepted_steps, oracle={k: compact(p) for k,p in oracle.items()})
        env.close(); oe.close()
    identical(initials[0], initials[1]); identical(initials[1], initials[2])
    identical(first_rollouts[0], first_rollouts[1]); identical(first_rollouts[1], first_rollouts[2])
    # A reward contract mismatch must not turn into a permissive SB3 load.
    source = out/'ls/checkpoint.zip'
    side = Path(str(source)+'.metadata.json')
    old = side.read_text(); altered = json.loads(old); altered['contract']['schema'] = 'wrong'
    s.write(side, altered)
    try:
        try: c.load(source, lower, lower_id)
        except ValueError: pass
        else: raise AssertionError('Incompatible checkpoint accepted')
    finally: side.write_text(old)
    # Exercise declared phases without running synthetic PPO or hiding motor steps.
    parent_panel = json.loads((out/'ls/best_monitor.json').read_text())
    mon = c.StudyMonitor.start(parent_panel)
    phases = []
    for step in range(8192, 200000, 8192):
        stop = mon.observe(step, parent_panel); phases.append([step, mon.phase, stop])
        if stop:
            break
    assert phases[3][1] == 'narrow' and phases[7][1] == 'probe'
    assert phases[-1][2] == 'motor_plateau'
    s.write(out/'verification.json', dict(status='passed', arms=report,
        identical_initial_policy_optimizer=True, identical_first_observations_actions=True,
        strict_incompatible_rejected=True, plateau_trace=phases,
        temporary_physical_steps=9*1024, final_states_not_used_by_main=True))
    print('PREFLIGHT COMPLETE', flush=True)


def take_step(model, env, directory, lower, lower_id, data):
    began = time.monotonic()
    callback = learn_one(model, directory)
    rows = np.array(callback.rows)
    audit = dict(steps=model.num_timesteps, arm=model.reward_kind,
        phase=c.StudyMonitor.restore(model.study['monitor']).phase,
        lr=float(model.learning_rate), k=model.concentration,
        clipped=int(rows[:,9].sum()), reference_transitions=int(rows[:,10].sum()),
        physical_style_mean=float(rows[:,4].mean()), burnin=env.burnin_transitions,
        elapsed_s=time.monotonic()-began, **model.last_audit)
    append(directory/'updates.jsonl', audit)
    if model.num_timesteps % c.INTERVAL == 0:
        panel = c.native.monitor_panel(model, env.dataset, lower, lower_id, data)
        monitor = c.StudyMonitor.restore(model.study['monitor'])
        old_phase = monitor.phase
        stop = monitor.observe(model.num_timesteps, panel)
        candidate = c.rank(panel, monitor.cycle.protected)
        improved = candidate < model.study['best_rank']
        if improved:
            model.study.update(best_rank=candidate, best_steps=model.num_timesteps)
            s.write(directory/'best_monitor.json', panel)
        append(directory/'evaluations.jsonl', panel)
        model.study['monitor'] = monitor.state()
        event = dict(steps=model.num_timesteps, arm=model.reward_kind, phase=old_phase,
            following=monitor.phase, family_M=c.family_errors(panel),
            progress=monitor.cycle.last_progress, rank=candidate, monitor=monitor.state())
        append(directory/'monitor.jsonl', event)
        print('EVAL '+json.dumps({**compact(panel), **event}), flush=True)
        if old_phase != monitor.phase:
            c.configure(model)
            model.study['events'].append(dict(kind='phase', steps=model.num_timesteps,
                phase=monitor.phase, lr=float(model.learning_rate), k=model.concentration))
        if model.num_timesteps >= c.CAP and not stop:
            stop = 'motor_budget'
        model.study.update(stop_reason=stop, status='complete' if stop else 'running')
        if improved:
            c.save(model, env, directory/'best.zip')
    model.study['elapsed_s'] += time.monotonic()-began
    model.study.update(last_steps=model.num_timesteps, accepted_PPO=model.accepted_steps,
        rejected_PPO=model.rejected_steps, D_updates=0, S_updates=0)
    c.save(model, env, directory/'last.zip')
    s.write(directory/'progress.json', model.study)


def finalize(out, lower, lower_id, data):
    results = {}
    for arm in c.ARMS:
        directory = out/arm
        result = {}
        for tag in ('best', 'last'):
            model, env, _ = c.load(directory/f'{tag}.zip', lower, lower_id)
            result[tag] = {split:c.native.evaluate(model, env.dataset, lower, lower_id, data, split)
                           for split in ('train', 'dev', 'test')}
            result[tag]['sampled_test'] = c.native.evaluate(model, env.dataset, lower, lower_id, data,
                'test', deterministic=False, seeds=tuple(range(801,817)))
            result[tag]['k'] = model.concentration
            result[tag]['steps'] = model.num_timesteps
            result[tag]['study'] = model.study
            env.close()
        s.write(directory/'final.json', result)
        results[arm] = result
    oracle = c.native.evaluate(model, env.dataset, lower, lower_id, data, 'test', oracle=True)
    assert oracle['successes'] == oracle['total'] and not oracle['failures']
    assert c.native.parameter_hash(lower.policy) == lower_id['policy_sha256']
    s.write(out/'final_summary.json', dict(arms={a:{tag:{split:compact(panel) for split,panel in result[tag].items()
        if split in ('train','dev','test','sampled_test')} for tag in ('best','last')}
        for a,result in results.items()}, oracle_test=compact(oracle), lower_unchanged=True))
    print('FINALIZE COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight','main','finalize'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    out = args.output or (ROOT/'runs/motion_similarity_ppo/preflight' if args.mode=='preflight' else OUT)
    out.mkdir(parents=True, exist_ok=True)
    lower, lower_id = c.native.load_lower(); dataset = c.native.ServoDataset(); data = c.native.read_data()
    config = c.contract(dataset, lower_id)
    if args.mode == 'finalize':
        return finalize(out, lower, lower_id, data)
    if (out/'protocol.json').exists():
        if not args.resume:
            raise FileExistsError('Preserve prior run; use exact resume')
        if json.loads((out/'protocol.json').read_text()) != config:
            raise ValueError('Study source/protocol mismatch on resume')
    else:
        s.write(out/'protocol.json', config)
    if args.mode == 'preflight':
        return preflight(out, dataset, lower, lower_id, data)
    live = {}
    for arm in c.ARMS:
        directory = out/arm; directory.mkdir(exist_ok=True)
        if args.resume:
            model, env, _ = c.load(directory/'last.zip', lower, lower_id, resume=True)
        else:
            model, env = initialize(directory, arm, dataset, lower, lower_id, data)
        live[arm] = [model, env, rng()]
    try:
        while any(item[0].study['stop_reason'] is None for item in live.values()):
            for arm, item in live.items():
                model, env, saved_rng = item
                if model.study['stop_reason']:
                    continue
                restore_rng(saved_rng)
                take_step(model, env, out/arm, lower, lower_id, data)
                item[2] = rng()
            s.write(out/'progress.json', {a: item[0].study for a,item in live.items()})
    except KeyboardInterrupt:
        for arm,(model,env,saved_rng) in live.items():
            # Keep exact checkpoints at completed rollout boundaries.
            print('INTERRUPTED '+arm, flush=True)
        return
    finally:
        for model,env,_ in live.values():
            env.close()
    finalize(out, lower, lower_id, data)


if __name__ == '__main__':
    main()
