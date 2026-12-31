"""Train only the fresh family-S middle policy; preserve historical controls."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from myo import motion_similarity_fresh as c
from myo import motion_similarity as s
from scripts.train_five_skills_reference_start import Callback, append, compact
from scripts.train_motion_similarity_ppo import identical


def initialize(out, dataset, lower, lower_id, data):
    model, env = c.fresh(dataset, lower, lower_id, data)
    panel = c.native.monitor_panel(model, dataset, lower, lower_id, data)
    monitor = c.Monitor.start(panel)
    model.study.update(monitor=monitor.state(), best_rank=c.rank(panel), best_steps=0,
        frozen=c.reward_hashes(model), origin=model.origin)
    c.configure(model)
    obs, _ = env.reset(seed=0)
    model._last_obs = obs[None]; model._last_episode_starts = np.ones(1, dtype=bool)
    model.get_env().envs[0].needs_reset = False
    config = dict(contract=c.contract(dataset, lower_id), origin=model.origin,
        initialization_policy_sha=c.native.parameter_hash(model.policy),
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        CPU=sorted(os.sched_getaffinity(0)), nice=os.nice(0), threads=torch.get_num_threads())
    s.write(out/'protocol.json', config)
    for name in set(config['contract']['sources']) | set(config['contract']['native_contract']['sources']):
        p = c.ROOT/name
        dest = out/'sources'/name
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(p.read_bytes())
    append(out/'evaluations.jsonl', panel); s.write(out/'best_monitor.json', panel)
    for tag in ('initial', 'best', 'last'):
        c.save(model, env, out/f'{tag}.zip')
    print('INITIAL '+json.dumps(compact(panel)), flush=True)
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
    model, env = initialize(out, dataset, lower, lower_id, data)
    initial = copy.deepcopy(model.policy.state_dict())
    other, oe = c.fresh(dataset, lower, lower_id, data)
    identical(initial, other.policy.state_dict())
    assert model.origin['parent_steps'] == 0 and model.origin['parent_sha'] is None
    assert not model.policy.optimizer.state and float(model.policy.value_net.count) == 0
    critic = [(name, p) for name, p in model.policy.named_parameters()
              if c.previous.critic_parameter(name)]
    optimized = {id(p) for g in model.policy.optimizer.param_groups for p in g['params']}
    assert all(p.requires_grad and id(p) in optimized for _, p in critic)
    oracle = {split:c.native.evaluate(model, dataset, lower, lower_id, data, split, oracle=True)
              for split in ('train','dev')}
    assert all(p['successes'] == p['total'] and not p['failures'] for p in oracle.values())
    oe.close()
    frozen = c.reward_hashes(model)
    learn_one(model, out)
    path = out/'checkpoint.zip'; c.save(model, env, path)
    learn_one(model, out)
    expected = {k:getattr(model.rollout_buffer, k).copy() for k in c.ARRAYS}
    weights = copy.deepcopy(model.policy.state_dict())
    optimizer = copy.deepcopy(model.policy.optimizer.state_dict())
    audit, state = copy.deepcopy(model.last_audit), env.snapshot()
    other, oe, _ = c.load(path, lower, lower_id, resume=True)
    learn_one(other, out)
    for k in c.ARRAYS:
        np.testing.assert_array_equal(expected[k], getattr(other.rollout_buffer, k))
    identical(weights, other.policy.state_dict()); identical(optimizer, other.policy.optimizer.state_dict())
    identical(audit, other.last_audit); identical(state, oe.snapshot())
    assert model.accepted_steps > 0 and c.reward_hashes(other) == frozen
    assert c.native.parameter_hash(lower.policy) == lower_id['policy_sha256']
    assert model.num_timesteps == other.num_timesteps == 2048
    # A bad source/reward contract cannot fall through to a permissive SB3 load.
    side = Path(str(path)+'.metadata.json')
    old = side.read_text(); altered = json.loads(old); altered['contract']['schema'] = 'wrong'
    s.write(side, altered)
    try:
        try:c.load(path, lower, lower_id)
        except ValueError:pass
        else:raise AssertionError('Incompatible checkpoint accepted')
    finally:side.write_text(old)
    panel = json.loads((out/'best_monitor.json').read_text())
    mon, phases = c.Monitor.start(panel), []
    for step in range(8192, 400000, 8192):
        stop = mon.observe(step, panel); phases.append([step, mon.phase, stop])
        if stop:break
    assert phases[3][1] == 'consolidation' and phases[7][1] == 'acquisition'
    assert phases[11][1] == 'refinement' and phases[15][1] == 'probe'
    assert phases[-1][2] == 'motor_plateau' and mon.failed_cycles == 2
    s.write(out/'verification.json', dict(status='passed', fresh_repeat_identical=True,
        no_middle_parent=True, critic_trainable=len(critic), value_count_initial=0,
        exact_resume=True, frozen_reward=True, lower_unchanged=True,
        accepted_PPO=model.accepted_steps, incompatible_rejected=True, plateau_trace=phases,
        oracle={k:compact(v) for k,v in oracle.items()}, temporary_physical_steps=3072,
        final_states_not_used_by_main=True))
    print('PREFLIGHT COMPLETE', flush=True)
    env.close(); oe.close()


def take_step(model, env, out, lower, lower_id, data):
    began = time.monotonic()
    callback = learn_one(model, out)
    rows = np.array(callback.rows)
    audit = dict(steps=model.num_timesteps, phase=model.study['monitor']['phase'],
        lr=float(model.learning_rate), k=model.concentration,
        clipped=int(rows[:,9].sum()), reference_transitions=int(rows[:,10].sum()),
        physical_style_mean=float(rows[:,4].mean()), burnin=env.burnin_transitions,
        elapsed_s=time.monotonic()-began, **model.last_audit)
    append(out/'updates.jsonl', audit)
    if model.num_timesteps % c.INTERVAL == 0:
        panel = c.native.monitor_panel(model, env.dataset, lower, lower_id, data)
        monitor = c.Monitor(**model.study['monitor'])
        old_phase = monitor.phase
        stop = monitor.observe(model.num_timesteps, panel)
        candidate = c.rank(panel)
        improved = candidate < model.study['best_rank']
        if improved:
            model.study.update(best_rank=candidate, best_steps=model.num_timesteps)
            s.write(out/'best_monitor.json', panel)
        append(out/'evaluations.jsonl', panel)
        model.study['monitor'] = monitor.state()
        event = dict(steps=model.num_timesteps, phase=old_phase, following=monitor.phase,
            family_M=c.family_errors(panel), progress=monitor.last_progress,
            rank=candidate, monitor=monitor.state())
        append(out/'monitor.jsonl', event)
        print('EVAL '+json.dumps({**compact(panel), **event}), flush=True)
        if old_phase != monitor.phase:
            c.configure(model)
            model.study['events'].append(dict(kind='phase', steps=model.num_timesteps,
                phase=monitor.phase, lr=float(model.learning_rate), k=model.concentration))
        if model.num_timesteps >= c.CAP and not stop:
            stop = 'motor_budget'
        model.study.update(stop_reason=stop, status='complete' if stop else 'running')
        if improved:c.save(model, env, out/'best.zip')
    model.study['elapsed_s'] += time.monotonic()-began
    model.study.update(last_steps=model.num_timesteps, accepted_PPO=model.accepted_steps,
        rejected_PPO=model.rejected_steps, D_updates=0, S_updates=0)
    c.save(model, env, out/'last.zip')
    s.write(out/'progress.json', model.study)


def finalize(out, lower, lower_id, data):
    result = {}
    for tag in ('best','last'):
        model, env, _ = c.load(out/f'{tag}.zip', lower, lower_id)
        result[tag] = {split:c.native.evaluate(model, env.dataset, lower, lower_id, data, split)
                       for split in ('train','dev','test')}
        result[tag]['sampled_test'] = c.native.evaluate(model, env.dataset, lower, lower_id, data,
            'test', deterministic=False, seeds=tuple(range(801,817)))
        result[tag].update(k=model.concentration, steps=model.num_timesteps, study=model.study)
        env.close()
    oracle = c.native.evaluate(model, env.dataset, lower, lower_id, data, 'test', oracle=True)
    assert oracle['successes'] == oracle['total'] and not oracle['failures']
    assert c.native.parameter_hash(lower.policy) == lower_id['policy_sha256']
    s.write(out/'final.json', result)
    s.write(out/'final_summary.json', dict(policy={tag:{split:compact(result[tag][split])
        for split in ('train','dev','test','sampled_test')} for tag in ('best','last')},
        oracle_test=compact(oracle), lower_unchanged=True))
    print('FINALIZE COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight','main','finalize'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    out = args.output or (c.ROOT/'runs/motion_similarity_fresh/preflight' if args.mode=='preflight' else c.OUT)
    out.mkdir(parents=True, exist_ok=True)
    lower, lower_id = c.native.load_lower(); dataset = c.native.ServoDataset(); data = c.native.read_data()
    config = c.contract(dataset, lower_id)
    if args.mode == 'finalize':return finalize(out, lower, lower_id, data)
    if (out/'protocol.json').exists():
        if not args.resume:raise FileExistsError('Preserve prior run; use exact resume')
        old = json.loads((out/'protocol.json').read_text())
        if old.get('contract',old) != config:raise ValueError('Study source/protocol mismatch on resume')
    if args.mode == 'preflight':return preflight(out, dataset, lower, lower_id, data)
    if args.resume:model, env, _ = c.load(out/'last.zip', lower, lower_id, resume=True)
    else:model, env = initialize(out, dataset, lower, lower_id, data)
    try:
        while model.study['stop_reason'] is None:
            take_step(model, env, out, lower, lower_id, data)
    except KeyboardInterrupt:
        print('INTERRUPTED; resume from last completed rollout', flush=True)
        return
    finally:env.close()
    finalize(out, lower, lower_id, data)


if __name__ == '__main__':
    main()
