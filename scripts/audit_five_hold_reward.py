"""Frozen D, physical counterfactuals, and saved GAE audit for five-skill hold."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_five_skills_reference_start as c


PROTOCOL = c.ROOT/'docs/five-hold-reward-audit-protocol.md'
CHECKPOINT = c.ROOT/'runs/five_skills/K5S01/main/last.zip'


def mean_corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.corrcoef(a, b)[0, 1]) if len(a)>1 and a.std()>1e-12 and b.std()>1e-12 else None


@torch.no_grad()
def score(model, histories):
    h = torch.as_tensor(np.asarray(histories), dtype=torch.float32)
    reference = torch.as_tensor(c.canonical_references()[0:1])
    z = model.policy.mlp_extractor.encoder(reference).expand(len(h), -1)
    d = model.discriminator(h, z)
    return d.numpy(), (1-.25*(d-1).square()).clamp_min(0).numpy()


@torch.no_grad()
def value(model, obs):
    return float(model.policy.predict_values(torch.as_tensor(obs[None], dtype=torch.float32))[0, 0])


def histories(data, split, context, warmup, trace):
    history = data['starts'][split][context]['history'][0].copy()
    for r in warmup:
        history[1:] = history[:-1].copy()
        history[0] = r[1:3]
    result = []
    for r in trace:
        history[1:] = history[:-1].copy()
        history[0] = r[1:3]
        result.append((history/[.05, .1]).astype(np.float32).ravel().copy())
    return np.array(result)


def sensitivity(model, data, final):
    result = dict(physical=[], linear_windows=[])
    velocities = np.array([-2, -1, -.5, -.25, 0, .25, .5, 1, 2])*1e-3
    for split in ('train', 'dev', 'test'):
        for case in final['last'][split]['cases']:
            if case['skill'] != 0:
                continue
            trace = np.array(case['samples'])
            h = histories(data, split, case['context'], case['burnin'], trace)
            d, r = score(model, h)
            np.testing.assert_allclose(r, trace[:, 9], rtol=0, atol=1e-10)
            mask = trace[:, 13] > 15
            record = dict(split=split, context=case['context'], q0_mm=case['q0_mm'],
                          learned_v_mm_s=case['v_mean_mm_s'], learned_D=float(d[mask].mean()),
                          learned_reward=float(r[mask].mean()))
            if split == 'test':
                oracle = next(x for x in final['oracle_test']['cases'] if x['skill']==0 and x['context']==case['context'])
                ot = np.array(oracle['samples'])
                oh = histories(data, split, case['context'], oracle['burnin'], ot)
                q0 = oracle['q0_mm']/1000
            else:
                demo = next(x for x in data['demonstrations'][split] if x['skill']==0 and x['context']==case['context'])
                ot = np.asarray(demo['trace'])
                oh = np.asarray(demo['histories'])
                q0 = demo['q0']
                record['positive_bank_v_mm_s'] = (1000*ot[19:45, 2]).tolist()
            od, reward = score(model, oh)
            selected = ot[:, 13] > 15
            record.update(oracle_v_mm_s=float(1000*ot[selected, 2].mean()),
                oracle_v_rmse_mm_s=float(1000*np.sqrt(np.mean(ot[selected, 2]**2))),
                oracle_drift_mm=float(1000*(ot[-1, 1]-q0)),
                oracle_reward=float(reward[selected].mean()), oracle_D=float(od[selected].mean()))
            result['physical'].append(record)
            anchor = trace[-1, 1]
            vv = np.r_[velocities, trace[-1, 2]]
            linear = np.empty((len(vv), 16, 2))
            linear[:, :, 0] = anchor-vv[:, None]*c.DT*np.arange(16)
            linear[:, :, 1] = vv[:, None]
            dd, rr = score(model, (linear/[.05, .1]).astype(np.float32).reshape(-1, 32))
            result['linear_windows'].append(dict(split=split, context=case['context'],
                anchor_q_mm=float(anchor*1000), v_mm_s=(vv*1000).tolist(),
                D=dd.tolist(), reward=rr.tolist(),
                best_grid_v_mm_s=float(velocities[np.argmax(rr[:-1])]*1000),
                zero_minus_actual_velocity_reward=float(rr[4]-rr[-1])))
    return result


def probes(model, dataset, lower, identity, data, final, out):
    variants = [('q', delta, 0.) for delta in np.array([-.2, -.1, -.05, 0., .05, .1, .2])*1e-3]
    variants += [('v', 0., delta) for delta in np.array([-2., -1., 1., 2.])*1e-3]
    results = []
    exact_replays = 0
    for split in ('train', 'dev', 'test'):
        env = c.control.SkillEnv(dataset, lower, identity, data, split)
        env.reward_evaluator = model.style_reward
        env.burnin_predictor = lambda obs: model.predict(obs, deterministic=True)[0]
        for context in range(len(c.CONTEXTS[split])):
            obs, _ = env.reset(seed=0, options=dict(skill=0, context=context))
            prefix = []
            while env.steps < 15:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, failed, _, info = env.step(action)
                assert not failed
                prefix.append(c.row(env, info['target'], reward, failed))
            saved = next(x for x in final['last'][split]['cases'] if x['skill']==0 and x['context']==context)
            np.testing.assert_array_equal(prefix, saved['samples'][:10])
            np.testing.assert_array_equal(env.burnin_trace, saved['burnin'])
            state = copy.deepcopy(env.snapshot())
            v0 = value(model, obs)
            for name, dq, dv in variants:
                env.restore(copy.deepcopy(state))
                obs = env.observation()
                qstart = env.physical.position
                rewards, values, speeds, trace = [], [], [], []
                clipped = 0
                failed_any = False
                while not env.done:
                    values.append(value(model, obs))
                    action, _ = model.predict(obs, deterministic=True)
                    requested = np.asarray(action)+np.array([dq/(2*.010), dv/(2*c.TARGET_SCALE[1])])
                    clipped += int(np.any((requested < 0)|(requested > 1)))
                    action = requested.clip(0, 1)
                    obs, reward, failed, _, info = env.step(action)
                    failed_any |= failed
                    rewards.append(reward)
                    speeds.append(env.physical.velocity)
                    trace.append(c.row(env, info['target'], reward, failed))
                values.append(0. if failed_any else value(model, obs))
                assert abs(values[0]-v0) < 1e-12
                rewards, values = np.asarray(rewards), np.asarray(values)
                deltas = rewards+.99*values[1:]-values[:-1]
                gae = 0.
                for delta in deltas[::-1]:
                    gae = float(delta+.99*.95*gae)
                finite_return = float(np.sum(rewards*.99**np.arange(len(rewards))))
                if dq==0 and dv==0:
                    np.testing.assert_array_equal(trace, saved['samples'][10:])
                    exact_replays += 1
                results.append(dict(split=split, context=context, q0_mm=saved['q0_mm'],
                    factor=name, dq_mm=dq*1000, dv_mm_s=dv*1000, failed=failed_any,
                    clipped_actions=clipped, steps=len(trace),
                    v_rmse_mm_s=float(1000*np.sqrt(np.mean(np.square(speeds)))),
                    v_mean_mm_s=float(1000*np.mean(speeds)),
                    drift_mm=float(1000*(env.physical.position-qstart)),
                    reward_mean=float(rewards.mean()), finite_discounted_return=finite_return,
                    V0=values[0], Vend=values[-1], terminal_bootstrap=.99**len(rewards)*values[-1],
                    bootstrapped_return_advantage=float(finite_return+.99**len(rewards)*values[-1]-v0),
                    frozen_TD_lambda_advantage=gae, rewards=rewards.tolist(), values=values.tolist(),
                    samples=trace))
                c.write(out/'physical_partial.json', results)
        env.close()
    return dict(cases=results, exact_zero_branch_replays=exact_replays,
                transitions=sum(r['steps'] for r in results))


def stored_rollouts(run):
    groups = {(mode, context): [] for mode in (0, 1) for context in range(3)}
    all_pairs = []
    max_gae_error = 0.
    bootstrap_rows = 0
    count = 0
    files = sorted(run.glob('rollout_*.npz'))[-8:]
    for path in files:
        with np.load(path) as a:
            rows = a['rows']
            obs = a['observations'].reshape(len(rows), -1)
            actions = a['actions'].reshape(len(rows), -1)
            rewards, values, advantage = (a[k].ravel() for k in ('rewards', 'values', 'advantages'))
            starts = a['episode_starts'].ravel()
            carry = None
            for i in range(len(rows)-2, -1, -1):
                # Native SB3 uses vector float32 deltas and an unrounded carry;
                # saved next-advantages are rounded and cannot replace that carry.
                nonterminal = 1.-starts[i+1:i+2]
                if nonterminal[0] == 0:
                    carry = np.zeros(1, dtype=np.float64)
                if carry is None:
                    continue  # The right rollout edge has an unavailable bootstrap.
                delta = rewards[i:i+1]+.99*values[i+1:i+2]*nonterminal-values[i:i+1]
                carry = delta+.99*.95*nonterminal*carry
                error = abs(advantage[i]-np.float32(carry[0]))
                max_gae_error = max(max_gae_error, float(error))
                count += 1
            physical_reward = rows[:, 4]-10*rows[:, 5]
            altered = np.abs(rewards-physical_reward.astype(rewards.dtype))>1e-6
            bootstrap_rows += int(altered.sum())
            # Timeout bootstrap additions must not be interpreted as physical style reward.
            for i in np.flatnonzero(altered):
                assert rows[i, 8] == (25 if rows[i, 10] else 45) and not rows[i, 5]
            for i in np.flatnonzero(rows[:, 6]==0):
                mode, context = int(rows[i, 10]), int(rows[i, 7])
                groups[(mode, context)].append(dict(v_mm_s=float(rows[i, 1]*1000),
                    q_mm=float(rows[i, 0]*1000), reward=float(rows[i, 4]),
                    advantage=float(advantage[i]), V=float(values[i]),
                    dq_action_mm=float((2*actions[i, 0]-1)*10),
                    v_target_mm_s=float(rows[i, 3]*1000), step=int(rows[i, 8])))
            # Within-block score of each action uses that block's actual pre-update V(s).
            assert obs.shape[1] == 60
    assert max_gae_error < 1e-10, max_gae_error
    output = []
    for (mode, context), rows in groups.items():
        if not rows:
            continue
        v = np.array([r['v_mm_s'] for r in rows])
        reward = np.array([r['reward'] for r in rows])
        advantage = np.array([r['advantage'] for r in rows])
        output.append(dict(reference_start=bool(mode), context=context, count=len(rows),
            mean_v_mm_s=float(v.mean()), rmse_v_mm_s=float(np.sqrt(np.mean(v*v))),
            physical_reward_mean=float(reward.mean()), advantage_mean=float(advantage.mean()),
            fraction_abs_v_below={str(t): float((abs(v)<=t).mean()) for t in (.2, .5, 1., 3.)},
            corr_abs_v_reward=mean_corr(abs(v), reward),
            corr_abs_v_advantage=mean_corr(abs(v), advantage), samples=rows))
        all_pairs += rows
    return dict(files=[str(p) for p in files], gae_pairs_checked=count,
        max_gae_recursion_error=max_gae_error, timeout_bootstrap_rows=bootstrap_rows, groups=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=c.ROOT/'runs/five_hold_audit/H01')
    parser.add_argument('--reuse-physical', type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Preserve the previous audit attempt')
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    lower, identity = c.load_lower()
    model, loaded, meta = c.load(CHECKPOINT, lower, identity)
    data = c.read_data()
    final = json.loads((CHECKPOINT.parent/'final.json').read_text())
    original = [c.parameter_hash(x) for x in (model.policy, model.discriminator, lower.policy)]
    config = dict(study='FIVE-HOLD-REWARD-AUDIT-01', version='1.0',
        protocol_sha=c.sha256(PROTOCOL), source_sha=c.sha256(Path(__file__)),
        checkpoint_sha=c.sha256(CHECKPOINT), data_sha=c.sha256(c.DATA), frozen_model_hashes=original,
        parent_contract=meta['contract'], optimizer_updates=0)
    if args.reuse_physical:
        prior = json.loads((args.reuse_physical/'protocol.json').read_text())
        for key in ('study', 'version', 'protocol_sha', 'checkpoint_sha', 'data_sha', 'frozen_model_hashes', 'parent_contract'):
            assert prior[key] == config[key], key
        config['reused_physical'] = {str(args.reuse_physical/name): c.sha256(args.reuse_physical/name)
            for name in ('protocol.json', 'source.py', 'D_sensitivity.json', 'physical.json')}
    c.write(out/'protocol.json', config)
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    (out/'protocol.md').write_bytes(PROTOCOL.read_bytes())
    result = (json.loads((args.reuse_physical/'D_sensitivity.json').read_text())
              if args.reuse_physical else sensitivity(model, data, final))
    c.write(out/'D_sensitivity.json', result)
    print('D_SENSITIVITY_COMPLETE', flush=True)
    physical = (json.loads((args.reuse_physical/'physical.json').read_text())
                if args.reuse_physical else probes(model, loaded.dataset, lower, identity, data, final, out))
    assert physical['exact_zero_branch_replays'] == 7 and len(physical['cases']) == 77
    c.write(out/'physical.json', physical)
    print('PHYSICAL_PROBES_COMPLETE', flush=True)
    stored = stored_rollouts(CHECKPOINT.parent)
    c.write(out/'stored_GAE.json', stored)
    assert [c.parameter_hash(x) for x in (model.policy, model.discriminator, lower.policy)] == original
    loaded.close()
    c.write(out/'summary.json', dict(status='complete', optimizer_updates=0, frozen_hashes_unchanged=True,
        native_zero_branch_replays=physical['exact_zero_branch_replays'],
        physical_cases=len(physical['cases']), physical_transitions=physical['transitions'],
        gae_pairs_checked=stored['gae_pairs_checked'], max_gae_error=stored['max_gae_recursion_error']))
    hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in out.rglob('*') if p.is_file() and p.name!='integrity.json'}
    c.write(out/'integrity.json', hashes)
    print('AUDIT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
