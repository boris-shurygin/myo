"""Paired single-command intervention with the frozen policy's Beta continuation."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
from scipy.stats import t
import torch

from myo import vertical_five_skills_reference_start as c
from scripts.audit_five_hold_reward import CHECKPOINT, value


PROTOCOL = c.ROOT/'docs/five-hold-credit-protocol.md'


def interval(samples):
    a = np.asarray(samples)
    mean = float(a.mean())
    se = float(a.std(ddof=1)/np.sqrt(len(a)))
    half = float(t.ppf(.975, len(a)-1)*se)
    return dict(mean=mean, se=se, ci95=[mean-half, mean+half], positive_fraction=float((a>0).mean()))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=c.ROOT/'runs/five_hold_audit/CREDIT01')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Keep previous attempt')
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    lower, identity = c.load_lower()
    model, loaded, metadata = c.load(CHECKPOINT, lower, identity)
    assert model.concentration == 81
    original = [c.parameter_hash(x) for x in (model.policy, model.discriminator, lower.policy)]
    c.write(out/'protocol.json', dict(study='FIVE-HOLD-CREDIT-01', version='1.0',
        protocol_sha=c.sha256(PROTOCOL), source_sha=c.sha256(Path(__file__)),
        checkpoint_sha=c.sha256(CHECKPOINT), parent_contract=metadata['contract'],
        model_hashes=original, seeds=list(range(901, 917)), optimizer_updates=0))
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    (out/'protocol.md').write_bytes(PROTOCOL.read_bytes())
    data = c.read_data()
    final = json.loads((CHECKPOINT.parent/'final.json').read_text())
    cases = []
    for split, context in (('train', 0), ('train', 1), ('dev', 0)):
        env = c.control.SkillEnv(loaded.dataset, lower, identity, data, split)
        env.reward_evaluator = model.style_reward
        env.burnin_predictor = lambda obs: model.predict(obs, deterministic=True)[0]
        obs, _ = env.reset(seed=0, options=dict(skill=0, context=context))
        prefix = []
        while env.steps < 15:
            obs, reward, failed, _, info = env.step(model.predict(obs, deterministic=True)[0])
            assert not failed
            prefix.append(c.row(env, info['target'], reward, failed))
        saved = next(x for x in final['last'][split]['cases'] if x['skill']==0 and x['context']==context)
        np.testing.assert_array_equal(prefix, saved['samples'][:10])
        state = copy.deepcopy(env.snapshot())
        pairs = []
        for seed in range(901, 917):
            uniforms = np.random.default_rng(seed).uniform(size=(29, 2))
            pair = dict(seed=seed, branches=[])
            for dq in (0., .0002):
                env.restore(copy.deepcopy(state))
                obs = env.observation()
                rewards, values, speeds, actions = [], [], [], []
                clipped = 0
                failed_any = False
                for step in range(30):
                    values.append(value(model, obs))
                    dist = model.policy.get_distribution(torch.as_tensor(obs[None], dtype=torch.float32)).distribution
                    if step == 0:
                        action = dist.mean[0].numpy().copy()
                        action[0] += dq/(2*.010)
                    else:
                        action = betaincinv(dist.concentration1[0].numpy(),
                                           dist.concentration0[0].numpy(), uniforms[step-1])
                    clipped += int(np.any((action < 0)|(action > 1)))
                    action = action.clip(0, 1)
                    assert np.isfinite(action).all()
                    obs, reward, failed, _, _ = env.step(action)
                    failed_any |= failed
                    rewards.append(reward)
                    speeds.append(env.physical.velocity)
                    actions.append(action.tolist())
                    if env.done:
                        break
                assert not failed_any and len(rewards) == 30
                values.append(value(model, obs))
                rr, vv = np.asarray(rewards), np.asarray(values)
                delta = rr+.99*vv[1:]-vv[:-1]
                gae = float(np.sum(delta*(.99*.95)**np.arange(30)))
                carry = 0.
                for d in delta[::-1]:
                    carry = float(d+.99*.95*carry)
                assert abs(gae-carry)<1e-10
                pair['branches'].append(dict(dq_first_mm=dq*1000,
                    finite_return=float(np.sum(rr*.99**np.arange(30))), advantage=gae,
                    velocity_mse_mm2_s2=float(np.mean(np.square(1000*np.asarray(speeds)))),
                    clipped=clipped, rewards=rewards, values=values,
                    velocity_mm_s=(1000*np.asarray(speeds)).tolist(), actions=actions))
            assert pair['branches'][0]['values'][0] == pair['branches'][1]['values'][0]
            pairs.append(pair)
        deltas = {key: [p['branches'][1][key]-p['branches'][0][key] for p in pairs]
                  for key in ('finite_return', 'advantage', 'velocity_mse_mm2_s2')}
        base_std = float(np.std([p['branches'][0]['advantage'] for p in pairs], ddof=1))
        result = dict(split=split, context=context, q0_mm=saved['q0_mm'], pairs=pairs,
            differences={key: interval(val) for key, val in deltas.items()},
            baseline_advantage_std=base_std,
            mean_advantage_effect_over_baseline_std=float(np.mean(deltas['advantage'])/base_std))
        cases.append(result)
        c.write(out/'cases.json', cases)
        print(json.dumps({key: val for key, val in result.items() if key!='pairs'}), flush=True)
        env.close()
    assert [c.parameter_hash(x) for x in (model.policy, model.discriminator, lower.policy)] == original
    loaded.close()
    c.write(out/'summary.json', dict(status='complete', pairs=48, branches=96,
        middle_transitions=2880, optimizer_updates=0, hashes_unchanged=True, clipped=0))
    c.write(out/'integrity.json', {str(p.relative_to(out)): c.sha256(p) for p in out.iterdir()
                                 if p.is_file() and p.name!='integrity.json'})


if __name__ == '__main__':
    main()
