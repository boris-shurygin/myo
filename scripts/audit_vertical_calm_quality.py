"""Inspect conditional rewards on native held-out-policy episodes, without fitting."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import SCALES, catalog, features, HISTORY_TIMES
from myo.vertical_calm_timing import TimedCalmEnv
from myo.vertical_calm_quality import quality_bank, reward_metrics
from myo.vertical_motion_ppo import parameter_hash
from myo.vertical_hierarchy import Task
from train_vertical_calm_quality import load_quality


def audit_reference_failures(model):
    result = {}
    with torch.no_grad():
        for split in ('train', 'validation'):
            h, r, _, _, _, names = quality_bank(0, split, model.reward_quality)
            logit = model.discriminator(h, model.policy.mlp_extractor.encoder(r))
            result[split] = [{'task': name, 'samples': names.count(name),
                              'rejected': int((logit[torch.tensor([n == name for n in names])] <= 0).sum())}
                             for name in sorted(set(names))]
        holds = {s: [t for t in catalog(s) if t.family == 'hold'] for s in ('train', 'validation')}
        probes = []
        for v in holds['validation']:
            t = min(holds['train'], key=lambda task: abs(task.start_m-v.start_m))
            hz = torch.tensor(features(v, HISTORY_TIMES)[None])
            ht = torch.tensor(features(t, HISTORY_TIMES)[None])
            zv = model.policy.mlp_extractor.encoder(torch.tensor(features(v, np.arange(21)*.1)[None]))
            zt = model.policy.mlp_extractor.encoder(torch.tensor(features(t, np.arange(21)*.1)[None]))
            probes.append({'validation_q_mm': v.start_m*1000, 'nearest_train_q_mm': t.start_m*1000,
                           'code_distance': float((zv-zt).norm()),
                           'validation_h_validation_z': float(model.discriminator(hz, zv).item()),
                           'validation_h_train_z': float(model.discriminator(hz, zt).item()),
                           'train_h_validation_z': float(model.discriminator(ht, zv).item()),
                           'train_h_train_z': float(model.discriminator(ht, zt).item())})
    result['hold_counterfactual_logits'] = probes
    result['meaning'] = 'read-only reference/code combinations, not simulated interventions'
    return result


def audit_native(model, episodes=13):
    """The nearest reference window tests style compatibility, not phase tracking."""
    noise = torch.get_rng_state()
    h, r = [], []
    failures = 0
    try:
        for i in range(episodes):
            torch.manual_seed(40000+i)
            env = TimedCalmEnv(0, 'validation')
            env.reward_evaluator = model.style_reward
            obs, _ = env.reset(seed=40000+i)
            for _ in range(300):
                action, _ = model.predict(obs, deterministic=False)
                obs, _, failed, truncated, info = env.step(action)
                h.append(info['amp_history']); r.append(info['amp_reference'])
                if failed or truncated:
                    failures += int(failed)
                    break
            env.close()
    finally:
        torch.set_rng_state(noise)
    h, r = torch.tensor(np.array(h)), torch.tensor(np.array(r))
    scores, distances, reference_scores = [], [], []
    quality = model.reward_quality
    scale = torch.tensor(SCALES / np.array([quality.position_tolerance_m,
                                           quality.velocity_tolerance_m_s]), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(h), 256):
            hh, rr = h[start:start+256], r[start:start+256]
            native = F.interpolate(rr.reshape(-1, 21, 2).transpose(1, 2),
                                   size=101, mode='linear', align_corners=True)
            windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
            error = ((windows-hh.reshape(-1, 1, 10, 2))*scale).square().mean((-1, -2))
            distance, index = error.min(-1)
            nearest = windows[torch.arange(len(hh)), index].flatten(1)
            z = model.policy.mlp_extractor.encoder(rr)
            scores.append(model.discriminator(hh, z))
            reference_scores.append(model.discriminator(nearest, z))
            distances.append(distance.sqrt())
    score = torch.cat(scores); reference = torch.cat(reference_scores)
    distance = torch.cat(distances)
    reward = (2*F.softplus(score)).clamp(max=20)
    bad = distance > 2.
    good = distance <= .5
    bins = []
    for lower, upper in ((0., .5), (.5, 1.), (1., 2.), (2., 4.), (4., 8.), (8., float('inf'))):
        selected = (distance >= lower) & (distance < upper)
        bins.append({'distance_lower': lower, 'distance_upper': upper if np.isfinite(upper) else None,
                     'samples': int(selected.sum()),
                     'reward_mean': float(reward[selected].mean()) if selected.any() else None,
                     'logit_mean': float(score[selected].mean()) if selected.any() else None})
    return {'episodes': episodes, 'samples': len(h), 'failures': failures,
            'clear_bad_samples': int(bad.sum()), 'close_samples': int(good.sum()),
            'clear_bad_rejection': float((score[bad] < 0).float().mean()) if bad.any() else None,
            'reference_above_bad': float((reference[bad] > score[bad]).float().mean()) if bad.any() else None,
            'close_acceptance': float((score[good] > 0).float().mean()) if good.any() else None,
            'bad_reward_mean': float((2*F.softplus(score[bad])).clamp(max=20).mean()) if bad.any() else None,
            'reference_reward_mean': float((2*F.softplus(reference)).clamp(max=20).mean()),
            'reward_by_distance': bins,
            'logit_distance_correlation': float(np.corrcoef(score.numpy(), distance.numpy())[0, 1]),
            'distance_quantiles': torch.quantile(distance, torch.tensor([.05, .5, .95])).tolist(),
            'meaning': 'posthoc native sampled motion; reused validation task families, new noise40000+i; not final test'}


def audit_known_holds(model):
    """Same cold native state and RNG seeds, different known E(hold) commands."""
    noise = torch.get_rng_state()
    cases = []
    try:
        for split in ('train', 'validation'):
            for task in [t for t in catalog(split) if t.family == 'hold']:
                responses = []
                for seed in (50000, 50001, 50002):
                    torch.manual_seed(seed)
                    env = TimedCalmEnv(0, 'validation')
                    env.reward_evaluator = model.style_reward
                    env.reset(seed=seed, options={'task': asdict(Task('cold', 'hold', 0., 0.))})
                    env.condition = features(task, np.arange(21)*.1)
                    env.next_switch = 10**6
                    obs = env.observation()
                    rows = []; failed = False
                    for _ in range(300):
                        action, _ = model.predict(obs, deterministic=False)
                        obs, _, failure, truncated, _ = env.step(action)
                        rows.append((env.physical.position, env.physical.velocity))
                        if failure or truncated:
                            failed = bool(failure); break
                    tail = np.asarray(rows)[min(150, len(rows)//2):]
                    good = (abs(tail[:, 0]-task.start_m) <= .005) & (abs(tail[:, 1]) <= .03)
                    responses.append({'seed': seed, 'tail_q_mm': float(tail[:, 0].mean()*1000),
                                      'tail_rmse_mm': float(np.sqrt(np.mean((tail[:, 0]-task.start_m)**2))*1000),
                                      'passed': bool(not failed and good.mean() >= .9), 'failed': failed})
                    env.close()
                cases.append({'split': split, 'target_mm': task.start_m*1000, 'responses': responses})
    finally:
        torch.set_rng_state(noise)
    return {'cases': cases, 'meaning': 'native sampled policy, constant known hold codes; identical cold q=0 state and same three seeds, no rescue or teacher excitation'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, env, meta = load_quality(args.controller)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    result = {'checkpoint_sha256': meta['checkpoint_sha256'],
              'development': reward_metrics(model, quality_bank(0, 'validation', model.reward_quality), model.reward_quality),
              'reference_failures': audit_reference_failures(model),
              'native': audit_native(model), 'known_code_holds': audit_known_holds(model)}
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
