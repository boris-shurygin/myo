"""Posthoc support/contrast audit of actual replay, never recomputing PPO returns."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import SCALES, features, HISTORY_TIMES, CLIP_TIMES
from myo.vertical_calm_quality import incompatible_pairs
from myo.vertical_calm_coverage import load_coverage, validation_tasks, CoverageCalmEnv
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mean-evaluation', action='store_true')
    p.add_argument('--native-episodes', type=int, default=0)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, env, meta = load_coverage(args.controller)
    weights = parameter_hash(model.policy), parameter_hash(model.discriminator)
    h, r = torch.tensor(model.replay_history), torch.tensor(model.replay_reference)
    distance, logits, reference_logits = [], [], []
    with torch.no_grad():
        for i in range(0, len(h), 256):
            hh, rr = h[i:i+256], r[i:i+256]
            native = F.interpolate(rr.reshape(-1, 21, 2).transpose(1, 2),
                                   size=101, mode='linear', align_corners=True)
            windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
            delta = (windows-hh.reshape(-1, 1, 10, 2))*torch.tensor(SCALES/[.005, .03])
            squared, index = delta.square().mean((-1, -2)).min(-1)
            z = model.policy.mlp_extractor.encoder(rr)
            nearest = windows[torch.arange(len(hh)), index].flatten(1)
            distance.extend(squared.sqrt().tolist())
            logits.extend(model.discriminator(hh, z).tolist())
            reference_logits.extend(model.discriminator(nearest, z).tolist())
    distance, logits, reference_logits = map(np.asarray, (distance, logits, reference_logits))
    reward = np.minimum(20., 2*np.logaddexp(0., logits))
    bins = []
    for lower, upper in ((0., .5), (.5, 1.), (1., 2.), (2., 4.), (4., 8.), (8., float('inf'))):
        mask = (distance >= lower) & (distance < upper)
        bins.append(dict(lower=lower, upper=upper if np.isfinite(upper) else None,
            samples=int(mask.sum()), reward_mean=float(reward[mask].mean()) if mask.any() else None,
            logit_mean=float(logits[mask].mean()) if mask.any() else None))
    bad = distance > 1.
    result = dict(checkpoint_sha256=meta['checkpoint_sha256'], steps=model.num_timesteps,
        samples=len(h), compatible_fraction=float(np.mean(distance <= 1.)),
        median_distance=float(np.median(distance)), reward_mean=float(reward.mean()),
        reward_below_1e_3_fraction=float(np.mean(reward < .001)),
        reward_at_ceiling_fraction=float(np.mean(reward >= 20.)),
        reward_by_distance=bins,
        nearest_reference_reward_mean=float(np.minimum(20., 2*np.logaddexp(0., reference_logits)).mean()),
        reference_above_bad=float(np.mean(reference_logits[bad] > logits[bad])) if bad.any() else None,
        note='Actual saved replay, scored POSTHOC by current E/D; not the rewards used in old PPO updates',
        source_weights_unchanged=weights == (parameter_hash(model.policy), parameter_hash(model.discriminator)))
    hh, rr, families = [], [], []
    for task in validation_tasks():
        for start in (0., .8, 1.6):
            for offset in (.12, .78, 1.54):
                hh.append(features(task, start+offset+HISTORY_TIMES))
                rr.append(features(task, start+CLIP_TIMES)); families.append(task.family)
    hh, rr = torch.tensor(np.array(hh)), torch.tensor(np.array(rr))
    with torch.no_grad():
        z = model.policy.mlp_extractor.encoder(rr)
        real = model.discriminator(hh, z)
        wrong_reference = rr.roll(41, 0)
        valid = incompatible_pairs(hh, wrong_reference, model.reward_quality)
        wrong = model.discriminator(hh, model.policy.mlp_extractor.encoder(wrong_reference))
        result['new_reference_panel'] = dict(samples=len(hh), incompatible_pairs=int(valid.sum()),
            acceptance=float((real > 0).float().mean()),
            ranking=float((real[valid] > wrong[valid]).float().mean()),
            family_acceptance={f: float((real[torch.tensor([g == f for g in families])] > 0).float().mean())
                               for f in sorted(set(families))},
            note='Reused development parameters, no checkpoint selection; exact kinematic references, not physical policy episodes')
    if args.mean_evaluation:
        from train_vertical_calm_coverage import evaluate
        result['mean_execution'] = evaluate(model, deterministic=True)
        if weights != (parameter_hash(model.policy), parameter_hash(model.discriminator)):
            raise RuntimeError('Read-only evaluation changed weights')
    if args.native_episodes:
        noise = torch.get_rng_state()
        training_mode = model.policy.training
        native_env = CoverageCalmEnv(model.coverage_settings)
        native_env.reward_evaluator = model.style_reward
        received, nh, nr = [], [], []
        failures = 0
        try:
            torch.manual_seed(88000)
            obs, _ = native_env.reset(seed=88000)
            for episode in range(args.native_episodes):
                for _ in range(300):
                    action, _ = model.predict(obs, deterministic=False)
                    obs, _, failed, done, info = native_env.step(action)
                    received.append(info['style_reward'])
                    nh.append(info['amp_history']); nr.append(info['amp_reference'])
                    if failed or done:
                        failures += int(failed); break
                if episode+1 < args.native_episodes:
                    obs, _ = native_env.reset()
            nh, nr = torch.tensor(np.array(nh)), torch.tensor(np.array(nr))
            nd = []
            with torch.no_grad():
                for i in range(0, len(nh), 256):
                    reference = F.interpolate(nr[i:i+256].reshape(-1, 21, 2).transpose(1, 2),
                                              size=101, mode='linear', align_corners=True)
                    windows = reference.unfold(-1, 10, 1).permute(0, 2, 3, 1)
                    delta = (windows-nh[i:i+256].reshape(-1, 1, 10, 2))*torch.tensor(SCALES/[.005, .03])
                    nd.extend(delta.square().mean((-1, -2)).min(-1).values.sqrt().tolist())
            received = np.asarray(received)
            result['fresh_policy'] = dict(episodes=args.native_episodes, samples=len(received),
                failures=failures, compatible_fraction=float(np.mean(np.array(nd) <= 1.)),
                median_distance=float(np.median(nd)), received_reward_mean=float(received.mean()),
                received_reward_below_1e_3=float(np.mean(received < .001)),
                note='Fresh sampled episodes on this training command distribution, fixed E/D, no optimizer updates')
        finally:
            native_env.close()
            torch.set_rng_state(noise)
            model.policy.set_training_mode(training_mode)
        if weights != (parameter_hash(model.policy), parameter_hash(model.discriminator)):
            raise RuntimeError('Fresh diagnostic changed weights')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result), flush=True)
    env.close()


if __name__ == '__main__':
    main()
