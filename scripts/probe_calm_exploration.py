"""Native frozen-policy probe of initial-state alignment and Beta concentration."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import SCALES
from myo.vertical_calm_coverage import load_coverage
from myo.vertical_calm_exploration import ExplorationCalmEnv, ExplorationSettings, ConcentratedBeta
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def collect(model, settings, episodes):
    model.policy.action_dist = ConcentratedBeta(2, settings.concentration_multiplier)
    env = ExplorationCalmEnv(model.coverage_settings, settings)
    model.bind(env)
    all_rows, initial_errors, stds, failures = [], [], [], 0
    for episode in range(episodes):
        torch.manual_seed(91000+episode)
        obs, _ = env.reset(seed=92000+episode)
        initial_errors.append(abs(env.physical.position-obs[12]*SCALES[0])*1000)
        rows, histories, refs = [], [], []
        for _ in range(300):
            dist = model.policy.get_distribution(torch.tensor(obs[None])).distribution
            stds.append(dist.stddev[0].numpy())
            action = dist.sample()[0].numpy()
            obs, _, failed, done, info = env.step(action)
            rows.append([env.physical.time, info['style_reward'], env.physical.velocity])
            histories.append(info['amp_history']); refs.append(info['amp_reference'])
            if failed or done:
                failures += int(failed); break
        h, r = torch.tensor(np.array(histories)), torch.tensor(np.array(refs))
        native = F.interpolate(r.reshape(-1, 21, 2).transpose(1, 2), size=101,
                               mode='linear', align_corners=True)
        windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
        delta = (windows-h.reshape(-1, 1, 10, 2))*torch.tensor(SCALES/[.005, .03])
        distance = delta.square().mean((-1, -2)).min(-1).values.sqrt().numpy()
        all_rows.append(np.c_[np.array(rows), distance])
    a = np.concatenate(all_rows)
    horizons = []
    for horizon in (.2, .6, 1., 6.):
        selected = a[:, 0] <= horizon+1e-9
        b = a[selected]
        horizons.append(dict(horizon_s=horizon, samples=len(b),
            compatible_fraction=float(np.mean(b[:, 3] <= 1.)),
            reward_below_1e3_fraction=float(np.mean(b[:, 1] < .001)),
            reward_mean=float(b[:, 1].mean()), median_distance=float(np.median(b[:, 3])),
            velocity_rms_mm_s=float(np.sqrt(np.mean(b[:, 2]**2))*1000)))
    env.close()
    return dict(settings=asdict(settings), episodes=episodes, failures=failures,
                initial_error_mean_mm=float(np.mean(initial_errors)),
                mean_action_std=np.mean(stds, axis=0).tolist(), horizons=horizons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path('runs/calm_coverage/coverage_32k/initial.zip'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, old, meta = load_coverage(args.parent)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    rows = []
    for aligned in (False, True):
        for concentration in (1., 9., 81.):
            row = collect(model, ExplorationSettings(aligned, concentration), args.episodes)
            rows.append(row)
            print(json.dumps(row), flush=True)
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    write_json(args.output, dict(parent_sha256=meta['checkpoint_sha256'],
        weights_unchanged=True, common_noise_seeds=True, reference_initial_phase='t=0 in all arms', rows=rows))
    old.close()


if __name__ == '__main__':
    main()
