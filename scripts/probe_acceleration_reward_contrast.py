"""D-only counterfactual shifts of recorded noisy accelerations; no native rollout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_acceleration_fraction as base
from myo import vertical_acceleration_reward_ready as experiment


def run(args):
    torch.set_num_threads(1)
    model, _, metadata = experiment.load(args.checkpoint)
    rng = np.random.default_rng(731)
    ids = rng.choice(len(model.replay_h), min(args.samples, len(model.replay_h)), replace=False)
    h = torch.tensor(model.replay_h[ids]); refs = torch.tensor(model.replay_r[ids])
    target = base.expected_history(h, refs)
    canonical = torch.tensor(np.stack([s.features() for s in base.skills()]))
    skill_ids = (refs[:, None]-canonical[None]).square().sum(-1).argmin(-1)
    active = target[:, :3].square().mean(-1).sqrt()*base.ACC_SCALE >= .02
    gains = [0., .1, .25, .5, .75, 1., 1.25]
    rewards, errors = [], []
    with torch.no_grad():
        z = model.policy.mlp_extractor.encoder(refs)
        for gain in gains:
            candidate = h.clone()
            candidate[:, :3] += gain*target[:, :3]
            rewards.append(torch.nn.functional.softplus(model.discriminator(candidate, z)/20).mul(2).clamp(max=20))
            errors.append(((candidate[:, :3]-target[:, :3])*base.ACC_SCALE).square().mean(-1))
    rows = []
    for i, skill in enumerate(base.skills()):
        mask = active & (skill_ids == i)
        n = int(mask.sum())
        if not n:
            continue
        delta = (rewards[5]-rewards[0])[mask]
        rows.append(dict(skill=skill.name, samples=n,
            reward_mean=[float(r[mask].mean()) for r in rewards],
            acceleration_rmse_m_s2=[float(e[mask].mean().sqrt()) for e in errors],
            paired_delta_mean=float(delta.mean()), paired_delta_se=float(delta.std()/n**.5)))
    report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=metadata['checkpoint_sha256'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        native_steps=model.num_timesteps, gains=gains, quality=model.quality(), rows=rows,
        design='Shift recorded h by gain*reference, holding its observed noise and conditions; '
               'counterfactual windows, not physically simulated trajectories or policy updates')
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for row in rows:
        print(row['skill'], row['samples'], 'deltaR',round(row['paired_delta_mean'],5),
            'RMSE',round(row['acceleration_rmse_m_s2'][0],4),'->',round(row['acceleration_rmse_m_s2'][5],4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=2048)
    run(parser.parse_args())
