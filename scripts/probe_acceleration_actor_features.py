"""Linear command probes at a fixed physical state; no policy or predictor training."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_acceleration_fraction as base
from myo import vertical_acceleration_reward_ready as experiment


def dataset(model, env, offset):
    obs, _ = env.reset(options=dict(skill=asdict(base.skills()[0]), context=(0., 0., 1.)))
    observations, labels, groups = [], [], []
    for i, skill in enumerate(base.skills()):
        for seconds in np.arange(-.2, 1.8, .02)+offset:
            x = obs.copy(); x[12:14] = (seconds/skill.duration_s, 1/skill.duration_s)
            x[14:] = skill.features()
            observations.append(x); groups.append(i)
            labels.append(float(base.interval(skill, x[12]+x[13]*.06, x[13]))/base.ACC_SCALE)
    x = torch.tensor(np.stack(observations)); extractor = model.policy.mlp_extractor
    with torch.no_grad():
        z = extractor.encode(x)
        private = extractor.actor_private(torch.cat((x[:, :14], z), -1))
        actor = extractor.forward_actor(x)
        mean = model.policy.get_distribution(x).distribution.mean
    return dict(private=private.numpy().astype(np.float64), actor=actor.numpy().astype(np.float64),
                target=np.asarray(labels), groups=np.asarray(groups), command_mean=mean.numpy())


def run(args):
    torch.set_num_threads(1)
    model, env, metadata = experiment.load(args.checkpoint)
    train, dev = dataset(model, env, 0.), dataset(model, env, .0073)
    rows = []
    for name in ('private', 'actor'):
        x, target = train[name], train['target']
        center, scale = x.mean(0), np.maximum(x.std(0), 1e-7)
        a = np.c_[(x-center)/scale, np.ones(len(x))]
        b = np.c_[(dev[name]-center)/scale, np.ones(len(dev[name]))]
        for ridge in (1e-6, 1e-4, 1e-2):
            penalty = np.eye(a.shape[-1])*ridge; penalty[-1, -1] = 0.
            coefficients = np.linalg.solve(a.T@a+penalty, a.T@target)
            predicted = b@coefficients
            error = (predicted-dev['target'])*base.ACC_SCALE
            per_profile = []
            for i, skill in enumerate(base.skills()):
                active = (dev['groups'] == i) & (abs(dev['target'])*base.ACC_SCALE >= .02)
                if active.any():
                    per_profile.append(float(np.sqrt(np.mean(error[active]**2))/
                        np.sqrt(np.mean((dev['target'][active]*base.ACC_SCALE)**2))))
            row = dict(features=name, ridge=ridge, dev_rmse_m_s2=float(np.sqrt(np.mean(error**2))),
                worst_active_nrmse=max(per_profile),
                coefficient_norm_original_units=float(np.linalg.norm(coefficients[:-1]/scale)),
                per_profile_active_nrmse=per_profile)
            rows.append(row); print(name,ridge,round(row['dev_rmse_m_s2'],6),round(row['worst_active_nrmse'],4),flush=True)
    report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=metadata['checkpoint_sha256'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), rows=rows,
        design='Nine identical references; frozen actor, fixed q=v=0; command through60ms averaged20ms. '
               'Interleaved command times test functional interpolation, not physical episode generalization. '
               'Only a separate ridge readout is fitted; no policy weights or native state trajectories updated.')
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
