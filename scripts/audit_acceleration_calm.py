"""Frozen D reward-versus-error audit; no physics rollout or weight update."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_calm as exp
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


def run(args):
    torch.set_num_threads(1)
    # The live runner may be saving last.zip. Accept only a coherent copy.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'model.zip'
        for _ in range(5):
            shutil.copy2(args.checkpoint, path)
            shutil.copy2(str(args.checkpoint)+'.metadata.json', str(path)+'.metadata.json')
            meta = json.loads(Path(str(path)+'.metadata.json').read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest() == meta['checkpoint_sha256']:
                break
        else:
            raise RuntimeError('Could not copy a coherent checkpoint')
        if meta['contract']['schema'] == 'myo.acceleration_calm_conditioned.v1':
            from myo import vertical_acceleration_conditioned
            model, _, _ = vertical_acceleration_conditioned.load(path)
            temperature = 20.
        elif meta['contract']['schema'] == 'myo.acceleration_calm_tempered.v1':
            from myo import vertical_acceleration_tempered
            model, _, _ = vertical_acceleration_tempered.load(path)
            temperature = vertical_acceleration_tempered.TEMPERATURE
        else:
            model, _, _ = exp.load(path)
            temperature = 1.
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    rows = []
    with torch.no_grad():
        for skill in exp.skills():
            for phase in (0., .1, .2, .3, .4, .6, .8, 1.2):
                base = torch.tensor(exp.real_history(skill, phase, 1.)[None])
                code = model.policy.mlp_extractor.encoder(torch.tensor(skill.features()[None]))
                for error in (-2., -1., -.5, -.2, -.05, 0., .05, .2, .5, 1., 2.):
                    h = base.clone(); h[:, :exp.HISTORY] += error/exp.ACC_SCALE
                    logit = float(model.discriminator(h, code))
                    rows.append(dict(skill=skill.name, phase_s=phase, error_m_s2=error,
                        logit=logit, reward=float(2*F.softplus(torch.tensor(logit)).clamp(max=10)),
                        actual_reward=float(2*F.softplus(torch.tensor(logit/temperature)).clamp(max=10)),
                        temperature20_reward=float(2*F.softplus(torch.tensor(logit/20.)).clamp(max=10))))
    grouped = {}
    for error in sorted({r['error_m_s2'] for r in rows}):
        selected = [r for r in rows if r['error_m_s2'] == error]
        grouped[str(error)] = dict(reward_mean=float(np.mean([r['reward'] for r in selected])),
            actual_reward_mean=float(np.mean([r['actual_reward'] for r in selected])),
            reward_median=float(np.median([r['reward'] for r in selected])),
            fraction_reward_below_1e_4=float(np.mean([r['reward'] < 1e-4 for r in selected])),
            temperature20_reward_mean=float(np.mean([r['temperature20_reward'] for r in selected])))
    active_profiles = []
    with torch.no_grad():
        codes = model.policy.mlp_extractor.encoder(torch.tensor(np.stack([s.features() for s in exp.skills()])))
        code_diagnostics = dict(norms=codes.norm(dim=-1).tolist(),
            min_pair_distance=float(torch.pdist(codes).min()),
            median_pair_distance=float(torch.pdist(codes).median()),
            singular_values=torch.linalg.svdvals(codes-codes.mean(0)).tolist())
        for skill in exp.skills():
            if skill.family == 'coast':
                continue
            h = torch.tensor(np.stack([exp.real_history(skill, float(p), 1.)
                for p in np.linspace(.04, skill.duration_s, 81)]))
            mask = h[:, :exp.HISTORY].square().mean(-1).sqrt() >= .2
            h = h[mask]
            refs = torch.tensor(np.repeat(skill.features()[None], len(h), axis=0))
            z = model.policy.mlp_extractor.encoder(refs)
            zero = h.clone(); zero[:, :exp.HISTORY] = 0.
            reverse = h.clone(); reverse[:, :exp.HISTORY] *= -1
            real = model.discriminator(h, z)
            stationary = model.discriminator(zero, z)
            opposite = model.discriminator(reverse, z)
            opposite_skill = next(s for s in exp.skills() if s.family == skill.family and
                                  s.duration_s == skill.duration_s and s.magnitude == -skill.magnitude)
            opposite_code = model.policy.mlp_extractor.encoder(torch.tensor(
                np.repeat(opposite_skill.features()[None], len(h), axis=0)))
            wrong_code = model.discriminator(h, opposite_code)
            reward = lambda x: (2*F.softplus(x/temperature)).clamp(max=20)
            active_profiles.append(dict(skill=skill.name, count=len(h),
                target_beats_zero=float((real > stationary).float().mean()),
                target_beats_reverse=float((real > opposite).float().mean()),
                correct_beats_opposite_code=float((real > wrong_code).float().mean()),
                target_minus_zero_median=float((reward(real)-reward(stationary)).median()),
                target_reward_mean=float(reward(real).mean()), zero_reward_mean=float(reward(stationary).mean())))
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    write_json(args.output, dict(trained_steps=model.num_timesteps, checkpoint_sha256=meta['checkpoint_sha256'],
        frozen_weights_verified=True, actual_temperature=temperature, errors=grouped, rows=rows,
        active_profiles=active_profiles,
        encoder=code_diagnostics,
        meaning='constant signed acceleration bias on phase-aligned histories; counterfactual D field, not physical trajectories'))
    print(json.dumps(dict(steps=model.num_timesteps, errors=grouped, active_profiles=active_profiles), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
