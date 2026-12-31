"""Explicit wider on-policy exploration for the jointly initialized repertoire."""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import shutil

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_tempo import load_tempo, save_tempo
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--concentration', type=float, default=1.)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, env, meta = load_tempo(args.controller, resume=True)
    progress = model.tempo_joint_progress
    previous = model.exploration_settings.concentration_multiplier
    if not 1 <= args.concentration < previous:
        raise ValueError('Require a wider supported Beta distribution')
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    obs = env.observation().copy(); physical = env.physical.state().copy()
    old = model.policy.get_distribution(torch.tensor(obs[None])).distribution
    mean, std = old.mean.clone(), old.stddev.clone()
    model.exploration_settings = replace(model.exploration_settings, concentration_multiplier=args.concentration)
    env.exploration = model.exploration_settings; model.install_exploration()
    new = model.policy.get_distribution(torch.tensor(obs[None])).distribution
    torch.testing.assert_close(new.mean, mean)
    assert (new.stddev > std).all()
    progress.update(phase='exploration_probe', exploration_used=True)
    progress['progress']['stale'] = 0
    change = dict(parent_sha256=meta['checkpoint_sha256'], trained_steps=model.num_timesteps,
        from_concentration=previous, to_concentration=args.concentration,
        mean_unchanged=True, weights_unchanged=True, physical_state_unchanged=True,
        mean=mean.flatten().tolist(), old_std=std.flatten().tolist(), new_std=new.stddev.flatten().tolist(),
        reason='Explicit early broad probe: fresh all9 repertoire remains0/9 under narrow inherited exploration; '
               'not an automatic plateau or a claim that the full budget was exhausted.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    progress.setdefault('explicit_migrations', []).append(change)
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    np.testing.assert_array_equal(env.observation(), obs)
    np.testing.assert_array_equal(env.physical.state(), physical)
    path = args.output/'initial.zip'; save_tempo(model, env, path)
    if progress['best_steps'] != model.num_timesteps:
        for suffix in ('', '.metadata.json'):
            shutil.copyfile(str(args.controller.parent/'best.zip')+suffix,
                            str(args.output/'best.zip')+suffix)
    restored, other, _ = load_tempo(path)
    assert before == (parameter_hash(restored.policy), parameter_hash(restored.discriminator))
    actual = restored.policy.get_distribution(torch.tensor(other.observation()[None])).distribution
    torch.testing.assert_close(actual.mean, new.mean, rtol=0, atol=0)
    torch.testing.assert_close(actual.stddev, new.stddev, rtol=0, atol=0)
    write_json(args.output/'migration.json', change)
    print(change, flush=True)
    model.get_env().close(); restored.get_env().close()


if __name__ == '__main__':
    main()
