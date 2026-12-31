"""Explicit one-shot wider exploration from a retained-skill tempo checkpoint."""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_tempo import load_tempo, save_tempo
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, env, metadata = load_tempo(args.controller, resume=True)
    if model.exploration_settings.concentration_multiplier != 729.:
        raise ValueError('This migration is only729->81')
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    observation = env.observation().copy(); physical = env.physical.state().copy()
    old = model.policy.get_distribution(torch.tensor(observation[None])).distribution
    mean, std = old.mean.clone(), old.stddev.clone()
    model.exploration_settings = replace(model.exploration_settings, concentration_multiplier=81.)
    env.exploration = model.exploration_settings; model.install_exploration()
    new = model.policy.get_distribution(torch.tensor(observation[None])).distribution
    torch.testing.assert_close(new.mean, mean, rtol=1e-6, atol=1e-7)
    assert bool((new.stddev > std).all())
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    np.testing.assert_array_equal(env.observation(), observation)
    np.testing.assert_array_equal(env.physical.state(), physical)
    progress = model.tempo_progress
    progress.update(phase='exploration_probe', exploration_used=True)
    progress['progress']['stale'] = 0
    change = dict(parent_sha256=metadata['checkpoint_sha256'], trained_steps=model.num_timesteps,
        from_concentration=729., to_concentration=81., mean_unchanged=True,
        weights_unchanged=True, physical_state_unchanged=True,
        mean=mean.flatten().tolist(), old_std=std.flatten().tolist(), new_std=new.stddev.flatten().tolist(),
        reason='Explicit new probe after64k with0 fast passes; restore best retained7/7, not last regressed policy. '
               'Not the automatic4-stale trigger; full-history records are preserved.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    progress.setdefault('explicit_migrations', []).append(change)
    path = args.output/'initial.zip'; save_tempo(model, env, path)
    restored, other, _ = load_tempo(path)
    assert parameter_hash(restored.policy) == before[0]
    assert parameter_hash(restored.discriminator) == before[1]
    np.testing.assert_array_equal(other.observation(), observation)
    actual = restored.policy.get_distribution(torch.tensor(observation[None])).distribution
    torch.testing.assert_close(actual.mean, new.mean, rtol=0, atol=0)
    torch.testing.assert_close(actual.stddev, new.stddev, rtol=0, atol=0)
    write_json(args.output/'migration.json', change)
    print(change, flush=True)
    env.close(); other.close()


if __name__ == '__main__':
    main()
