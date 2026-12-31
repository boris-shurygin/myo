"""Old lower weights on new reference inputs; native physics/order unchanged."""
import argparse
from pathlib import Path

import numpy as np
import torch

from myo.vertical_calm_tempo import load_tempo
from myo import vertical_calm_covered as expanded
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
        default=Path('runs/calm_staged_normalized_extended/seed0/controller/best.zip'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(1)
    model, env, meta = load_tempo(args.checkpoint)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    # Same state12/reference42 observation order, scales, native physical law,
    # timestep and excitation mapping. Only the requested reference is unseen.
    probe = expanded.ExpandedEnv('canonical')
    assert env.physical.contract() == probe.physical.contract()
    assert env.observation_space.shape == probe.observation_space.shape
    probe.close()
    result = expanded.evaluate(model, 'train')
    for case in result['cases']:
        if not np.isfinite(case['compatibility']):
            assert case['failed']
            case.update(compatibility=0., ended_before_scoring=True)
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    write_json(args.output, dict(checkpoint_sha256=meta['checkpoint_sha256'],
        trained_native_steps=model.num_timesteps, frozen_verified=True,
        new_reference_bank_sha256=expanded.bank()['sha256'], result=result,
        note='zero-shot canonical TRAIN50 references, deterministic mean; no new motor weights or upper training'))
    model.get_env().close()


if __name__ == '__main__':
    main()
