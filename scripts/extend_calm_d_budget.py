"""Explicitly extend the warm discriminator budget without resetting training."""
import argparse
from dataclasses import asdict, replace
import hashlib
from pathlib import Path

import torch

from myo import vertical_calm_preparation_value as preparation
from myo.train_vertical_ppo import write_json
from train_calm_normalized_staged import protocol


def extend(checkpoint, output, maximum_updates=32768):
    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists() or Path(str(output)+'.metadata.json').exists():
        raise FileExistsError(output)
    model, env, meta = preparation.load(checkpoint, resume=True)
    try:
        if model.preparation_protocol != protocol() or model.preparation_phase != 'warm':
            raise ValueError('Extension requires the unchanged normalized warm protocol')
        before = model.reward_quality
        if maximum_updates <= before.maximum_updates or maximum_updates % before.check_updates:
            raise ValueError('Use a larger limit in complete discriminator check intervals')
        after = replace(before, maximum_updates=maximum_updates)
        event = dict(schema='myo.calm_warm_d_budget_extension.v1',
                     source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     parent=str(checkpoint), parent_sha256=meta['checkpoint_sha256'],
                     steps=model.num_timesteps, phase='warm', before=asdict(before), after=asdict(after),
                     scope='warm fits and recovery; later phase budgets unchanged')
        model.reward_quality = after
        model.d_budget_extensions = [*getattr(model, 'd_budget_extensions', []), event]
        output.parent.mkdir(parents=True, exist_ok=True)
        preparation.save(model, env, output)
        # Provenance is also readable without unpickling the learned policy.
        write_json(Path(str(output)+'.extension.json'), event)
        return event
    finally:
        model.get_env().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--maximum-updates', type=int, default=32768)
    args = parser.parse_args()
    torch.set_num_threads(1)
    event = extend(args.checkpoint, args.output, args.maximum_updates)
    print('warm D limit', event['before']['maximum_updates'], '->',
          event['after']['maximum_updates'], 'at', event['steps'], 'native transitions', flush=True)


if __name__ == '__main__':
    main()
