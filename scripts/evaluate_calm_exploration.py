"""Read-only sampled/mean development evaluation of strict exploration checkpoints."""
import argparse
from pathlib import Path

import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_exploration import load_exploration
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_coverage import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controllers', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    rows = []
    for path in args.controllers:
        model, env, meta = load_exploration(path)
        before = parameter_hash(model.policy), parameter_hash(model.discriminator)
        rows.append(dict(controller=str(path), checkpoint_sha256=meta['checkpoint_sha256'],
            sampled=evaluate(model), mean=evaluate(model, deterministic=True)))
        assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
        print(str(path), rows[-1]['sampled']['passed'], rows[-1]['mean']['passed'], flush=True)
        model.get_env().close()
    write_json(args.output, dict(rows=rows, weights_unchanged=True, final_test_opened=False))


if __name__ == '__main__':
    main()
