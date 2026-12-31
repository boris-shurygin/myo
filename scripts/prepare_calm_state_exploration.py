"""Explicit, mean-preserving migration to error-dependent compact exploration."""
import argparse
from pathlib import Path

import torch

from myo.compact_state_exploration import configure_state_exploration
from myo.compact_velocity_reward import load_velocity_compact
from myo.vertical_calm_compact import save_compact
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model, env, meta = load_velocity_compact(args.controller, resume=True)
    before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    configure_state_exploration(model)
    model.progress['state_exploration_changes'][-1]['parent_sha256'] = meta['checkpoint_sha256']
    assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    save_compact(model, env, args.output)
    print(dict(steps=model.num_timesteps, near_concentration=model.policy.concentration_multiplier, far_concentration=1,
               near_error_m=.002, far_error_m=.004, weights_unchanged=True), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
