"""Read-only tempo ranking of kinematic reference windows, not a policy test."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES, HISTORY_TIMES, features
from myo.vertical_calm_tempo import load_tempo, tempo_bank
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'controller.zip'
    shutil.copyfile(args.controller, path)
    shutil.copyfile(Path(str(args.controller)+'.metadata.json'), Path(str(path)+'.metadata.json'))
    model, env, metadata = load_tempo(path)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    cases = []
    times = np.arange(1, 101)*.02
    for split in ('train', 'validation'):
        for fast in tempo_bank(0, split)['tasks'][7:]:
            reference = torch.tensor(features(fast, CLIP_TIMES)[None])
            code = model.policy.mlp_extractor.encoder(reference)
            variants = []
            for factor in (1., 2., 3.):
                motion = replace(fast, duration_s=fast.duration_s*factor)
                histories = np.stack([features(motion, t-HISTORY_TIMES[-1]+HISTORY_TIMES) for t in times])
                logits = model.discriminator(torch.tensor(histories), code.expand(len(times), -1)).flatten()
                rewards = (2*F.softplus(logits)).clamp(max=20).numpy()
                active = times <= fast.duration_s*2+1e-9
                variants.append(dict(duration_factor=factor, duration_s=motion.duration_s,
                    full_mean_reward=float(rewards.mean()), active_union_mean_reward=float(rewards[active].mean()),
                    native_discounted_reward=float(np.dot(.99**np.arange(len(times)), rewards)),
                    rewards=rewards.tolist()))
            case = dict(split=split, task=fast.name, variants=variants,
                full_prefers_fast=variants[0]['full_mean_reward'] > variants[1]['full_mean_reward'],
                active_prefers_fast=variants[0]['active_union_mean_reward'] > variants[1]['active_union_mean_reward'])
            cases.append(case)
            print(split, fast.name, 'full', [round(v['full_mean_reward'], 4) for v in variants],
                  'active', [round(v['active_union_mean_reward'], 4) for v in variants], flush=True)
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=metadata['checkpoint_sha256'],
        trained_steps=model.num_timesteps, cases=cases, training_updates=0, weights_unchanged=True,
        caveat='Synthetic q/v windows with fixed fast-reference code; no simulated state supplied to the policy. '
               'Ranking diagnoses the reward, not physical realizability or policy convergence. No final test used.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    env.close()


if __name__ == '__main__':
    main()
