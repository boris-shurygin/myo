"""Score a preserved physical skill and a forgetting policy with the same E/D."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_value import load_value
from myo.vertical_calm_rehearsal import load_rehearsal
from myo.vertical_motion_ppo import parameter_hash
from evaluate_calm_lower_clips import evaluate_clips


class PreservedControl:
    def __init__(self, actor, scorer):
        self.actor = actor; self.scorer = scorer; self.policy = actor.policy
        self.curriculum_stage = 0
        self.coverage_settings = scorer.coverage_settings
        self.exploration_settings = scorer.exploration_settings

    def get_env(self):
        return self.actor.get_env()

    def bind(self, env):
        env.reward_evaluator = self.scorer.style_reward

    def predict(self, observation, deterministic=True):
        return self.actor.predict(observation, deterministic=deterministic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preserved', type=Path, default=Path('runs/calm_value_protocol/stage0/ready.zip'))
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    preserved, _, pm = load_value(args.preserved)
    candidate, _, cm = load_rehearsal(args.candidate)
    hashes = tuple(parameter_hash(n) for n in (preserved.policy,candidate.policy,candidate.discriminator))
    original_stage = candidate.curriculum_stage
    control = PreservedControl(preserved, candidate)
    results, traces, pairs = {}, {}, []
    try:
        candidate.curriculum_stage = 0
        for split in ('train','validation'):
            results[split] = {}
            native = {}
            for label, model in (('candidate',candidate),('preserved',control)):
                result, recording = evaluate_clips(model,split)
                results[split][label] = result; native[label] = recording
                traces.update({label+'_'+k:v for k,v in recording.items()})
            for i,case in enumerate(results[split]['candidate']['cases']):
                key = f'{split}_True_{i}_0'
                a,b = native['candidate'][key],native['preserved'][key]
                np.testing.assert_array_equal(a[:,0],b[:,0])
                np.testing.assert_array_equal(a[:,3:5],b[:,3:5])
                scores = {}
                discounts = float(candidate.gamma)**np.arange(len(a))
                for label, trace in (('candidate',a),('preserved',b)):
                    scores[label] = dict(mean_reward=float(trace[:,5].mean()),
                        discounted_return=float(discounts@trace[:,5]),
                        tail_reward=float(trace[trace[:,0]>=1.,5].mean()))
                pairs.append(dict(split=split, task=case['task']['name'],
                    candidate_passed=case['phase_free_passed'],
                    preserved_passed=results[split]['preserved']['cases'][i]['phase_free_passed'],
                    scores=scores))
            print(split,{k:r['passed'] for k,r in results[split].items()},flush=True)
    finally:
        candidate.curriculum_stage = original_stage
        assert hashes == tuple(parameter_hash(n) for n in (preserved.policy,candidate.policy,candidate.discriminator))
        preserved.get_env().close(); candidate.get_env().close()
    args.output.mkdir(parents=True)
    write_json(args.output/'summary.json',dict(results=results,pairs=pairs,
        preserved_sha256=pm['checkpoint_sha256'],candidate_sha256=cm['checkpoint_sha256'],
        weights_unchanged=True,training_updates=0,
        protocol='Same current frozen E/D scores both native trajectories; old actor uses its own encoder '
                 'only for physical commands. No future targets or score changes enter actions.'))
    np.savez_compressed(args.output/'traces.npz',**traces)


if __name__ == '__main__':
    main()
