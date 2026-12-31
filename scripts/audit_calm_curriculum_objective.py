"""Compare native skill execution with a feasible reference-tracking control.

Both behaviors receive the same current CALM code and frozen discriminator.
The old non-adversarial hierarchy is only a physical positive control; none
of its codes/actions become labels or commands for the CALM policy.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_hierarchy import load_training_high
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_curriculum import load_curriculum
from myo.vertical_hierarchy import Executor
from myo.vertical_motion_ppo import parameter_hash
from evaluate_calm_lower_clips import evaluate_clips


class PhysicalControl:
    def __init__(self, actor, calm):
        self.actor, self.calm = actor, calm
        self.policy = actor.policy
        self.executor = Executor(actor.executor_bundle)
        self.curriculum_stage = calm.curriculum_stage
        self.coverage_settings = calm.coverage_settings
        self.exploration_settings = calm.exploration_settings

    def get_env(self):
        return self.actor.get_env()

    def bind(self, env):
        self.env = env
        env.reward_evaluator = self.calm.style_reward

    def predict(self, obs, deterministic=True):
        tick = round(self.env.physical.time/.02)
        if tick % 5 == 0:
            q, v = self.env.motion.reference(self.env.physical.time)
            upper = np.r_[obs[:12], q/.1, v/.5].astype(np.float32)
            action, _ = self.actor.predict(upper, deterministic=True)
            self.code = self.executor.code(action)
        return self.executor.excitation(obs[:12], self.code), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, required=True)
    parser.add_argument('--stand', type=Path, default=Path('runs/ase_vertical/stand.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    calm, _, metadata = load_curriculum(args.controller)
    manifest = json.loads(args.stand.read_text())
    control_path = Path(manifest['controller'])
    if hashlib.sha256(control_path.read_bytes()).hexdigest() != manifest['checkpoint_sha256']:
        raise ValueError('Physical positive control identity mismatch')
    actor, _, _ = load_training_high(control_path)
    control = PhysicalControl(actor, calm)
    networks = (calm.policy, calm.discriminator, actor.policy, control.executor.policy)
    hashes = tuple(parameter_hash(network) for network in networks)
    results, traces, pairs = {}, {}, []
    try:
        for split in ('train', 'validation'):
            results[split] = {}
            raw = {}
            for label, model in (('calm', calm), ('physical_control', control)):
                result, recording = evaluate_clips(model, split)
                results[split][label] = result
                raw[label] = recording
                traces.update({f'{label}_{key}': value for key, value in recording.items()})
            for i, case in enumerate(results[split]['calm']['cases']):
                key = f'{split}_True_{i}_0'
                candidate, reference = raw['calm'][key], raw['physical_control'][key]
                np.testing.assert_array_equal(candidate[:, 0], reference[:, 0])
                np.testing.assert_array_equal(candidate[:, 3:5], reference[:, 3:5])
                gamma = float(calm.gamma)
                discounts = gamma**np.arange(len(candidate))
                desired_active = np.abs(candidate[:, 4]) > .001
                scores = {}
                for label, trace in (('calm', candidate), ('physical_control', reference)):
                    scores[label] = dict(
                        mean_reward=float(trace[:, 5].mean()),
                        discounted_return=float(discounts @ trace[:, 5]),
                        active_reward_mean=(float(trace[desired_active, 5].mean())
                                            if desired_active.any() else None))
                pairs.append(dict(split=split, task=case['task']['name'],
                    moving=case['moving_clip'], calm_passed=case['phase_free_passed'],
                    control_passed=results[split]['physical_control']['cases'][i]['phase_free_passed'],
                    scores=scores))
            print(split, {label: (r['passed'], r['moving_passed'])
                          for label, r in results[split].items()}, flush=True)
        assert hashes == tuple(parameter_hash(network) for network in networks)
        args.output.mkdir(parents=True)
        write_json(args.output/'summary.json', dict(
            results=results, pairs=pairs, weights_unchanged=True,
            controller_sha256=metadata['checkpoint_sha256'],
            positive_control_sha256=manifest['checkpoint_sha256'],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            gamma=float(calm.gamma),
            protocol='native equilibrium reset; same fixed canonical CALM code and D; mean actions; '
                     'old hierarchy observes desired q/v only as a physical positive control; no training'))
        np.savez_compressed(args.output/'traces.npz', **traces)
    finally:
        calm.get_env().close()
        actor.get_env().close()


if __name__ == '__main__':
    main()
