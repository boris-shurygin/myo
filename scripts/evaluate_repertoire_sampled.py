"""Diagnostic sampled execution of selected uppers; no selection or training."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from myo import vertical_repertoire_upper as upper
from myo.vertical_motion_ppo import parameter_hash


class SampledExecution:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict(self, observation, deterministic=True):
        return self.model.predict(observation, deterministic=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/calm_aggregate/upper_study'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(1); result = {}
    for name in ('expanded50', 'original9'):
        model, env, _ = upper.load(args.root/name/'best.zip')
        before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
        result[name] = {}
        for split in ('train', 'validation'):
            rows = []
            for seed in (0, 1, 2):
                torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
                panel = upper.evaluate(SampledExecution(model), split)
                rows.append(dict(seed=seed, **panel))
            assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
            result[name][split] = dict(frozen_verified=True, runs=rows,
                mean_passed=float(np.mean([r['passed'] for r in rows])),
                mean_rmse_m=float(np.mean([r['scored_rmse_m'] for r in rows])),
                note='three fixed-seed evaluations; sampled UPPER, mean LOWER; not model selection')
        model.get_env().close()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
