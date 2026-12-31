"""Read-only train-fitted intercept audit; does not change D or its PPO reward."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_exploration import load_exploration
from myo.vertical_calm_quality import quality_bank
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def logits(model, split):
    h, r, left, right, _, _ = quality_bank(0, split, model.reward_quality)
    z = model.policy.mlp_extractor.encoder(r)
    real = model.discriminator(h, z).numpy().astype(float)
    wrong = torch.cat([model.discriminator(h[left[i:i+1024]], z[right[i:i+1024]])
                       for i in range(0, len(left), 1024)]).numpy().astype(float)
    return real, wrong


def score(real, wrong, threshold):
    return dict(real_accuracy=float(np.mean(real > threshold)),
                wrong_accuracy=float(np.mean(wrong < threshold)),
                balanced_bce=float(.5*(np.logaddexp(0., threshold-real).mean()+
                                            np.logaddexp(0., wrong-threshold).mean())),
                feasible_85_interval=[float(np.quantile(wrong, .85)), float(np.quantile(real, .15))])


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
        real, wrong = logits(model, 'train')
        lo, hi = -100., 100.
        for _ in range(80):
            mid = (lo+hi)/2
            derivative = (1/(1+np.exp(np.clip(real-mid, -700, 700)))).mean()-\
                         (1/(1+np.exp(np.clip(mid-wrong, -700, 700)))).mean()
            if derivative > 0:
                hi = mid
            else:
                lo = mid
        threshold = (lo+hi)/2
        # Feasibility audit at the SAME 85%/85% criteria: pick the center of
        # the train-only admissible interval, never a validation optimum.
        lower, upper = np.quantile(wrong, .85), np.quantile(real, .15)
        feasible_threshold = float((lower+upper)/2) if lower <= upper else None
        vr, vw = logits(model, 'validation')
        row = dict(controller=str(path), checkpoint_sha256=meta['checkpoint_sha256'],
            threshold_fitted_train_only=threshold,
            train_before=score(real, wrong, 0.), train_after=score(real, wrong, threshold),
            validation_before=score(vr, vw, 0.), validation_after=score(vr, vw, threshold),
            train_feasible_threshold=feasible_threshold,
            train_at_feasible=score(real, wrong, feasible_threshold) if feasible_threshold is not None else None,
            validation_at_feasible=score(vr, vw, feasible_threshold) if feasible_threshold is not None else None,
            note='hypothetical constant logit shift; ranking unchanged; no weight/reward/threshold mutation')
        assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
        rows.append(row)
        print(json.dumps(row), flush=True)
        env.close()
    write_json(args.output, dict(rows=rows, weights_unchanged=True))


if __name__ == '__main__':
    main()
