"""Change only negative sampling, keeping the nine references and BCE fixed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import diagnose_acceleration_discriminator as diagnosis
from myo.train_vertical_ppo import write_json


def run(args):
    original_sample = diagnosis.sample
    # Independent stream preserves all original IDs/phases/rates/positive windows.
    jitter_rng = np.random.default_rng(args.seed+10000)

    def paired_near_sample(rng):
        ids, real, wrong = original_sample(rng)
        chosen = np.arange(0, len(ids), 2)
        # Same minimum offset and jitter as baseline; upper offset 1 instead of 4.
        perturb = jitter_rng.choice([-1., 1.], (len(chosen), 1))*jitter_rng.uniform(.25, 1., (len(chosen), 1))
        perturb = perturb+jitter_rng.normal(0., .1, (len(chosen), 3))
        wrong[chosen, :3] = real[chosen, :3]+torch.tensor(perturb, dtype=torch.float32)*real[chosen, 9:]
        return ids, real, wrong

    diagnosis.sample = paired_near_sample
    args.only = ['relative_phase_r1_0']
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'near_source.py').write_bytes(Path(__file__).read_bytes())
    try:
        diagnosis.run(args)
    finally:
        diagnosis.sample = original_sample
    path = args.output/'report.json'
    report = json.loads(path.read_text())
    report['negative_sampling_ablation'] = dict(replaced_fraction=.5,
        coherent_offset_range_m_s2=[.025, .1], jitter_std_m_s2=.01,
        remaining_half='unchanged baseline offsets/zero/reverse',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        positive_stream='identical IDs/phases/rates/masks to matched baseline',
        references='same nine, no new reference profiles')
    write_json(path, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/acceleration_calm/conditioned_seed0/last.zip'))
    parser.add_argument('--output', type=Path, default=Path('runs/acceleration_calm/d_fixed9_near_errors'))
    parser.add_argument('--updates', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())
