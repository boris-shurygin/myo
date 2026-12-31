"""Staged lower PPO with phase fractions; nine fixed reference profiles."""
import argparse
from pathlib import Path

import train_acceleration_conditioned as runner
from myo import vertical_acceleration_fraction


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--d-updates', type=int, default=8192)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--maximum-steps', type=int, default=0)
    runner.experiment = vertical_acceleration_fraction
    runner.run(parser.parse_args())
