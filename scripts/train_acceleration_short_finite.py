"""Fresh short-skill PPO with terminal task completion and no timeout bootstrap."""
import argparse
from pathlib import Path

import train_acceleration_short as runner
from myo import vertical_acceleration_short_finite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--d-updates', type=int, default=16384)
    parser.add_argument('--maximum-steps', type=int, default=1048576)
    parser.add_argument('--smoke', action='store_true')
    runner.experiment = vertical_acceleration_short_finite
    runner.run(parser.parse_args())
