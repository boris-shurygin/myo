"""One native reference with an explicit preview of the same known acceleration goal."""
from myo import vertical_acceleration_native_preview as experiment
import train_acceleration_native_single as runner


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reward',choices=('discriminator','direct'),default='direct')
    parser.add_argument('--predictor',type=Path,default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--maximum-steps',type=int,default=262144)
    parser.add_argument('--resume',type=Path)
    runner.experiment=experiment
    runner.run(parser.parse_args())
