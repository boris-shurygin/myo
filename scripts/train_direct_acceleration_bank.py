"""Start/resume the planned bank stage while retaining all consumed experience."""
import argparse
import hashlib
import json
from pathlib import Path

from myo import vertical_direct_acceleration as direct
from myo import vertical_direct_acceleration_narrow as narrow
from scripts import train_direct_acceleration_style as runner


def load_parent_with_ledger(path,loader):
    model,env,meta = loader(path,resume=True)
    summary = json.loads((path.parent/'summary.json').read_text())
    consumed = summary['trained_steps']
    if consumed<meta['trained_steps']:
        raise ValueError('Consumed motor experience cannot precede chosen weights')
    model.warm_start_origin = dict(parent_sha256=meta['checkpoint_sha256'],
        weight_steps=meta['trained_steps'],consumed_motor_steps=consumed)
    model.num_timesteps = consumed
    return model,env,meta


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--parent',type=Path)
    group.add_argument('--resume',type=Path)
    parser.add_argument('--predictor',type=Path,default=Path('runs/body_predictor/best.pt'))
    args = parser.parse_args()
    source = args.parent or args.resume
    schema = json.loads(Path(str(source)+'.metadata.json').read_text())['contract']['schema']
    experiment = narrow if schema==narrow.SCHEMA else direct
    original_load = experiment.load
    original_fresh = runner.fresh_study

    def load(path, *, resume=False):
        if args.parent is not None and Path(path)==args.parent and resume:
            return load_parent_with_ledger(args.parent,original_load)
        return original_load(path,resume=resume)

    def fresh(model,dataset,parent=None):
        study = original_fresh(model,dataset,parent)
        if experiment is narrow:
            study['run_id'] = 'ADS02-L1'
        study['warm_start_origin'] = model.warm_start_origin
        study['bank_launcher_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return study

    experiment.load = load
    runner.fresh_study = fresh
    runner.e = experiment
    runner.main(args)
