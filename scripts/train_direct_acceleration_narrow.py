"""ADS02: same trainer and objective, only the native exploration schedule changes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from myo import vertical_direct_acceleration_narrow as experiment
from scripts import train_direct_acceleration_style as runner


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--predictor',type=Path,default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--parent',type=Path)
    args = parser.parse_args()
    original_fresh = runner.fresh_study

    def fresh(model,dataset,parent=None):
        study = original_fresh(model,dataset,parent)
        study['run_id'] = 'ADS02-L0' if dataset=='native' else 'ADS02-L1'
        document = Path('docs/direct-acceleration-noise-protocol.md')
        shutil.copy2(document,args.output/'noise-protocol.snapshot.md')
        study['noise_protocol_sha256'] = hashlib.sha256(document.read_bytes()).hexdigest()
        return study

    original_load = experiment.load

    def load_with_experience_ledger(path, *, resume=False):
        model,env,meta = original_load(path,resume=resume)
        if args.resume is not None and Path(path)==args.resume and resume:
            shutil.copy2(args.resume.parent/'noise-protocol.snapshot.md',args.output/'noise-protocol.snapshot.md')
        if args.parent is not None and Path(path)==args.parent and resume:
            total = json.loads((args.parent.parent/'summary.json').read_text())['trained_steps']
            model.warm_start_origin = dict(weight_steps=meta['trained_steps'],consumed_motor_steps=total)
            model.num_timesteps = total
        return model,env,meta

    runner.fresh_study = fresh
    experiment.load = load_with_experience_ledger
    runner.e = experiment
    runner.main(args)
