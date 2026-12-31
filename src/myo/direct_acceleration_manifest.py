"""Expanded dependency/input metadata for the source-pinned direct lower."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from . import vertical_direct_acceleration as direct
from .vertical_muscles import VerticalConfig, VerticalMuscles

ROOT = Path(__file__).parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def reference_hashes():
    return [hashlib.sha256(np.asarray(s.features(),np.float32).tobytes()).hexdigest()
            for s in (*direct.native.skills(),*direct.short.skills())]


def versions():
    import torch, mujoco, gymnasium, stable_baselines3
    return dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
        mujoco=mujoco.__version__,gymnasium=gymnasium.__version__,stable_baselines3=stable_baselines3.__version__)


def write_manifest(root, contract=None):
    if contract is None:
        contract = json.loads((root/'protocol.json').read_text())['contract']
    paths = [Path(__file__),ROOT/'scripts/train_direct_acceleration_bank.py',
        *(ROOT/'src/myo'/f'{name}.py' for name in (
            'vertical_acceleration_calm','vertical_acceleration_protocol','shared_vertical',
            'train_vertical_hierarchy','train_vertical_ppo','body_predictor','fatigue'))]
    plant = VerticalMuscles(VerticalConfig(variant=4))
    names = plant.contract()['state_names']+['previous_excitation/upper','previous_excitation/lower']
    names += ['reference_mean_acceleration_0_20ms/.1','reference_mean_acceleration_40_60ms/.1',
              'reference_mean_acceleration_80_100ms/.1']
    manifest = dict(schema='myo.direct_acceleration_expanded.v1',contract_sha256=digest(contract),
        captured_after_start=True,observation_names=names,reference_features_sha256=reference_hashes(),
        observation_transform='(physical_SI_value-offset)/scale; final float32',
        observation_arithmetic='state[0:10] float32 before normalization; previous/goals float64',
        observation_offsets=[0.,0.,.48,.48,*([.5]*8),0.,0.,0.],
        observation_scales=[.1,.5,.1,.1,*([.5]*8),.1,.1,.1],
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        versions=versions())
    if len(names)!=15:
        raise ValueError('Expanded observation order must contain15 entries')
    path = root/'extended_contract.json'
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def load_checked(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    individual = Path(str(path)+'.extended.json')
    manifest = json.loads((individual if individual.exists() else path.parent/'extended_contract.json').read_text())
    if manifest['contract_sha256']!=digest(meta['contract']):
        raise ValueError('Expanded model contract mismatch')
    if manifest['versions']!=versions():
        raise ValueError('Expanded checkpoint package versions changed')
    for relative,expected in manifest['source_hashes'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Additional model dependency changed: {relative}')
    if reference_hashes()!=manifest['reference_features_sha256']:
        raise ValueError('Expanded acceleration references changed')
    if 'checkpoint_sha256' in manifest and manifest['checkpoint_sha256']!=meta['checkpoint_sha256']:
        raise ValueError('Expanded checkpoint identity mismatch')
    if meta['contract']['schema'].endswith('narrow.v1'):
        from .vertical_direct_acceleration_narrow import load
    else:
        load = direct.load
    return load(path,resume=resume)


def seal(root):
    manifest = json.loads((root/'extended_contract.json').read_text())
    for path in root.glob('*.zip'):
        meta = json.loads(Path(str(path)+'.metadata.json').read_text())
        if digest(meta['contract'])!=manifest['contract_sha256']:
            raise ValueError('Cannot seal a checkpoint from another contract')
        one = dict(manifest,checkpoint_sha256=meta['checkpoint_sha256'])
        Path(str(path)+'.extended.json').write_text(json.dumps(one,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seal',action='store_true')
    args = parser.parse_args()
    write_manifest(args.root)
    if args.seal:
        seal(args.root)
