"""Initialize the existing task PPO over codes from a strict staged lower."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from myo.calm_staged_protocol import PHASES
from myo.calm_training_protocol import protocol_contract
from myo.compact_velocity_reward import VelocityCompactEnv
from myo.train_vertical_hierarchy import configure_gae
from myo.vertical_calm import CLIP_TIMES, features
from myo.vertical_calm_compact import make_compact, save_compact
from myo.vertical_calm_curriculum import curriculum_tasks
from myo.vertical_calm_tempo import tempo_bank
from myo.vertical_motion_ppo import parameter_hash
from train_calm_staged import load as load_staged


def bundle_from_staged(path, indices=(5, 1, 2)):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model, env, state = load_staged(path)
    try:
        meta = json.loads(Path(str(path)+'.metadata.json').read_text())
        skills = PHASES[state['phase']].skills
        bank = curriculum_tasks(0) if skills == 7 else tempo_bank(0,'train')['tasks']
        if len(indices) != 3 or len(set(indices)) != 3 or any(i < 0 or i >= len(bank) for i in indices):
            raise ValueError('Three distinct canonical train codes required')
        references = np.stack([features(bank[i], CLIP_TIMES) for i in indices])
        with torch.no_grad():
            codes = model.policy.mlp_extractor.encoder(torch.tensor(references)).numpy()
        return dict(parent_contract=meta['contract'], parent_sha256=meta['checkpoint_sha256'],
                    parent_policy_sha256=parameter_hash(model.policy),
                    parent_discriminator_sha256=parameter_hash(model.discriminator),
                    weights=copy.deepcopy(model.policy.state_dict()), value_settings=asdict(model.value_settings),
                    concentration=model.exploration_settings.concentration_multiplier,
                    chart=dict(kind='normalized_train_code_polyline', components=1,
                               indices=list(indices), references=[asdict(bank[i]) for i in indices],
                               knots=codes.tolist(), knot_coordinates=[0., .5, 1.],
                               fit='canonical TRAIN codes selected by read-only native audit',
                               mapping='piecewise linear adjacent code blend, then L2 normalize; no extrapolation'),
                    execution_mode='mean')
    finally:
        model.get_env().close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])


def prepare(lower, output, *, indices=(5,1,2), seed=0, learning_rate=3e-4):
    output = Path(output)
    if output.exists() or Path(str(output)+'.metadata.json').exists():
        raise FileExistsError(output)
    bundle = bundle_from_staged(lower, indices)
    env = VelocityCompactEnv(bundle, stage=0, velocity_scale_m_s=.02)
    model = make_compact(env, seed=seed, learning_rate=learning_rate, n_steps=1024)
    configure_gae(model,.95)
    # The fresh snapshot declares its intended existing runner, not prior training.
    runner = Path(__file__).with_name('train_calm_compact_upper_velocity.py')
    model.compact_runner_sha256 = hashlib.sha256(runner.read_bytes()).hexdigest()
    model.compact_monitor_sha256 = protocol_contract()['source_sha256']
    model.staged_lower_preparation = dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        lower_path=str(lower), lower_sha256=bundle['parent_sha256'], indices=list(indices),
        initialization='fresh upper actor/critic/RMSprop; immutable staged lower/E/predictor')
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        save_compact(model,env,output)
    finally:
        model.get_env().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lower', type=Path, default=Path('runs/calm_staged_normalized_extended/seed0/controller/best.zip'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--indices', type=int, nargs=3, default=(5,1,2))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    args = parser.parse_args(); torch.set_num_threads(1)
    prepare(args.lower,args.output,indices=tuple(args.indices),seed=args.seed,learning_rate=args.learning_rate)
    print('fresh task upper prepared; staged lower frozen; chart',args.indices,flush=True)


if __name__ == '__main__':
    main()
