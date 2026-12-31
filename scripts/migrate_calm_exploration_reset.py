"""One-time explicit migration of this experiment's eight local checkpoints.

The original runner created a new VecEnv with no pending seed/options, then
never queued any. Preserve that known queue; retain original archives as .legacy.
No training or policy/D weight changes. Other experiments are intentionally rejected.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import contract
from myo.vertical_calm_coverage import CoverageSettings
from myo.vertical_calm_exploration import (ExplorationSettings, ExplorationCalmEnv,
    ExplorationCalmPPO, exploration_contract, save_exploration, load_exploration)
from myo.vertical_motion_ppo import parameter_hash

LEGACY_SOURCE = '8ba77f7f106caba1eb752835c863e5d7f7d98e690e9ec0c2143731a781fc7c03'
RUNS = ('control_8k', 'aligned_8k', 'concentrated_8k', 'combined_8k')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/calm_exploration'))
    args = p.parse_args()
    torch.set_num_threads(1)
    records = []
    for name in RUNS:
        directory = args.root/name
        summary_path = directory/'summary.json'
        summary = json.loads(summary_path.read_text())
        if summary.get('serialization_migration') or summary['initial_steps'] != 32768 or summary['seed'] != 0:
            raise ValueError('Not an unmigrated run from the known fresh-VecEnv protocol')
        per_run = []
        for filename in ('initial.zip', 'last.zip'):
            path = directory/filename
            meta = json.loads(Path(str(path)+'.metadata.json').read_text())
            config = meta['exploration_training']
            env = ExplorationCalmEnv(CoverageSettings(**config['coverage']['settings']),
                                     ExplorationSettings(**config['settings']))
            expected = contract(env, meta['contract']['predictor_identity'])
            expected['environment']['exploration_source_sha256'] = LEGACY_SOURCE
            if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
                raise ValueError('Legacy source/contract/checkpoint mismatch')
            model = ExplorationCalmPPO.load(path, env=env, device='cpu', force_reset=False)
            legacy_training = exploration_contract(model)
            legacy_training.pop('vector_reset_queue')
            legacy_training['source_sha256'] = LEGACY_SOURCE
            if (legacy_training != config or model.calm_contract != expected or
                parameter_hash(model.policy) != meta['policy_weights_sha256'] or
                parameter_hash(model.discriminator) != meta['discriminator_weights_sha256'] or
                model.num_timesteps != meta['trained_steps']):
                raise ValueError('Legacy training identity mismatch')
            saved = model.runtime_checkpoint
            env.restore(saved['environment']); model.bind(env)
            vector = model.get_env()
            vector._seeds = [None]; vector._options = [{}]
            vector.envs[0].needs_reset = env.done
            vector.envs[0].rewards = copy.deepcopy(saved['monitor_rewards'])
            random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng'])
            temporary = directory/(filename+'.migrated.zip')
            save_exploration(model, env, temporary)
            check, check_env, updated = load_exploration(temporary, resume=True)
            np.testing.assert_array_equal(check_env.observation(), env.observation())
            assert updated['policy_weights_sha256'] == meta['policy_weights_sha256']
            assert updated['discriminator_weights_sha256'] == meta['discriminator_weights_sha256']
            model.get_env().close(); check.get_env().close()
            backup = directory/(filename+'.legacy')
            if backup.exists():
                raise FileExistsError(backup)
            path.rename(backup)
            Path(str(path)+'.metadata.json').rename(Path(str(backup)+'.metadata.json'))
            temporary.rename(path)
            Path(str(temporary)+'.metadata.json').rename(Path(str(path)+'.metadata.json'))
            per_run.append(dict(path=str(path), original_sha256=meta['checkpoint_sha256'],
                migrated_sha256=updated['checkpoint_sha256'], weights_unchanged=True,
                original_source_sha256=LEGACY_SOURCE, pending_seeds=[None], pending_options=[{}]))
        summary['serialization_migration'] = per_run
        write_json(summary_path, summary)
        records.extend(per_run)
    write_json(args.root/'serialization_migration.json', dict(records=records))


if __name__ == '__main__':
    main()
