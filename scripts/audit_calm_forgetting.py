"""Frozen E/actor substitutions to locate loss of earlier canonical skills."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_value import load_value
from myo.vertical_calm_curriculum import curriculum_bank
from myo.vertical_motion_ppo import parameter_hash
from train_calm_history import diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--stage', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    def load(path):
        metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
        if 'rehearsal_training' in metadata:
            from myo.vertical_calm_rehearsal import load_rehearsal
            return load_rehearsal(path)
        return load_value(path)
    before, _, mb = load(args.before)
    after, _, ma = load(args.after)
    old = copy.deepcopy(before.policy.state_dict())
    new = copy.deepcopy(after.policy.state_dict())
    hashes = parameter_hash(after.policy), parameter_hash(after.discriminator)
    stage = after.curriculum_stage
    results = {}
    codes = {}
    try:
        after.curriculum_stage = args.stage
        clips = torch.tensor(curriculum_bank(args.stage)['clips'])
        for label, state in (('before', old), ('after', new)):
            after.policy.load_state_dict(state)
            with torch.no_grad():
                codes[label] = after.policy.mlp_extractor.encoder(clips).numpy().copy()
        for e in ('before', 'after'):
            for actor in ('before', 'after'):
                estate = old if e == 'before' else new
                astate = old if actor == 'before' else new
                hybrid = {key:(estate if key.startswith('mlp_extractor.encoder.') else astate)[key]
                          for key in new}
                after.policy.load_state_dict(hybrid)
                label = f'encoder_{e}_actor_{actor}'
                results[label] = diagnostics(after)
                print(label, {s:(r['passed'], r['mean_position_rmse_mm'])
                              for s,r in results[label].items()}, flush=True)
    finally:
        after.policy.load_state_dict(new); after.curriculum_stage = stage
        assert hashes == (parameter_hash(after.policy), parameter_hash(after.discriminator))
        before.get_env().close(); after.get_env().close()
    delta = codes['after']-codes['before']
    cosine = (codes['before']*codes['after']).sum(-1)
    args.output.mkdir(parents=True)
    write_json(args.output/'summary.json', dict(results=results, stage=args.stage,
        before_sha256=mb['checkpoint_sha256'], after_sha256=ma['checkpoint_sha256'],
        code_l2_mean=float(np.linalg.norm(delta, axis=-1).mean()),
        code_cosine=cosine.tolist(), weights_restored=True, training_updates=0,
        caveat='Encoder and actor normally co-adapt; hybrids are interventions, not trained controllers. '
               'The entire native plant is simulated; current frozen D reward does not enter the pass criteria.'))
    np.savez_compressed(args.output/'codes.npz', **codes)


if __name__ == '__main__':
    main()
