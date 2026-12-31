"""Read-only comparison of ordinary/fast codes under the original skill gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_calm_lower_clips import evaluate_clips
from train_calm_tempo_joint import evaluate
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_tempo import load_tempo, tempo_bank
from myo.vertical_calm_value import load_value
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
    meta = json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    loader = load_tempo if 'tempo_training' in meta else load_value
    model, env, meta = loader(args.controller)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    result = evaluate(model)
    _, traces = evaluate_clips(model, 'train', bank=tempo_bank(0))
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    write_json(args.output/'summary.json', dict(controller_sha256=meta['checkpoint_sha256'],
        trained_steps=model.num_timesteps, result=result, weights_unchanged=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    np.savez_compressed(args.output/'traces.npz', **traces)
    for key, a in traces.items():
        np.savetxt(args.output/(key+'.csv'), a, delimiter=',',
                   header='time_s,position_m,velocity_m_s,reference_position_m,reference_velocity_m_s,reward,upper_excitation,lower_excitation',
                   comments='')
    print({s:(r['ordinary_passed'],r['fast_passed'],r['tempo_comparison']) for s,r in result.items()})
    model.get_env().close()


if __name__ == '__main__':
    main()
