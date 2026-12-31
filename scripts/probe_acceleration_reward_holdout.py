"""Fresh native controller panel for reward-readout validation, without learning."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo import vertical_acceleration_single as experiment
from myo.train_vertical_ppo import write_json
from audit_acceleration_single import episode
from audit_acceleration_reward import histories, paired


@torch.no_grad()
def readouts(model, case):
    rows = np.asarray(case['samples'])
    h = histories(rows)
    refs = torch.tensor(np.repeat(experiment.task().features()[None], len(h), 0))
    z = model.policy.mlp_extractor.encoder(refs)
    logit = model.discriminator(h, z)
    result = {}
    for temperature in (1, 5, 20):
        reward = (2*torch.nn.functional.softplus(logit/temperature)).clamp(max=20).numpy()
        result[f'T{temperature}'] = dict(raw=float(reward.sum()),
            discounted=float(reward@(.99**np.arange(len(rows)))))
    if np.max(abs((2*torch.nn.functional.softplus(logit/20)).clamp(max=20).numpy()-rows[:, -1])) > 1e-5:
        raise AssertionError('Native reward reconstruction failed')
    error = rows[:, 3]-rows[:, 4]
    result['negative_acceleration_mse'] = dict(raw=float(-np.square(error).sum()),
        discounted=float(-np.square(error)@(.99**np.arange(len(rows)))))
    return result


def run(args):
    torch.set_num_threads(1); start = time.monotonic()
    model, _, metadata = experiment.load(args.checkpoint)
    result = dict(checkpoint=str(args.checkpoint), sha256=metadata['checkpoint_sha256'],
        seed_start=args.seed_start, seeds=args.seeds, candidates={}, comparisons={},
        note='No learning; T5 selected on an earlier checkpoint/panel, not this fresh panel.')
    variants = [('policy', {}), ('preload', dict(constant_preload=True))]
    variants += [(f'teacher_{weight:g}', dict(teacher=(.065, 28., 9., True), teacher_blend=weight))
                 for weight in (.25, .5, 1.)]
    for name, options in variants:
        cases = []
        for i in range(args.seeds):
            case = episode(model, noise_seed=args.seed_start+i, **options)
            case['readouts'] = readouts(model, case)
            cases.append(case)
        mean = {key: float(np.mean([case[key] for case in cases]))
                for key in ('total_acceleration_rmse_m_s2', 'end_q_m', 'end_v_m_s',
                            'practical_pass', 'position_rmse_m', 'velocity_rmse_m_s')}
        result['candidates'][name] = dict(cases=cases, mean=mean)
        print(name, json.dumps(mean), 'elapsed', round(time.monotonic()-start, 1), flush=True)
        write_json(args.output, result)
    for other in ('policy', 'preload', 'teacher_0.25', 'teacher_0.5'):
        result['comparisons']['teacher_minus_'+other] = {
            readout: {aggregation: paired([case['readouts'][readout][aggregation] for case in result['candidates']['teacher_1']['cases']],
                                         [case['readouts'][readout][aggregation] for case in result['candidates'][other]['cases']])
                      for aggregation in ('raw', 'discounted')}
            for readout in ('T1', 'T5', 'T20', 'negative_acceleration_mse')}
    result['elapsed_s'] = time.monotonic()-start
    write_json(args.output, result)
    print(json.dumps(result['comparisons'], indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--seed-start', type=int, default=801)
    p.add_argument('--seeds', type=int, default=64)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
