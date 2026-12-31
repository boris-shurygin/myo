"""Evaluate D-only ablations on a different native controller panel, with frozen E."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_single as experiment
from myo.train_vertical_ppo import write_json
from audit_acceleration_reward import histories
from probe_acceleration_reward_replay import evaluate


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    study = json.loads(args.study.read_text())
    model, _, metadata = experiment.load(study['checkpoint'])
    if metadata['checkpoint_sha256'] != study['checkpoint_sha256']:
        raise ValueError('Frozen encoder checkpoint differs from D training')
    native = json.loads(args.trajectories.read_text())
    evaluation = {}
    for name in ('policy', 'teacher_0.5', 'teacher_1'):
        cases = native['candidates'][name]['cases']
        if any(case['failed'] or len(case['samples']) != 100 for case in cases):
            raise ValueError('Matched complete episodes required')
        h = torch.cat([histories(case['samples']) for case in cases])
        refs = torch.tensor(np.repeat(experiment.task().features()[None], len(h), 0))
        evaluation[name] = h, model.policy.mlp_extractor.encoder(refs), len(cases), 100
    result = dict(study=str(args.study), study_sha256=hashlib.sha256(args.study.read_bytes()).hexdigest(),
        trajectories=str(args.trajectories), trajectories_sha256=hashlib.sha256(args.trajectories.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Different native executions; D/E fixed at each branch, no fitting on these trajectories.', runs=[])
    variants = [dict(seed=None, replay=None, weights=None), *study['runs']]
    for variant in variants:
        discriminator = copy.deepcopy(model.discriminator)
        if variant['weights'] is not None:
            path = Path(variant['weights'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != variant['sha256']:
                raise ValueError('D weights differ from recorded hash')
            discriminator.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        comparisons = {}
        for other in ('policy', 'teacher_0.5'):
            comparisons['teacher_minus_'+other] = evaluate(model, discriminator,
                dict(policy=evaluation[other], teacher=evaluation['teacher_1']))
        h, z, _, _ = evaluation['policy']; h, z = h[:100], z[:100]
        refs = torch.tensor(np.repeat(experiment.task().features()[None], len(h), 0))
        exact = experiment.base.expected_history(h, refs)
        t = np.asarray(native['candidates']['policy']['cases'][0]['samples'])[:, 0]
        curve = {}
        for error in (0., .05, .1, .2):
            values = []
            for sign in (-1, 1):
                counterfactual = exact.clone()
                counterfactual[:, :3] += sign*error/.1*h[:, 9:]
                values.append((2*F.softplus(discriminator(counterfactual, z)/20)).clamp(max=20).numpy())
            reward = np.mean(values, axis=0)
            curve[str(error)] = dict(active=float(reward[(t >= .2-1e-8)&(t <= .7+1e-8)].mean()),
                                    tail=float(reward[t > .7+1e-8].mean()))
        result['runs'].append(dict(seed=variant['seed'], replay=variant['replay'], comparisons=comparisons,
                                  phase_curves=curve))
        print(variant['seed'], variant['replay'], comparisons['teacher_minus_policy']['comparisons']['T20']['discounted'], flush=True)
    write_json(args.output, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--trajectories', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
