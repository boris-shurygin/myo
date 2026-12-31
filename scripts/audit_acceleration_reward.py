"""Read-only reward audit on saved paired native physical executions.

No motor training or post-hoc action changes. Counterfactual readouts and
histories are diagnostics, never simulated physical states or PPO samples.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_single as experiment
from myo.train_vertical_ppo import write_json


def histories(rows):
    rows = np.asarray(rows, dtype=np.float64)
    h = np.zeros((len(rows), 12), dtype=np.float32)
    for i in range(len(rows)):
        n = min(3, i+1)
        recent = rows[i-n+1:i+1]
        h[i, 3-n:3] = recent[:, 3]/.1
        h[i, 6-n:6] = (recent[:, 0]-.02-.2)/experiment.task().duration_s
        h[i, 9-n:9] = 1/experiment.task().duration_s
        h[i, 12-n:12] = 1.
    return torch.tensor(h)


def paired(x, y):
    delta = np.asarray(x)-np.asarray(y)
    se = float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta) > 1 else None
    return dict(mean=float(delta.mean()), standard_error=se,
                interval95=None if se is None else [float(delta.mean()-1.96*se),
                                                    float(delta.mean()+1.96*se)],
                fraction_positive=float(np.mean(delta > 0)))


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    model, _, metadata = experiment.load(args.checkpoint)
    source = json.loads(args.trajectories.read_text())
    if source['sha256'] != metadata['checkpoint_sha256']:
        raise ValueError('Trajectory reward and frozen D checkpoints differ')
    cases = source['stochastic_controller_comparison']
    names = ('policy', 'preload', 'teacher')
    collected, diagnostics, panels = {}, {}, {}
    native_max_error = 0.
    for name in names:
        collected[name], diagnostics[name] = [], []
        for case in cases[name]['cases']:
            rows = np.asarray(case['samples'], dtype=np.float64)
            if case['failed'] or len(rows) != 100:
                raise ValueError('This matched-duration audit requires full 2s episodes')
            h = histories(rows)
            refs = torch.tensor(np.repeat(experiment.task().features()[None], len(h), 0))
            z = model.policy.mlp_extractor.encoder(refs)
            exact = experiment.base.expected_history(h, refs)
            e = h[:, :3]-exact[:, :3]
            mask = h[:, 9:12]; valid = mask.sum(-1)
            mean_error = (e*mask).sum(-1)/valid
            mse = (e.square()*mask).sum(-1)/valid
            # Separate signed low-frequency error from within-window jitter.
            coherent, jitter = exact.clone(), exact.clone()
            coherent[:, :3] += mean_error[:, None]*mask
            jitter[:, :3] += e-mean_error[:, None]*mask
            logit = model.discriminator(h, z)
            reference_logit = model.discriminator(exact, z)
            native = 2*F.softplus(logit/20)
            native_max_error = max(native_max_error, float(np.max(abs(native.numpy()-rows[:, -1]))))
            readouts = dict(native_T20=native.numpy(), logit=logit.numpy(),
                negative_interval_squared_error=-(rows[:, 3]-rows[:, 4])**2/.1**2,
                negative_history_squared_error=-mse.numpy(),
                negative_history_mean_error_squared=-mean_error.square().numpy(),
                negative_history_absolute_error=-(e.abs()*mask).sum(-1).numpy()/valid.numpy(),
                reference_centered=(native-2*F.softplus(reference_logit/20)).numpy())
            for temperature in (1, 5, 100):
                readouts[f'T{temperature}'] = (2*F.softplus(logit/temperature)).clamp(max=20).numpy()
            for bandwidth in (.5, 1., 2.):
                readouts[f'error_kernel_{bandwidth}'] = torch.exp(-mse/bandwidth**2).numpy()
            t = rows[:, 0]
            phases = dict(pre=t < .2-1e-8, active=(t >= .2-1e-8)&(t <= .7+1e-8), tail=t > .7+1e-8)
            weights = np.full(len(rows), 1.)
            # Equal active/tail mass, retaining the original pre-roll mass.
            weights[phases['active']] = .455/np.mean(phases['active'])
            weights[phases['tail']] = .455/np.mean(phases['tail'])
            returns = {key: dict(raw=float(value.sum()), discounted=float(value@(.99**np.arange(len(rows)))))
                       for key, value in readouts.items()}
            returns['native_balanced_active_tail'] = dict(raw=float(native.numpy()@weights),
                discounted=float((native.numpy()*weights)@(.99**np.arange(len(rows)))))
            returns['native_without_tail'] = dict(raw=float(native.numpy()[t <= .7+1e-8].sum()),
                discounted=float((native.numpy()*(t <= .7+1e-8))@(.99**np.arange(len(rows)))))
            collected[name].append(returns)
            score_coherent = 2*F.softplus(model.discriminator(coherent, z)/20)
            score_jitter = 2*F.softplus(model.discriminator(jitter, z)/20)
            details = {}
            for phase, selection in dict(all=np.ones(len(rows), dtype=bool), **phases).items():
                details[phase] = dict(count=int(selection.sum()),
                    native_return=float(native.numpy()[selection].sum()),
                    history_mse=float(mse.numpy()[selection].mean()),
                    coherent_mse=float(mean_error.square().numpy()[selection].mean()),
                    jitter_mse=float((mse-mean_error.square()).numpy()[selection].mean()),
                    logit=float(logit.numpy()[selection].mean()),
                    exact_reward=float((2*F.softplus(reference_logit/20)).numpy()[selection].mean()),
                    coherent_only_reward=float(score_coherent.numpy()[selection].mean()),
                    jitter_only_reward=float(score_jitter.numpy()[selection].mean()))
            diagnostics[name].append(details)
        if name == 'policy':
            # Equal-RMS coherent and zero-mean errors on the exact same phases.
            h = histories(cases[name]['cases'][0]['samples']); h = h[2:]
            refs = torch.tensor(np.repeat(experiment.task().features()[None], len(h), 0))
            z = model.policy.mlp_extractor.encoder(refs)
            exact = experiment.base.expected_history(h, refs)
            for rms in (.025, .05, .1, .2):
                score = {}
                for kind, pattern in dict(coherent=np.ones(3), jitter=np.array([-1., 0., 1.])*np.sqrt(1.5)).items():
                    values = []
                    for sign in (-1, 1):
                        counterfactual = exact.clone()
                        counterfactual[:, :3] += torch.tensor(sign*rms/.1*pattern, dtype=torch.float32)
                        values.append((2*F.softplus(model.discriminator(counterfactual, z)/20)).numpy())
                    score[kind] = float(np.mean(values))
                # Retain phase-specific curvature; a global mean can hide it.
                t = np.asarray(cases[name]['cases'][0]['samples'])[2:, 0]
                phase_scores = {}
                for phase, selection in dict(active=(t >= .2-1e-8)&(t <= .7+1e-8),
                                              tail=t > .7+1e-8).items():
                    phase_scores[phase] = {}
                    for kind, pattern in dict(coherent=np.ones(3), jitter=np.array([-1., 0., 1.])*np.sqrt(1.5)).items():
                        values = []
                        for sign in (-1, 1):
                            x = exact.clone()
                            x[:, :3] += torch.tensor(sign*rms/.1*pattern, dtype=torch.float32)
                            values.append((2*F.softplus(model.discriminator(x, z)/20)).numpy()[selection])
                        phase_scores[phase][kind] = float(np.mean(values))
                panels[str(rms)] = dict(all=score, **phase_scores)
    if native_max_error > 1e-5:
        raise AssertionError('Reconstructed native reward differs from recorded reward')
    comparison = {}
    for readout in collected['teacher'][0]:
        comparison[readout] = {}
        for other in ('policy', 'preload'):
            comparison[readout]['teacher_minus_'+other] = {
                aggregation: paired([x[readout][aggregation] for x in collected['teacher']],
                                    [x[readout][aggregation] for x in collected[other]])
                for aggregation in ('raw', 'discounted')}
    phase_means = {name: {phase: {key: float(np.mean([case[phase][key] for case in values]))
                                for key in values[0][phase]} for phase in values[0]}
                   for name, values in diagnostics.items()}
    result = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=metadata['checkpoint_sha256'],
        trajectories=str(args.trajectories), trajectories_sha256=hashlib.sha256(args.trajectories.read_bytes()).hexdigest(),
        episodes_per_controller=len(collected['teacher']), native_reconstruction_max_error=native_max_error,
        note='Readouts/history decompositions are offline counterfactuals, not PPO rewards or physical interventions.',
        comparisons=comparison, phase_means=phase_means, equal_rms_counterfactuals=panels, returns=collected)
    write_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'returns'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--trajectories', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
