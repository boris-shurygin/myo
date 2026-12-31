"""AWA02: perfect physical mean, matched Beta marginals, different noise correlation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import scipy
from scipy.special import betainc, betaincinv, ndtr
import torch

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_window_amp import cost, describe, network_hashes, scores

PARENT = Path('runs/acceleration_window/ACC-WIN03')
PROTOCOL = Path('docs/acceleration-window-amp-debug.md')
TAUS = (0., .1, .2)
SEEDS = tuple(range(9201, 9209))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def physical(commands):
    env = e.WindowEnv()
    env.reward_evaluator = lambda history: 0.
    obs, _ = env.reset()
    observations, acceleration, commands_applied = [], [], []
    failed = False
    for action in commands:
        observations.append(obs.copy())
        obs, _, terminated, truncated, info = env.step(action)
        assert not truncated
        acceleration.append(info['acceleration_m_s2'])
        commands_applied.append(action.tolist())
        if terminated:
            failed = True
            break
    return dict(observations=np.array(observations), acceleration=np.array(acceleration),
                commands=commands_applied, failed=failed)


def evaluate(model, rollout):
    a = rollout['acceleration'][5:30]
    h = e.windows(a/e.ACC_SCALE)
    if not len(h):
        return dict(failed=rollout['failed'], windows=0, error=None, reward=None)
    score = scores(model, h)
    reward = e.amp_reward(torch.tensor(score)).numpy()
    return dict(failed=rollout['failed'], windows=len(h), error=describe(cost(h)),
        score=describe(score), reward=describe(reward), zero_fraction=float(np.mean(reward == 0)),
        acceleration_rms=float(np.sqrt(np.mean(a*a))),
        acceleration_std=float(a.std()), action_std=np.array(rollout['commands']).std(0).tolist(),
        action_increment_rms=np.sqrt(np.mean(np.diff(rollout['commands'], axis=0)**2, axis=0)).tolist())


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'sources').mkdir()
    torch.set_num_threads(1)
    started = time.monotonic()
    commands = e.native.witness()['commands']
    canonical = physical(commands)
    np.testing.assert_allclose(canonical['acceleration'][5:30], e.reference(), rtol=0, atol=1e-9)
    refs = dict(reference_acceleration_rms=float(np.sqrt(np.mean(e.reference()**2))),
                witness_action_increment_rms=np.sqrt(np.mean(np.diff(commands, axis=0)**2, axis=0)).tolist())
    manifest = dict(study='ACC-WIN03-DEBUG-01', version='1.1', run='AWA02',
        parent='ACC-WINDOW-03 v1.0', seeds=SEEDS, correlation_seconds=TAUS,
        method='Gaussian copula, identical time-dependent Beta marginals, oracle witness mean only in diagnostic',
        ppo_updates=0, d_updates=0, sources={}, checkpoints={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0), threads=1),
        scipy=scipy.__version__)
    for path in (Path(__file__), Path('scripts/audit_acceleration_window_amp.py'), PROTOCOL):
        manifest['sources'][str(path)] = e.sha256(path)
        shutil.copy2(path, output/'sources'/path.name)
    results = dict(status='running', references=refs, parents={})
    max_cdf_error = 0.
    for label, filename in (('ready', 'ready.zip'), ('consolidation', 'consolidation_end.zip'),
                            ('acquisition', 'acquisition_end.zip'), ('last', 'last.zip')):
        model, _, meta = e.load(PARENT/filename)
        before = network_hashes(model)
        manifest['checkpoints'][str(PARENT/filename)] = e.sha256(PARENT/filename)
        with torch.no_grad():
            dist = model.policy.get_distribution(torch.tensor(canonical['observations'])).distribution
            concentration = (dist.concentration1+dist.concentration0).numpy()
        alpha, beta = commands*concentration, (1-commands)*concentration
        parent = dict(parent_steps=meta['trained_steps'], k=model.concentration,
            noiseless=evaluate(model, canonical), total_concentration_mean=concentration.mean(0).tolist(),
            theoretical_noise_std=np.sqrt(commands*(1-commands)/(concentration+1)).mean(0).tolist(),
            variants={})
        for tau in TAUS:
            rows = []
            rho = np.exp(-e.DT/tau) if tau else 0.
            for seed in SEEDS:
                innovations = np.random.RandomState(seed).normal(size=commands.shape)
                latent = innovations.copy()
                for step in range(1, len(latent)):
                    latent[step] = rho*latent[step-1]+np.sqrt(1-rho*rho)*innovations[step]
                probability = ndtr(latent).clip(1e-12, 1-1e-12)
                noisy = betaincinv(alpha, beta, probability)
                cdf_error = float(np.max(abs(betainc(alpha, beta, noisy)-probability)))
                max_cdf_error = max(max_cdf_error, cdf_error)
                assert cdf_error < 1e-9 and np.all((noisy > 0) & (noisy < 1))
                rollout = physical(noisy)
                row = dict(seed=seed, tau_s=tau, **evaluate(model, rollout),
                    commands=rollout['commands'], accelerations=rollout['acceleration'].tolist(),
                    cdf_inverse_max_error=cdf_error)
                rows.append(row)
            valid = [r for r in rows if not r['failed'] and r['windows'] == 11]
            aggregate = dict(failures=sum(r['failed'] for r in rows), complete=len(valid))
            if valid:
                aggregate.update(physical_error=describe([r['error']['mean'] for r in valid]),
                    mean_reward=describe([r['reward']['mean'] for r in valid]),
                    zero_fraction=describe([r['zero_fraction'] for r in valid]),
                    acceleration_rms=describe([r['acceleration_rms'] for r in valid]))
            parent['variants'][str(tau)] = dict(summary=aggregate, cases=rows)
            print('NOISE', label, tau, aggregate, flush=True)
        assert before == network_hashes(model)
        results['parents'][label] = parent
        write(output/'protocol.json', manifest)
        write(output/'summary.json', results)
        model.get_env().close()
    assert all(e.sha256(Path(p)) == digest for p, digest in manifest['sources'].items())
    assert all(e.sha256(Path(p)) == digest for p, digest in manifest['checkpoints'].items())
    results.update(status='complete', elapsed_s=time.monotonic()-started,
                   ppo_updates=0, d_updates=0, original_networks_unchanged=True,
                   inverse_cdf_max_error=max_cdf_error)
    write(output/'summary.json', results)
    print('COMPLETE', results['elapsed_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
