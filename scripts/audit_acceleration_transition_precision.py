"""Frozen numerical likelihood, actor tangent, and terminal-action diagnostics."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.special import betaincinv
import torch
from torch.distributions import Beta

from myo import vertical_acceleration_protocol as protocol
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash
import audit_acceleration_transitions as audit


@torch.no_grad()
def precision(model, observations, actions, logged=None):
    obs, actions = audit.tensor(observations), audit.tensor(actions)
    d = model.policy.get_distribution(obs).distribution
    b32 = d.log_prob(actions).sum(-1).numpy()
    b64 = Beta(d.concentration1.double(), d.concentration0.double()).log_prob(actions.double()).sum(-1).numpy()
    s32, s64 = [], []
    for row, action in zip(obs, actions):
        single = model.policy.get_distribution(row[None]).distribution
        s32.append(float(single.log_prob(action[None]).sum()))
        s64.append(float(Beta(single.concentration1.double(), single.concentration0.double()).log_prob(action.double()[None]).sum()))
    s32, s64 = np.array(s32), np.array(s64)
    error, same = b32-b64, b32-s32
    return dict(concentration=(d.concentration1+d.concentration0).mean(0).tolist(),
        float32_vs_float64_same_parameters_max_abs=float(abs(error).max()),
        float32_vs_float64_same_parameters_rms=float(np.mean(error**2)**.5),
        single_vs_batch_float32_max_abs=float(abs(same).max()),
        single_vs_batch_float64_max_abs=float(abs(b64-s64).max()),
        no_update_ratio_max_deviation=float(abs(np.exp(same)-1).max()),
        no_update_ratio_fraction_deviation_over_1pct=float(np.mean(abs(np.exp(same)-1)>.01)),
        single_vs_logged_max_abs=None if logged is None else float(abs(s32-np.asarray(logged)).max()))


def tangent(model, basepath):
    params = [p for n, p in model.policy.named_parameters() if p.requires_grad and audit.group(n) in ('encoder', 'actor')]
    vectors = [[], []]
    means = []
    for _, obs, _ in basepath:
        d = model.policy.get_distribution(audit.tensor(obs[None])).distribution
        means.append(d.mean.detach().numpy()[0])
        for muscle in (0, 1):
            gradients = torch.autograd.grad(d.mean[0, muscle], params, retain_graph=True, allow_unused=True)
            vectors[muscle].append(torch.cat([g.flatten() for g in gradients if g is not None]).detach())
    matrices, summary = [], []
    for matrix in vectors:
        matrix = torch.stack(matrix)
        norms = matrix.norm(dim=1)
        matrix = matrix/norms[:, None]
        cos = (matrix@matrix.T).numpy()
        eigen = np.linalg.eigvalsh(cos)
        matrices.append(cos.tolist())
        summary.append(dict(min_cosine=float(cos.min()), mean_off_diagonal_cosine=float(cos[~np.eye(30, dtype=bool)].mean()),
            effective_rank=float(np.sum(eigen)**2/np.sum(eigen**2)),
            gradient_norms=norms.tolist()))
    return dict(times_s=(np.arange(30)*.02).tolist(), means=np.array(means).tolist(),
                cosine=matrices, summary=summary)


def terminal(model, basepath):
    rows = []
    for index in (25, 27, 28, 29):
        saved, obs, mean = basepath[index]
        future = [row[2] for row in basepath[index+1:]]
        for muscle in (0, 1):
            direction = np.eye(2)[muscle]*.003
            negative, positive = [audit.branch(model, saved, obs, np.clip(mean+sign*direction, 1e-7, 1-1e-7),
                                  future, None) for sign in (-1, 1)]
            rows.append(dict(time_s=index*.02, muscle=muscle,
                delta={key: positive[key]-negative[key] for key in
                       ('discounted_return', 'gae', 'a_mse')}, minus=negative, plus=positive))
    return rows


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    report = dict(protocol='ACC-TRANSITION-AUDIT-01 v1.1 / ACC-T02', checkpoints={},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for label in ('ready', 'discovery_end', 'acquisition_end', 'refinement_end', 'last'):
        model, _, metadata = protocol.load(args.source/(label+'.zip'), resume=True)
        before = parameter_hash(model.policy)
        basepath = audit.path(model)
        if label in ('ready', 'discovery_end', 'last'):
            data = np.load(args.audit/(label+'_rollout.npz'))
            obs, actions, logged = data['observations'][:256, 0], data['actions'][:256, 0], data['log_probs'][:256, 0]
        else:
            obs = np.array([r[1] for r in basepath])
            _, _, a, b = audit.distribution(model, obs)
            actions = betaincinv(a.astype(float), b.astype(float),
                np.random.default_rng(1801).uniform(1e-7, 1-1e-7, a.shape)).astype(np.float32)
            logged = None
        entry = dict(steps=model.num_timesteps, k=model.concentration, sha256=metadata['checkpoint_sha256'],
                     precision=precision(model, obs, actions, logged))
        if label in ('ready', 'last'):
            entry['tangent'] = tangent(model, basepath)
            entry['terminal_pairs'] = terminal(model, basepath)
        assert before == parameter_hash(model.policy)
        report['checkpoints'][label] = entry
        report['elapsed_s'] = time.monotonic()-started
        write_json(args.output/'summary.json', report)
        print(label, entry['precision'], flush=True)
    report['status'] = 'complete'
    write_json(args.output/'summary.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('runs/acceleration_protocol_baseline/ACC-B01'))
    p.add_argument('--audit', type=Path, default=Path('runs/acceleration_transition_audit/ACC-T01'))
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
