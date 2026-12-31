"""D-only controls: density ratios, coverage, sample count and R1 units.

All generated histories here are diagnostic arrays, never MuJoCo states.
The runtime reward and the saved policies are not modified.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import HISTORY_TIMES, SCALES
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_quality import load_quality


TRIALS = {
    'sparse_far': dict(targets=3, samples=4096, near=False, r1=5., scale=1., units='input'),
    'dense_far': dict(targets=33, samples=4096, near=False, r1=5., scale=1., units='input'),
    'dense_near': dict(targets=33, samples=4096, near=True, r1=5., scale=1., units='input'),
    'more_pairs': dict(targets=33, samples=32768, near=True, r1=5., scale=1., units='input'),
    'less_r1': dict(targets=33, samples=32768, near=True, r1=.05, scale=1., units='input'),
    'rescaled': dict(targets=33, samples=32768, near=True, r1=5., scale=10., units='input'),
    'rescaled_same_r1': dict(targets=33, samples=32768, near=True, r1=5., scale=10., units='original'),
}
HELDOUT_TARGETS = np.arange(-15.5, 16., 3.)*.001


def normal_log_density(error, sigma):
    return -.5*(np.asarray(error)/sigma)**2-np.log(sigma*np.sqrt(2*np.pi))


def density_control():
    errors = np.array([0., 1., 2., 5., 10.])*.001
    rows = []
    for name, negative_sigma in (('broad', .012), ('matched', .002), ('narrow', .001)):
        logits = normal_log_density(errors, .002)-normal_log_density(errors, negative_sigma)
        rows.append(dict(negative=name, reference_sigma_mm=2., negative_sigma_mm=negative_sigma*1000,
                         errors_mm=(errors*1000).tolist(), logit=logits.tolist(),
                         reward=np.minimum(20., 2*np.logaddexp(0., logits)).tolist()))
    # A discrete exact reference avoids pretending a Dirac mass has a Gaussian density.
    p = np.zeros(81); p[40] = 1.
    n = np.full(81, 1/81)
    d = p/(p+n)
    rows.append(dict(negative='discrete_uniform', errors_mm=np.linspace(-20., 20., 81).tolist(),
                     probability=d.tolist(), reward=(-2*np.log1p(-d)).tolist()))
    return rows


def histories(target, error=0., velocity=0.):
    target, error, velocity = np.broadcast_arrays(target, error, velocity)
    h = np.zeros((target.size, 10, 2), dtype=np.float32)
    # The last sample has precisely the specified position error; q/v are consistent.
    h[:, :, 0] = (target.ravel()[:, None]+error.ravel()[:, None]
                    +velocity.ravel()[:, None]*(HISTORY_TIMES-HISTORY_TIMES[-1]))/SCALES[0]
    h[:, :, 1] = velocity.ravel()[:, None]/SCALES[1]
    return torch.tensor(h.reshape(-1, 20))


@torch.no_grad()
def codes(encoder, target):
    target = np.asarray(target).ravel()
    r = torch.zeros(len(target), 21, 2)
    r[:, :, 0] = torch.tensor(target[:, None]/SCALES[0], dtype=torch.float32)
    return encoder(r.flatten(1))


def training_bank(encoder, seed, setting):
    # Prefixes share exactly the same latent random draws, including across sample counts.
    rng = np.random.default_rng(72000+seed)
    draws = rng.random((32768, 6))[:setting['samples']]
    grid = np.linspace(-.016, .016, setting['targets'])
    target = grid[np.minimum((draws[:, 0]*len(grid)).astype(int), len(grid)-1)]
    far = .008+.022*draws[:, 1]
    near = .0005+.0045*draws[:, 1]
    is_near = (draws[:, 2] < .5) & setting['near']
    error = np.where(is_near, near, far)*np.where(draws[:, 3] < .5, -1., 1.)
    # Half stationary negatives, half constant-velocity ones; unchanged by the ablations.
    velocity = np.where(draws[:, 4] < .5, 0., (draws[:, 5]-.5)*.12)
    positive, negative = histories(target), histories(target, error, velocity)
    z = codes(encoder, target)
    digest = hashlib.sha256(positive.numpy().tobytes()+negative.numpy().tobytes()+z.numpy().tobytes()).hexdigest()
    return positive, negative, z, dict(sha256=digest, records=len(target),
        unique_positive_histories=len(np.unique(positive.numpy(), axis=0)),
        unique_negative_histories=len(np.unique(negative.numpy(), axis=0)),
        near_negative_records=int(is_near.sum()))


def scaled_clone(discriminator, scale):
    model = copy.deepcopy(discriminator).requires_grad_(True)
    # Keep the initial function identical: this D concatenates history before the code features.
    first = next(module for module in model.motion.modules() if isinstance(module, torch.nn.Linear))
    with torch.no_grad():
        first.weight[:, :20].div_(scale)
    return model


def discrimination_loss(discriminator, positive, negative, z, setting):
    x = (positive*setting['scale']).detach().requires_grad_(True)
    real = discriminator(x, z)
    fake = discriminator(negative*setting['scale'], z)
    classification = .5*(F.softplus(-real).mean()+F.softplus(fake).mean())
    gradient = torch.autograd.grad(real.sum(), x, create_graph=True)[0]
    if setting['units'] == 'original':
        gradient = gradient*setting['scale']
    r1 = gradient.square().sum(-1).mean()
    # Match the original quality branch's regularizers, not the later calibration variant.
    l2 = sum(p.square().sum() for p in discriminator.parameters() if p.ndim > 1)
    # Keep the SAME weight prior in original coordinates when changing input units.
    first = next(m for m in discriminator.motion.modules() if isinstance(m, torch.nn.Linear))
    l2 = l2+(setting['scale']**2-1)*first.weight[:, :20].square().sum()
    loss = classification+setting['r1']*r1+.01*discriminator.logit.weight.square().sum()+1e-4*l2
    return loss, classification.detach(), r1.detach()


@torch.no_grad()
def evaluate(discriminator, encoder, scale, output_arrays=None):
    offsets = np.arange(-80, 81)*.00025
    q, e = np.meshgrid(HELDOUT_TARGETS, offsets, indexing='ij')
    h = histories(q.ravel(), e.ravel())
    z = codes(encoder, q.ravel())
    logits = torch.cat([discriminator(h[i:i+512]*scale, z[i:i+512])
                        for i in range(0, len(h), 512)]).numpy().reshape(q.shape)
    rewards = np.minimum(20., 2*np.logaddexp(0., logits))
    peak = offsets[np.argmax(logits, axis=1)]
    order = []
    for small, large in ((.001, .002), (.002, .005), (.005, .010)):
        wins = []
        for sign in (-1, 1):
            a, b = int(round(sign*small/.00025))+80, int(round(sign*large/.00025))+80
            wins.extend((logits[:, a] > logits[:, b]+1e-6).tolist())
        order.append(dict(smaller_mm=small*1000, larger_mm=large*1000, fraction=float(np.mean(wins))))
    matched = logits[:, 80]
    near = logits[:, [76, 84]].reshape(-1)  # exactly +/-1mm, never used as labels here
    far = logits[:, [40, 120]].reshape(-1)
    margin = rewards[:, 80, None]-rewards[:, [76, 84]]
    fraction = lambda value: float(np.asarray(value).mean())
    result = dict(maximum_peak_error_mm=float(abs(peak).max()*1000),
        mean_peak_error_mm=float(abs(peak).mean()*1000),
        peak_errors_mm=(peak*1000).tolist(),
        exact_above_1mm=fraction(matched[:, None] > logits[:, [76, 84]]+1e-6),
        order=order, exact_acceptance=fraction(matched > 0),
        one_mm_rejection=fraction(near < 0), ten_mm_rejection=fraction(far < 0),
        mean_exact_logit=float(matched.mean()), mean_exact_reward=float(rewards[:, 80].mean()),
        reward_margin_1mm_mean=float(margin.mean()),
        reward_margin_1mm_minimum=float(margin.min()),
        mean_absolute_logit_gap_1mm=float(abs(matched[:, None]-logits[:, [76, 84]]).mean()))
    if output_arrays is not None:
        output_arrays.update(offsets_m=offsets, targets_m=HELDOUT_TARGETS, logits=logits, rewards=rewards)
    return result


@torch.no_grad()
def native_hold_audit(discriminator, encoder, scale, arrays, source):
    cases = []
    for i, episode in enumerate(source['episodes']):
        if episode['task']['family'] != 'hold':
            continue
        target = episode['task']['start_m']
        valid = arrays[f'{i}_time'] >= 1.-1e-9
        logits = {}
        for variant in ('good', 'offset_plus', 'offset_minus'):
            qv = arrays[f'{i}_{variant}']
            index = np.maximum(0, np.arange(1, len(qv))[:, None]+np.arange(-9, 1))
            h = torch.tensor((qv[index]/SCALES).reshape(-1, 20), dtype=torch.float32)
            z = codes(encoder, np.full(len(h), target))
            logits[variant] = discriminator(h*scale, z).numpy()[valid]
        cases.append(dict(task=episode['task']['name'],
            exact_motion_acceptance=float(np.mean(logits['good'] > 0)),
            good_above_plus=float(np.mean(logits['good'] > logits['offset_plus']+1e-6)),
            good_above_minus=float(np.mean(logits['good'] > logits['offset_minus']+1e-6))))
    return dict(cases=cases, mean_good_above_offset=float(np.mean([
        (c['good_above_plus']+c['good_above_minus'])/2 for c in cases])))


@torch.no_grad()
def encoder_readout(encoder):
    target = np.linspace(-.016, .016, 33)
    train_z = codes(encoder, target).numpy()
    val_z = codes(encoder, HELDOUT_TARGETS).numpy()
    design = np.c_[train_z, np.ones(len(train_z))]
    weights = np.linalg.lstsq(design, target, rcond=1e-6)[0]
    prediction = np.c_[val_z, np.ones(len(val_z))]@weights
    return dict(train_targets=33, heldout_targets=len(val_z),
                linear_readout_rmse_mm=float(np.sqrt(np.mean((prediction-HELDOUT_TARGETS)**2))*1000),
                adjacent_code_l2=np.linalg.norm(np.diff(train_z, axis=0), axis=1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path('runs/calm_quality/joint_32k/last.zip'))
    parser.add_argument('--native-audit', type=Path, default=Path('runs/calm_successful_audit'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=4096)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--trials', nargs='+', choices=list(TRIALS), default=list(TRIALS))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    started = time.monotonic()
    parent, env, metadata = load_quality(args.parent)
    encoder = parent.policy.mlp_extractor.encoder
    parent.policy.requires_grad_(False)
    initial_policy = parameter_hash(parent.policy)
    initial_d = parameter_hash(parent.discriminator)
    source = json.loads((args.native_audit/'summary.json').read_text())
    if source['status'] != 'complete' or source['original_sha256'] != metadata['checkpoint_sha256']:
        raise ValueError('Native audit must use this parent checkpoint')
    arrays = np.load(args.native_audit/'traces.npz')
    args.output.mkdir(parents=True)
    summary = dict(status='running', parent_sha256=metadata['checkpoint_sha256'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        native_audit_sha256=hashlib.sha256((args.native_audit/'traces.npz').read_bytes()).hexdigest(),
        torch_version=torch.__version__, torch_threads=torch.get_num_threads(),
        cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0),
        physics_changed=False, new_native_steps=0, ppo_updates=0, final_test_opened=False,
        reward='min(20,2*softplus(logit)); no temperature or distance-based reward',
        checkpoints_selected_by_validation=False, seeds=args.seeds,
        analytical=density_control(), encoder_readout=encoder_readout(encoder),
        parent_panel=evaluate(parent.discriminator, encoder, 1.), trials=[])
    write_json(args.output/'summary.json', summary)
    records = []
    for seed in args.seeds:
        for name in args.trials:
            setting = TRIALS[name]
            positive, negative, z, bank = training_bank(encoder, seed, setting)
            discriminator = scaled_clone(parent.discriminator, setting['scale'])
            optimizer = torch.optim.Adam(discriminator.parameters(), lr=3e-4)
            generator = torch.Generator().manual_seed(73000+seed)
            row = dict(name=name, seed=seed, setting=setting, bank=bank,
                       initial_function='parent D, input columns rescaled to preserve logits', trace=[])
            begin = time.monotonic()
            for update in range(args.updates+1):
                if update in {0, 256, 1024, args.updates}:
                    panel = evaluate(discriminator, encoder, setting['scale'])
                    row['trace'].append(dict(update=update, elapsed_s=time.monotonic()-begin, **panel))
                    print(json.dumps(dict(trial=name, seed=seed, update=update,
                        peak_mm=panel['mean_peak_error_mm'], order=[o['fraction'] for o in panel['order']],
                        reward_gap_1mm=panel['reward_margin_1mm_mean'])), flush=True)
                if update == args.updates:
                    break
                index = torch.randint(len(positive), (128,), generator=generator)
                loss, classification, r1 = discrimination_loss(discriminator, positive[index], negative[index], z[index], setting)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 5.)
                optimizer.step()
            panel_arrays = {}
            row['final'] = evaluate(discriminator, encoder, setting['scale'], panel_arrays)
            row['native_hold'] = native_hold_audit(discriminator, encoder, setting['scale'], arrays, source)
            row.update(elapsed_s=time.monotonic()-begin, final_D_sha256=parameter_hash(discriminator),
                       final_training_bce=float(classification), final_training_r1=float(r1))
            prefix = args.output/f'{name}_seed{seed}'
            np.savez_compressed(str(prefix)+'.npz', **panel_arrays)
            torch.save(dict(discriminator=discriminator.state_dict(), optimizer=optimizer.state_dict(),
                setting=setting, updates=args.updates, parent_sha256=metadata['checkpoint_sha256'],
                seed=seed, source_sha256=summary['source_sha256']), str(prefix)+'.pt')
            records.append(dict(trial=name, seed=seed, samples=bank['records'],
                mean_peak_mm=row['final']['mean_peak_error_mm'],
                maximum_peak_mm=row['final']['maximum_peak_error_mm'],
                exact_above_1mm=row['final']['exact_above_1mm'],
                order_1_2=row['final']['order'][0]['fraction'], order_2_5=row['final']['order'][1]['fraction'],
                order_5_10=row['final']['order'][2]['fraction'],
                reward_gap_1mm=row['final']['reward_margin_1mm_mean'],
                native_rank=row['native_hold']['mean_good_above_offset'], elapsed_s=row['elapsed_s']))
            summary['trials'].append(row)
            write_json(args.output/'summary.json', summary)
    with (args.output/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    assert parameter_hash(parent.policy) == initial_policy
    assert parameter_hash(parent.discriminator) == initial_d
    summary.update(status='complete', elapsed_s=time.monotonic()-started,
                   parent_weights_unchanged=True, discriminator_updates=len(records)*args.updates)
    write_json(args.output/'summary.json', summary)
    env.close(); arrays.close()
    print(json.dumps(dict(status='complete', elapsed_s=summary['elapsed_s'], trials=len(records))), flush=True)


if __name__ == '__main__':
    main()
