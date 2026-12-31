"""Matched tempo versus tempo+ordered-hold fitting; no PPO or plant steps."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
from scipy.interpolate import CubicHermiteSpline
import torch

from myo import motion_similarity as s
from myo import motion_similarity_tempo as t
from myo import motion_similarity_hold as h
from myo import vertical_five_skills_reference_start as native
from scripts.study_motion_similarity import initial, physical_report, scores
from scripts.study_five_discriminator_wasserstein import identical

ROOT = native.ROOT
PROTOCOL = ROOT / 'docs/motion-similarity-hold-protocol.md'
BASE = ROOT / 'runs/motion_similarity_hold'
CAP, MINIMUM, INTERVAL, PATIENCE = 32768, 8192, 1024, 6


def identity():
    paths = [PROTOCOL, Path(__file__), Path(h.__file__), Path(t.__file__), Path(s.__file__), native.DATA,
             ROOT / 'docs/motion-similarity-ranking-protocol.md',
             ROOT / 'scripts/study_motion_similarity.py',
             ROOT / 'scripts/study_five_discriminator_wasserstein.py',
             ROOT / 'runs/motion_similarity_discovery/MD01/tempo_audit/tempo_probes.npz',
             ROOT / 'runs/motion_similarity_discovery/MD01/tempo_audit/known_order_pairs.json']
    return dict(study='MOTION-SIMILARITY-HOLD-01', version='1.0.1', base='PPO-MUSCLE-1.0',
                sources={str(p.relative_to(ROOT)): s.sha(p) for p in paths}, seeds=[0, 1],
                train_ratios=t.TRAIN_RATIOS, dev_ratios=t.DEV_RATIOS,
                train_ends=t.TRAIN_ENDS, dev_ends=t.DEV_ENDS,
                batch=128, lr=3e-4, optimizer='Adam', betas=[.9, .999], eps=1e-8,
                reconstruction_weight=.1, tempo_weight=1., hold_weight=[0., 1.], train_hold_speeds=h.TRAIN_SPEEDS.tolist(), dev_hold_speeds=h.DEV_SPEEDS.tolist(), pair_gap_min=.05,
                tempo_margin='0.1*min(error_bad-error_good,1)',
                selection='family + physical tempo + physical hold dev hinge',
                maximum=CAP, minimum=MINIMUM, interval=INTERVAL, patience=PATIENCE,
                physical_transitions=0, PPO_updates=0)


def arm_identity(config, seed, arm):
    return dict(config, seed=seed, arm=arm)


def save(path, model, opt, gen, tempo_gen, hold_gen, step, config, mon):
    s.save(path, model, opt, gen, step, config, dict(mon, tempo_rng=tempo_gen.get_state(), hold_rng=hold_gen.get_state()))


def preflight(out, config, train, dev, physical, ideal, temporal_dev, hold_physical, hold_ideal, hold_dev):
    assert set(hold_physical['source']).isdisjoint(hold_dev['source'])
    fixture = h.drift(s.canonical()[0], -24.).reshape(16, 2)
    np.testing.assert_allclose(fixture[:, 1] * .1, -.024, atol=1e-8)
    np.testing.assert_allclose(np.diff(fixture[:, 0] * .05) / -.02, -.024, atol=1e-7)
    dg, db = torch.tensor([.2], requires_grad=True), torch.tensor([.1], requires_grad=True)
    gradients = torch.autograd.grad(t.ordinal(dg, db, torch.tensor([.5])), (dg, db))
    assert gradients[0] > 0 and gradients[1] < 0
    base, _, gen = initial(0)
    tg, hg = torch.Generator().manual_seed(8103), torch.Generator().manual_seed(12103)
    fb, tf, hf = s.sample(train, gen), t.tempo_batch(physical, ideal, tg), t.tempo_batch(hold_physical, hold_ideal, hg)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    oa, ob = [torch.optim.Adam(m.parameters(), lr=3e-4) for m in (a, b)]
    t.update(a, oa, fb, tf, 1.)
    h.update(b, ob, fb, tf, hf, 0.)
    identical(a.state_dict(), b.state_dict()); identical(oa.state_dict(), ob.state_dict())
    verified = {}
    for arm, weight in (('control', 0.), ('hold', 1.)):
        model, opt, gen = initial(0)
        tg, hg = torch.Generator().manual_seed(8103), torch.Generator().manual_seed(12103)
        h.update(model, opt, s.sample(train, gen), t.tempo_batch(physical, ideal, tg), t.tempo_batch(hold_physical, hold_ideal, hg), weight)
        path = out / f'{arm}.pt'; aid = arm_identity(config, 0, arm)
        save(path, model, opt, gen, tg, hg, 1, aid, dict(best_M=1., significant_M=1., stale=0, best_step=1))
        other, oo, og, state = s.load(path, aid)
        ot = torch.Generator().set_state(state['monitor']['tempo_rng'])
        oh = torch.Generator().set_state(state['monitor']['hold_rng'])
        first = (s.sample(train, gen), t.tempo_batch(physical, ideal, tg), t.tempo_batch(hold_physical, hold_ideal, hg))
        second = (s.sample(train, og), t.tempo_batch(physical, ideal, ot), t.tempo_batch(hold_physical, hold_ideal, oh))
        identical(first, second)
        identical(h.update(model, opt, *first, weight), h.update(other, oo, *second, weight))
        identical(model.state_dict(), other.state_dict()); identical(opt.state_dict(), oo.state_dict())
        for left, right in ((gen, og), (tg, ot), (hg, oh)): identical(left.get_state(), right.get_state())
        verified[arm] = h.metrics(model, dev, temporal_dev, hold_dev)
    s.write(out / 'verification.json', dict(status='passed', results=verified, control_matches_MT01=True,
        disjoint_episodes=True, coherent_drift=True, exact_resume=True, temporary_optimizer_updates=8, PPO_updates=0))


def append(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


def fit_pair(out, config, train, dev, physical, ideal, temporal_dev, hold_physical, hold_ideal, hold_dev, seed):
    base, _, gen = initial(seed)
    tg = torch.Generator().manual_seed(8103 + seed)
    hg = torch.Generator().manual_seed(12103 + seed)
    models = {arm: copy.deepcopy(base) for arm in ('control', 'hold')}
    opts = {arm: torch.optim.Adam(m.parameters(), lr=3e-4) for arm, m in models.items()}
    monitors, directories = {}, {}
    for arm, model in models.items():
        directory = out / f'seed{seed}_{arm}'
        directory.mkdir()
        directories[arm] = directory
        met = h.metrics(model, dev, temporal_dev, hold_dev)
        monitors[arm] = dict(best_M=met['M'], significant_M=met['M'], stale=0, best_step=0)
        aid = arm_identity(config, seed, arm)
        append(directory / 'evaluations.jsonl', dict(step=0, **met))
        for tag in ('initial', 'best'):
            save(directory / f'{tag}.pt', model, opts[arm], gen, tg, hg, 0, aid, monitors[arm])
    identical(models['control'].state_dict(), models['hold'].state_dict())
    began = time.monotonic()
    accumulated = {arm: [] for arm in models}
    reason = 'comparison_budget'
    for step in range(1, CAP + 1):
        family_batch, temporal_batch = s.sample(train, gen), t.tempo_batch(physical, ideal, tg)
        hold_batch = t.tempo_batch(hold_physical, hold_ideal, hg)
        for arm, model in models.items():
            accumulated[arm].append(h.update(model, opts[arm], family_batch, temporal_batch, hold_batch, float(arm == 'hold')))
        if step % INTERVAL:
            continue
        for arm, model in models.items():
            met = h.metrics(model, dev, temporal_dev, hold_dev)
            mon = monitors[arm]
            improved = met['M'] < mon['best_M']
            if improved:
                mon['best_M'], mon['best_step'] = met['M'], step
            significant = mon['significant_M'] - met['M'] >= max(.005 * mon['significant_M'], 1e-4)
            if significant:
                mon['significant_M'], mon['stale'] = met['M'], 0
            else:
                mon['stale'] += 1
            if improved:
                save(directories[arm] / 'best.pt', model, opts[arm], gen, tg, hg, step,
                     arm_identity(config, seed, arm), mon)
            row = dict(step=step, elapsed_s=time.monotonic() - began, **met, **mon,
                       train={key: float(np.mean([r[key] for r in accumulated[arm]]))
                              for key in accumulated[arm][0]})
            accumulated[arm] = []
            append(directories[arm] / 'evaluations.jsonl', row)
            save(directories[arm] / 'last.pt', model, opts[arm], gen, tg, hg, step,
                 arm_identity(config, seed, arm), mon)
            print('FIT ' + f'seed{seed}_{arm} ' + json.dumps(row), flush=True)
        if step >= MINIMUM and all(mon['stale'] >= PATIENCE for mon in monitors.values()):
            reason = 'paired_dev_plateau'
            break
    return dict(seed=seed, updates_per_arm=step, stop_reason=reason,
                elapsed_s=time.monotonic() - began, monitors=monitors)


@torch.no_grad()
def final_evaluations(out, config, dev, temporal_dev, hold_dev):
    panel = ROOT / 'runs/five_D_degradation/FD02'
    windows = np.load(panel / 'windows_scores.npz')
    rows = json.loads((panel / 'records.json').read_text())
    probe_dir = ROOT / 'runs/motion_similarity_discovery/MD01/tempo_audit'
    with np.load(probe_dir / 'tempo_probes.npz') as data:
        probe_h, probe_r = data['histories'], data['references']
    pairs = json.loads((probe_dir / 'known_order_pairs.json').read_text())['pairs']
    result = {}
    for seed in (0, 1):
        for arm in ('control', 'hold'):
            key = f'seed{seed}_{arm}'
            result[key] = {}
            for tag in ('initial', 'best', 'last'):
                model, _, _, state = s.load(out / key / f'{tag}.pt', arm_identity(config, seed, arm))
                model.eval()
                v = model(torch.as_tensor(probe_h), torch.as_tensor(probe_r)).numpy()
                order = dict(correct=0, inverted=0, flat=0)
                for pair in pairs:
                    gap = float(v[pair['better_index']] - v[pair['worse_index']])
                    order['flat' if abs(gap) <= 1e-4 else 'correct' if gap > 0 else 'inverted'] += 1
                physical = physical_report(scores(model, windows), rows, windows['offsets'])
                result[key][tag] = dict(step=state['step'], dev=h.metrics(model, dev, temporal_dev, hold_dev),
                                        synthetic_order=order, probe_scores=v.tolist(), physical=physical)
                s.write(out / key / f'{tag}_evaluation.json', result[key][tag])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('preflight', 'main'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    # JSON-normalized identity is identical before and after checkpoint serialization.
    config = json.loads(json.dumps(identity()))
    out = BASE / ('preflight' if args.mode == 'preflight' else 'MH01')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise FileExistsError('Preserve the previous run')
    s.write(out / 'protocol.json', dict(identity=config, python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, CPU=sorted(os.sched_getaffinity(0)),
        nice=os.nice(0), threads=torch.get_num_threads()))
    for path in (PROTOCOL, Path(__file__), Path(h.__file__), Path(t.__file__)):
        target = out / 'sources' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(path.read_bytes())
    data = native.read_data()
    train, dev = s.bank(data, 'train'), s.bank(data, 'dev')
    physical, ideal = t.pair_bank(data, 'train'), t.pair_bank(data, 'train', ideal=True)
    temporal_dev = t.pair_bank(data, 'dev')
    hold_physical = h.pair_bank(data, 'train')
    hold_ideal = h.pair_bank(data, 'train', ideal=True)
    hold_dev = h.pair_bank(data, 'dev')
    assert set(physical['source']).isdisjoint(temporal_dev['source'])
    torch.save(dict(physical_train=physical, ideal_train=ideal, physical_dev=temporal_dev, hold_train=hold_physical, hold_ideal=hold_ideal, hold_dev=hold_dev), out / 'tempo_data.pt')
    s.write(out / 'data_manifest.json', dict(SHA=s.sha(out / 'tempo_data.pt'),
        pair_counts=dict(physical_train=len(physical['gap']), ideal_train=len(ideal['gap']),
                         physical_dev=len(temporal_dev['gap']), hold_train=len(hold_physical['gap']), hold_ideal=len(hold_ideal['gap']), hold_dev=len(hold_dev['gap'])),
        physical_train_sources=sorted(set(physical['source'])),
        physical_dev_sources=sorted(set(temporal_dev['source']))))
    if args.mode == 'preflight':
        preflight(out, config, train, dev, physical, ideal, temporal_dev, hold_physical, hold_ideal, hold_dev)
    else:
        prior = json.loads((BASE / 'preflight/protocol.json').read_text())
        assert prior['identity'] == config
        assert json.loads((BASE / 'preflight/verification.json').read_text())['status'] == 'passed'
        began = time.monotonic(); pairs = []
        for seed in (0, 1):
            pairs.append(fit_pair(out, config, train, dev, physical, ideal, temporal_dev, hold_physical, hold_ideal, hold_dev, seed))
            s.write(out / 'progress.json', pairs)
        evaluations = final_evaluations(out, config, dev, temporal_dev, hold_dev)
        s.write(out / 'summary.json', dict(status='complete', pairs=pairs, evaluations=evaluations,
            elapsed_s=time.monotonic() - began, PPO_updates=0, physical_transitions=0))
    assert config == json.loads(json.dumps(identity()))
    s.write(out / 'integrity.json', {str(p.relative_to(out)): s.sha(p)
                                    for p in out.rglob('*') if p.is_file() and p.name != 'integrity.json'})
    print('HOLD_STUDY_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
