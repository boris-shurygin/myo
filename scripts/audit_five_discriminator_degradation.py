"""Frozen conditional-D degradation curves; no optimizer or policy updates."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo import vertical_five_skills_reference_start as c


PROTOCOL = c.ROOT/'docs/five-discriminator-degradation-protocol.md'
RUN = c.ROOT/'runs/five_skills/K5C01/main'
LEVELS = np.linspace(0., 1., 9)
SCALE = np.array([.05, .1])
FREQUENCY = 5.
RIPPLE_SPEED = .002


def pulse(t, start, duration=.2):
    """Integral and value of a compact sin² velocity pulse, in SI units."""
    u = np.clip(np.asarray(t)-start, 0., duration)
    integral = u/2-duration*np.sin(2*np.pi*u/duration)/(4*np.pi)
    velocity = np.where((np.asarray(t)>start)&(np.asarray(t)<start+duration),
                        np.sin(np.pi*u/duration)**2, 0.)
    return integral, velocity


def corrupt(history, skill, kind, alpha, phase=0.):
    h = np.asarray(history, dtype=np.float64).reshape(-1, 16, 2)*SCALE
    result = h.copy()
    t = -c.DT*np.arange(16)
    speed = c.SPEEDS[skill]
    if kind in ('slow', 'reverse'):
        factor = 1-alpha*(2 if kind=='reverse' else 1)
        result[:, :, 0] = h[:, :1, 0]+factor*(h[:, :, 0]-h[:, :1, 0])
        result[:, :, 1] = factor*h[:, :, 1]
    elif kind in ('drift_up', 'drift_down'):
        dv = alpha*.004*(1 if kind=='drift_up' else -1)
        result += np.stack((dv*t, np.full_like(t, dv)), axis=-1)
    elif kind == 'ripple':
        w = 2*np.pi*FREQUENCY
        result += alpha*RIPPLE_SPEED*np.stack(
            ((np.sin(w*t+phase)-np.sin(phase))/w, np.cos(w*t+phase)), axis=-1)
    elif kind == 'pause':
        integral, velocity = pulse(t, -.25)
        end_integral, _ = pulse(0., -.25)
        result -= alpha*speed*np.stack((integral-end_integral, velocity), axis=-1)
    elif kind == 'translate':
        result[:, :, 0] += (2*alpha-1)*.005
    else:
        raise ValueError(kind)
    return (result/SCALE).astype(np.float32).reshape(-1, 32)


def modified_target(q0, skill, t, kind, alpha):
    result = c.profile(q0, skill, t)
    if kind == 'slow':
        result = np.array([q0+(1-alpha)*(result[0]-q0), (1-alpha)*result[1]])
    elif kind in ('drift_up', 'drift_down'):
        # Reuse the native smooth onset without modifying the physical state.
        direction = 1 if kind=='drift_up' else -1
        result = np.array([q0, 0.])+direction*alpha*.004/.005*(c.profile(0., 1, t))
    elif kind == 'ripple':
        w = 2*np.pi*FREQUENCY
        result += alpha*RIPPLE_SPEED*np.array([(1-np.cos(w*t))/w, np.sin(w*t)])
    elif kind == 'pause':
        integral, velocity = pulse(t, .35)
        result -= alpha*c.SPEEDS[skill]*np.array([integral, velocity])
    else:
        raise ValueError(kind)
    return result


def mathematical_checks():
    # Protect the demonstrated failure mode: independently distorted q and v.
    for kind in ('slow', 'drift_up', 'drift_down', 'ripple', 'pause'):
        for skill in range(5):
            t = np.linspace(.001, .899, 137)
            eps = 1e-6
            numeric = np.array([(modified_target(0., skill, x+eps, kind, .7)[0]-
                                 modified_target(0., skill, x-eps, kind, .7)[0])/(2*eps) for x in t])
            expected = np.array([modified_target(0., skill, x, kind, .7)[1] for x in t])
            np.testing.assert_allclose(numeric, expected, rtol=0, atol=1e-9)
    t = np.linspace(-.299, -.001, 137)
    p1, v = pulse(t, -.25)
    numeric = (pulse(t+1e-6, -.25)[0]-pulse(t-1e-6, -.25)[0])/2e-6
    np.testing.assert_allclose(numeric, v, rtol=0, atol=1e-9)
    return dict(target_derivative_checks=25*137, pulse_derivative_checks=len(t), passed=True)


def error_metrics(h, skill):
    h = np.asarray(h).reshape(-1, 16, 2)*SCALE
    return dict(v_rmse_mm_s=float(1000*np.sqrt(np.mean((h[:, :, 1]-c.SPEEDS[skill])**2))),
                v_mean_mm_s=float(1000*h[:, :, 1].mean()))


def synthetic(data):
    records, blocks = [], []
    for split in ('train', 'dev'):
        for demo in data['demonstrations'][split]:
            skill = demo['skill']
            original = np.asarray(demo['histories'][19:45])
            kinds = ('slow', 'reverse', 'pause') if skill else ('drift_up', 'drift_down')
            variants = [(kind, 0.) for kind in kinds]
            variants += [('ripple', phase) for phase in np.arange(4)*np.pi/2]
            variants += [('translate', 0.)]
            for kind, phase in variants:
                for alpha in LEVELS:
                    h = corrupt(original, skill, kind, alpha, phase)
                    if alpha == 0 and kind != 'translate':
                        np.testing.assert_array_equal(h, original)
                    distance = (h.astype(float)-original).reshape(-1, 16, 2)*SCALE
                    records.append(dict(panel='synthetic', split=split, context=demo['context'],
                        skill=skill, name=c.NAMES[skill], kind=kind, phase=float(phase),
                        alpha=float(alpha), count=len(h), **error_metrics(h, skill),
                        imposed_v_rmse_mm_s=float(1000*np.sqrt(np.mean(distance[:, :, 1]**2)))))
                    blocks.append(h)
    return records, blocks


def physical(dataset, lower, identity, data, out):
    world = c.base.World(dataset, lower, identity)
    records, blocks, traces = [], [], []
    exact_replays = 0
    try:
        for split in ('train', 'dev'):
            for context, start in enumerate(data['starts'][split]):
                for skill in range(5):
                    kinds = ('slow', 'ripple', 'pause') if skill else ('drift_up', 'drift_down', 'ripple')
                    demo = next(d for d in data['demonstrations'][split]
                                if d['skill']==skill and d['context']==context)
                    for kind in kinds:
                        for alpha in LEVELS:
                            world.restore(copy.deepcopy(start))
                            q0 = float(world.plants[0].position)
                            hs, trace, failures = [], [], []
                            for step in range(1, 46):
                                target = modified_target(q0, skill, step*c.DT, kind, alpha)
                                assert np.all(abs((target-c.TARGET_CENTER)/c.TARGET_SCALE)<=1+1e-12)
                                _, failed, _ = world.step_targets(target[None])
                                p = world.plants[0]
                                failures.append(bool(failed[0]))
                                hs.append((world.history[0]/SCALE).astype(np.float32).ravel().copy())
                                trace.append([p.time, p.position, p.velocity, *target,
                                              *p.excitation, *p.activation, bool(failed[0])])
                                if failed[0]:
                                    break
                            h, trace = np.asarray(hs), np.asarray(trace)
                            if alpha == 0:
                                np.testing.assert_array_equal(h, demo['histories'])
                                np.testing.assert_array_equal(trace[:, :9], demo['trace'][:, :9])
                                exact_replays += 1
                            selected = trace[19:45]
                            assert len(selected), 'Failure before the fixed scoring window'
                            records.append(dict(panel='physical', split=split, context=context,
                                skill=skill, name=c.NAMES[skill], kind=kind, phase=0.,
                                alpha=float(alpha), count=len(h[19:45]), failed=any(failures),
                                transitions=len(trace), q0_mm=q0*1000,
                                v_rmse_mm_s=float(1000*np.sqrt(np.mean((selected[:, 2]-c.SPEEDS[skill])**2))),
                                v_mean_mm_s=float(selected[:, 2].mean()*1000),
                                drift_mm=float((trace[-1, 1]-q0)*1000),
                                span_mm=float(np.ptp(trace[:, 1])*1000)))
                            blocks.append(h[19:45]); traces.append(trace)
                    print(f'PHYSICAL {split}/{context}/{c.NAMES[skill]} complete', flush=True)
                    c.write(out/'physical_progress.json', dict(branches=len(records), exact_replays=exact_replays))
    finally:
        world.close()
    assert len(records)==675 and exact_replays==75
    np.savez_compressed(out/'physical_traces.npz', traces=np.asarray(traces))
    return records, blocks, exact_replays


def actual(data, final):
    records, blocks = [], []
    for source in ('best', 'last'):
        for split in ('train', 'dev'):
            for case in final[source][split]['cases']:
                h = data['starts'][split][case['context']]['history'][0].copy()
                for row in case['burnin']:
                    h[1:] = h[:-1].copy(); h[0] = row[1:3]
                histories = []
                for row in case['samples']:
                    h[1:] = h[:-1].copy(); h[0] = row[1:3]
                    histories.append((h/SCALE).astype(np.float32).ravel().copy())
                records.append(dict(panel='actual', source=source, split=split, context=case['context'],
                    skill=case['skill'], name=case['name'], kind=source, phase=0., alpha=0.,
                    count=len(histories), v_rmse_mm_s=case['v_rmse_mm_s'],
                    v_mean_mm_s=case['v_mean_mm_s'], saved_rewards=np.array(case['samples'])[:, 9].tolist()))
                blocks.append(np.asarray(histories))
    return records, blocks


@torch.no_grad()
def score(model, h, ids):
    encoder = model.policy.mlp_extractor.encoder
    z = encoder(torch.as_tensor(c.canonical_references()))
    result = []
    for start in range(0, len(h), 1024):
        result.append(model.discriminator(torch.as_tensor(h[start:start+1024]),
                      z[torch.as_tensor(ids[start:start+1024])]).numpy().reshape(-1))
    d = np.concatenate(result)
    return d, np.maximum(0., 1-.25*(d-1)**2)


def rankings(records, tag, panel):
    groups = {}
    for row in records:
        if row['panel']!=panel or row['kind']=='translate':
            continue
        key = (row['name'], row['split'], row['context'], row['kind'], row['phase'])
        groups.setdefault(key, []).append(row)
    result = {}
    for name in c.NAMES:
        counts = dict(correct=0, inverted=0, flat=0, excluded_small_error_gap=0)
        for key, group in groups.items():
            if key[0]!=name:
                continue
            group.sort(key=lambda r:r['alpha'])
            for a, b in zip(group[:-1], group[1:]):
                gap = b['v_rmse_mm_s']-a['v_rmse_mm_s']
                if abs(gap)<.1:
                    counts['excluded_small_error_gap'] += 1
                    continue
                direction = np.sign(gap)*(a[tag]['reward_mean']-b[tag]['reward_mean'])
                counts['correct' if direction>1e-4 else 'inverted' if direction< -1e-4 else 'flat'] += 1
        counts['eligible'] = sum(counts[k] for k in ('correct', 'inverted', 'flat'))
        result[name] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=c.ROOT/'runs/five_D_degradation/FD02')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Preserve the previous audit attempt')
    started = time.monotonic()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    paths = [PROTOCOL, Path(__file__), c.DATA, RUN/'final.json']
    paths += [RUN/(tag+suffix) for tag in ('best', 'last') for suffix in ('.zip', '.zip.metadata.json')]
    file_hashes = {str(p):c.sha256(p) for p in paths}
    config = dict(study='FIVE-D-DEGRADATION-01', version='1.1', file_hashes=file_hashes,
                  levels=LEVELS.tolist(), ripple_speed_m_s=RIPPLE_SPEED,
                  optimizer_updates=0, check=mathematical_checks())
    c.write(out/'protocol.json', config)
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    (out/'protocol.md').write_bytes(PROTOCOL.read_bytes())
    lower, identity = c.load_lower()
    models, envs, hashes = {}, [], {}
    for tag in ('best', 'last'):
        model, env, _ = c.load(RUN/(tag+'.zip'), lower, identity)
        models[tag] = model; envs.append(env)
        hashes[tag] = [c.parameter_hash(model.policy), c.parameter_hash(model.discriminator)]
    lower_hash = c.parameter_hash(lower.policy)
    data = c.read_data()
    final = json.loads((RUN/'final.json').read_text())
    records, blocks = synthetic(data)
    print(f'SYNTHETIC {len(records)} curves points complete', flush=True)
    pr, ph, replays = physical(envs[0].dataset, lower, identity, data, out)
    ar, ah = actual(data, final)
    records += pr+ar; blocks += ph+ah
    ids = np.concatenate([np.full(len(h), r['skill'], dtype=np.int64) for r,h in zip(records, blocks)])
    h = np.concatenate(blocks)
    offsets = np.r_[0, np.cumsum([len(x) for x in blocks])]
    saved = dict(histories=h, ids=ids, offsets=offsets)
    max_reward_error = 0.
    for tag, model in models.items():
        d, reward = score(model, h, ids)
        saved['D_'+tag], saved['reward_'+tag] = d, reward
        for row, start, end in zip(records, offsets[:-1], offsets[1:]):
            dd, rr = d[start:end], reward[start:end]
            row[tag] = dict(D_mean=float(dd.mean()), D_min=float(dd.min()), D_max=float(dd.max()),
                            reward_mean=float(rr.mean()), zero_fraction=float((rr==0).mean()),
                            below_001_fraction=float((rr<.01).mean()))
            if row['panel']=='actual' and row['source']==tag:
                error = float(np.max(abs(rr-np.asarray(row['saved_rewards']))))
                max_reward_error = max(max_reward_error, error)
                np.testing.assert_allclose(rr, row['saved_rewards'], rtol=0, atol=1e-10)
        assert hashes[tag]==[c.parameter_hash(model.policy), c.parameter_hash(model.discriminator)]
    for row in records:
        row.pop('saved_rewards', None)
    np.savez_compressed(out/'windows_scores.npz', **saved)
    c.write(out/'records.json', records)
    assert lower_hash==c.parameter_hash(lower.policy)
    assert file_hashes=={str(p):c.sha256(p) for p in paths}
    assert all(not row['failed'] for row in pr)
    summary = dict(status='complete', optimizer_updates=0, model_hashes=hashes,
        lower_hash=lower_hash, frozen_hashes_unchanged=True, native_replays=replays,
        physical_cases=len(pr), physical_transitions=sum(r['transitions'] for r in pr),
        scored_windows=len(h), records=len(records), max_native_reward_error=max_reward_error,
        rankings={tag:{panel:rankings(records, tag, panel) for panel in ('synthetic','physical')}
                  for tag in models}, elapsed_s=time.monotonic()-started)
    c.write(out/'summary.json', summary)
    for env in envs:
        env.close()
    c.write(out/'integrity.json', {str(p.relative_to(out)):c.sha256(p) for p in out.rglob('*')
                                 if p.is_file() and p.name!='integrity.json'})
    print('AUDIT_COMPLETE '+json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
