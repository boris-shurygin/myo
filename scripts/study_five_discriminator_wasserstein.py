"""Matched D-only LS/W fitting and evaluation on the unchanged FD02 panel."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
from types import SimpleNamespace
import time

import numpy as np
import torch

from myo import five_discriminator_wasserstein as w
from scripts import audit_five_discriminator_degradation as audit

c = w.native
PROTOCOL = c.ROOT/'docs/five-discriminator-wasserstein-protocol.md'
PANEL = c.ROOT/'runs/five_D_degradation/FD02'
PARENTS = c.ROOT/'runs/five_skills/K5C01/main'
DEFAULT = c.ROOT/'runs/five_D_wasserstein/W01'


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, allow_nan=False)+'\n')


def source_identity():
    paths = [PROTOCOL, Path(__file__), Path(w.__file__), Path(audit.__file__),
             PANEL/'records.json', PANEL/'windows_scores.npz', PANEL/'complete_integrity.json', c.DATA]
    paths += [PARENTS/(tag+suffix) for tag in ('best', 'last') for suffix in ('.zip', '.zip.metadata.json')]
    return dict(schema=w.SCHEMA, study='FIVE-D-WASSERSTEIN-01', version='1.0',
        files={str(p):c.sha256(p) for p in paths}, updates=w.UPDATES,
        evaluations=list(w.EVALUATIONS), sampler_seed=w.SAMPLING_SEED,
        R1=w.R1, head_penalty=w.HEAD_PENALTY, weight_penalty=w.WEIGHT_PENALTY,
        grad_clip=w.GRAD_CLIP, optimizer='inherited native Adam3e-4 with moments',
        calibration='fixed parent replay under evaluated D; no panel statistics')


def identical(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys()==b.keys()
        for key in a:
            identical(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a)==len(b)
        for aa, bb in zip(a, b):
            identical(aa, bb)
    else:
        assert a==b


def native_ls_update(d, optimizer, arrays, indices):
    # Independent verbatim arithmetic/order from native SkillPPO.fit_discriminator.
    ix, wrong_ids, ri = indices
    real = arrays['real_h'][ix].clone().requires_grad_(True)
    ids = arrays['real_ids'][ix]
    wrong = d(real.detach(), arrays['codes'][wrong_ids])
    generated = d(arrays['replay_h'][ri], arrays['replay_codes'][ri])
    negative = .5*((wrong+1).square().mean()+(generated+1).square().mean())
    positive = d(real, arrays['codes'][ids])
    ls = .5*((positive-1).square().mean()+negative)
    gradient = torch.autograd.grad(positive.sum(), real, create_graph=True)[0]
    decay = sum(p.square().sum() for p in d.parameters() if p.ndim>1)
    loss = ls+.005*gradient.square().sum(-1).mean()+.01*d.head.weight.square().sum()+1e-4*decay
    optimizer.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(d.parameters(), 5.)
    optimizer.step()


def preflight(parent, out, identity):
    arrays = w.features(parent)
    d, opt, gen = w.clone(parent)
    other, old_opt, _ = w.clone(parent)
    indices = w.batch(parent, gen)
    w.update(d, opt, arrays, indices, 'ls')
    native_ls_update(other, old_opt, arrays, indices)
    identical(d.state_dict(), other.state_dict()); identical(opt.state_dict(), old_opt.state_dict())
    results = dict(native_LS_update_exact=True, resume={})
    for objective in ('ls', 'w'):
        d, opt, gen = w.clone(parent)
        w.update(d, opt, arrays, w.batch(parent, gen), objective)
        arm_identity = dict(**identity, objective=objective, parent='last', preflight=True)
        path = out/(objective+'.pt')
        w.save(path, d, opt, gen, 1, arm_identity, dict(mean=0., std=1.))
        clone, clone_opt, clone_gen, state = w.load(path, parent, arm_identity)
        assert state['updates']==1
        a = w.batch(parent, gen); b = w.batch(parent, clone_gen)
        identical(a, b)
        first = w.update(d, opt, arrays, a, objective)
        second = w.update(clone, clone_opt, arrays, b, objective)
        identical(first, second); identical(d.state_dict(), clone.state_dict())
        identical(opt.state_dict(), clone_opt.state_dict()); identical(gen.get_state(), clone_gen.get_state())
        results['resume'][objective] = dict(exact_next_update=True, loss=first['loss'])
    results.update(new_D_optimizer_calls_on_copies=8, PPO_updates=0)
    c.write(out/'verification.json', results)
    return results


def rank_records(rows, panel, tag, *, kind=None, skill=None, tolerance=1e-4):
    groups = {}
    for row in rows:
        if row['panel']!=panel or row['kind']=='translate':
            continue
        if kind is not None and row['kind']!=kind:
            continue
        if skill is not None and row['skill']!=skill:
            continue
        key = (row['name'], row['split'], row['context'], row['kind'], row['phase'])
        groups.setdefault(key, []).append(row)
    counts = dict(correct=0, inverted=0, flat=0, excluded_small_error_gap=0)
    for group in groups.values():
        group.sort(key=lambda r:r['alpha'])
        for a, b in zip(group, group[1:]):
            gap = b['v_rmse_mm_s']-a['v_rmse_mm_s']
            if abs(gap)<.1:
                counts['excluded_small_error_gap'] += 1
                continue
            improvement = np.sign(gap)*(a[tag]['reward_mean']-b[tag]['reward_mean'])
            counts['correct' if improvement>tolerance else 'inverted' if improvement< -tolerance else 'flat'] += 1
    counts['eligible'] = sum(counts[k] for k in ('correct', 'inverted', 'flat'))
    return counts


@torch.no_grad()
def evaluate(d, parent, arrays, base_rows, windows, directory, step):
    proxy = SimpleNamespace(policy=parent.policy, discriminator=d)
    scores, amp = audit.score(proxy, windows['histories'], windows['ids'])
    replay_scores = []
    for start in range(0, len(parent.replay_h), 1024):
        replay_scores.extend(d(arrays['replay_h'][start:start+1024],
                               arrays['replay_codes'][start:start+1024]).numpy().tolist())
    calibration = dict(mean=float(np.mean(replay_scores)), std=float(np.std(replay_scores)))
    linear = w.affine_reward(scores, **calibration)
    rows = []
    for record, start, end in zip(base_rows, windows['offsets'][:-1], windows['offsets'][1:]):
        row = dict(record)
        for tag, values in (('amp', amp), ('linear', linear), ('raw', scores)):
            value = values[start:end]
            row[tag] = dict(reward_mean=float(value.mean()), zero_fraction=float((value==0).mean()))
        rows.append(row)
    h = torch.as_tensor(parent.dev_h)
    all_codes = arrays['codes']
    code_scores = torch.stack([d(h, all_codes[k].expand(len(h), -1)) for k in range(5)], dim=1).numpy()
    ids = np.asarray(parent.dev_ids)
    real = code_scores[np.arange(len(h)), ids].copy()
    code_scores[np.arange(len(h)), ids] = -np.inf
    margin = (real-code_scores.max(axis=1))/max(calibration['std'], 1e-6)
    quality = {name:dict(top1=float((margin[ids==k]>0).mean()),
                         normalized_margin=float(margin[ids==k].mean())) for k,name in enumerate(c.NAMES)}
    table = {tag:{panel:{name:rank_records(rows, panel, tag, skill=k,
                                         tolerance=1e-8 if tag=='raw' else 1e-4)
                        for k,name in enumerate(c.NAMES)} for panel in ('physical', 'synthetic')}
             for tag in ('amp', 'linear', 'raw')}
    slow = {tag:rank_records(rows, 'physical', tag, kind='slow', skill=3,
                            tolerance=1e-8 if tag=='raw' else 1e-4) for tag in ('amp', 'linear', 'raw')}
    summary = dict(updates=step, calibration=calibration, dev_codes=quality,
                   rankings=table, fast_up_slow=slow, D_hash=c.parameter_hash(d),
                   score_min=float(scores.min()), score_max=float(scores.max()))
    np.savez_compressed(directory/f'scores_{step:06d}.npz', D=scores, amp=amp, linear=linear)
    c.write(directory/f'evaluation_{step:06d}.json', summary)
    append(directory/'evaluations.jsonl', summary)
    return summary, calibration


def prospective(w_result, ls_result):
    fast = w_result['fast_up_slow']['linear']
    eligible = fast['eligible']
    fast_ok = fast['correct']/eligible>=.8 and fast['inverted']/eligible<=.1
    codes_ok = all(r['top1']>=.9 for r in w_result['dev_codes'].values())
    protected = True
    for name in c.NAMES:
        a = w_result['rankings']['linear']['physical'][name]
        b = ls_result['rankings']['linear']['physical'][name]
        protected &= a['correct']/a['eligible']>=b['correct']/b['eligible']-.1
    return dict(passed=bool(fast_ok and codes_ok and protected), fast_up_order=fast_ok,
                dev_codes=codes_ok, other_physical_families=bool(protected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight', 'main'), required=True)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Preserve the previous study attempt')
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    identity = source_identity()
    c.write(out/'protocol.json', dict(identity=identity, mode=args.mode, python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
        CPU=sorted(os.sched_getaffinity(0)), nice=os.nice(0), PPO_updates=0))
    for path in (PROTOCOL, Path(__file__), Path(w.__file__), Path(audit.__file__)):
        dest = out/'sources'/path.relative_to(c.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(path.read_bytes())
    lower, lower_id = c.load_lower()
    lower_hash = c.parameter_hash(lower.policy)
    started = time.monotonic()
    results = {}
    if args.mode=='preflight':
        parent, env, _ = c.load(PARENTS/'last.zip', lower, lower_id)
        before = (c.parameter_hash(parent.policy), c.parameter_hash(parent.discriminator))
        results = preflight(parent, out, identity)
        assert before==(c.parameter_hash(parent.policy), c.parameter_hash(parent.discriminator))
        env.close()
    else:
        prior = json.loads((DEFAULT.parent/'preflight02'/'verification.json').read_text())
        prior_identity = json.loads((DEFAULT.parent/'preflight02'/'protocol.json').read_text())['identity']
        assert prior_identity==identity and prior['native_LS_update_exact']
        base_rows = json.loads((PANEL/'records.json').read_text())
        windows = np.load(PANEL/'windows_scores.npz')
        for tag in ('best', 'last'):
            parent, env, _ = c.load(PARENTS/(tag+'.zip'), lower, lower_id)
            original = (c.parameter_hash(parent.policy), c.parameter_hash(parent.discriminator))
            arrays = w.features(parent)
            assert len(parent.pending_h)==0 and len(parent.replay_h)==8192
            for objective in ('ls', 'w'):
                directory = out/(tag+'_'+objective); directory.mkdir()
                arm_identity = dict(**identity, parent=tag, objective=objective,
                    native_D_updates=parent.disc_updates, native_PPO_steps=parent.num_timesteps,
                    parent_replay_sha=__import__('hashlib').sha256(parent.replay_h.tobytes()+parent.replay_r.tobytes()).hexdigest())
                c.write(directory/'identity.json', arm_identity)
                d, optimizer, generator = w.clone(parent)
                evaluation, calibration = evaluate(d, parent, arrays, base_rows, windows, directory, 0)
                w.save(directory/'D_000000.pt', d, optimizer, generator, 0, arm_identity, calibration)
                arm_start = time.monotonic()
                stats = []
                try:
                    for step in range(1, w.UPDATES+1):
                        values = w.update(d, optimizer, arrays, w.batch(parent, generator), objective)
                        stats.append(values)
                        if step%512==0:
                            row = dict(updates=step, elapsed_s=time.monotonic()-arm_start,
                                       **{k:float(np.mean([r[k] for r in stats])) for k in stats[0]})
                            append(directory/'updates.jsonl', row); stats=[]
                            print('FIT '+tag+'_'+objective+' '+json.dumps(row), flush=True)
                        if step in w.EVALUATIONS:
                            evaluation, calibration = evaluate(d, parent, arrays, base_rows, windows, directory, step)
                            w.save(directory/f'D_{step:06d}.pt', d, optimizer, generator, step, arm_identity, calibration)
                            print('EVAL '+tag+'_'+objective+' '+json.dumps(dict(
                                updates=step, slow=evaluation['fast_up_slow'], dev=evaluation['dev_codes'])), flush=True)
                    results[tag+'_'+objective] = dict(stop_reason='comparison_budget',
                        updates=step, final=evaluation, elapsed_s=time.monotonic()-arm_start)
                except FloatingPointError as error:
                    c.write(directory/'failure.json', dict(updates_attempted=step, error=str(error)))
                    raise
                c.write(out/'progress.json', results)
                assert original==(c.parameter_hash(parent.policy), c.parameter_hash(parent.discriminator))
            env.close()
        results['prospective'] = {tag:prospective(results[tag+'_w']['final'],results[tag+'_ls']['final'])
                                  for tag in ('best', 'last')}
    assert lower_hash==c.parameter_hash(lower.policy)
    assert identity==source_identity()
    c.write(out/'summary.json', dict(status='complete', mode=args.mode, results=results,
        elapsed_s=time.monotonic()-started, native_models_unchanged=True, PPO_updates=0))
    c.write(out/'integrity.json', {str(p.relative_to(out)):c.sha256(p) for p in out.rglob('*')
                                 if p.is_file() and p.name!='integrity.json'})
    print('STUDY_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
