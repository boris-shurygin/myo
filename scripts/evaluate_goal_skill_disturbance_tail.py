"""Continue registered six-second failures to12s with unchanged frozen policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo import goal_skill_disturbance as d
from scripts.evaluate_goal_skill_disturbance import archive_sources, trace_file, write

PROTOCOL = d.ROOT / 'docs/goal-skill-disturbance-tail-protocol.md'
OUT = d.OUT / 'tail12'
PREFLIGHT = d.OUT / 'tail_preflight01'


class TailEnv(d.DisturbanceEnv):
    """Suppress the old task terminal while retaining5 middle ticks per upper."""

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the terminated recovery-tail episode')
        rows, reward, failed = [], 0., False
        while len(rows) < d.u.REPEAT:
            self.done = False
            _, r, _, truncated, info = super().step(action)
            assert not truncated
            rows.extend(info['rows'])
            reward += r
            failed = info['physical_failure']
            if failed or self.steps >= 600:
                break
        self.done = failed or self.steps >= 600
        if not failed:
            assert len(rows) == 5
        return self.observation(), reward, self.done, False, dict(rows=rows, physical_failure=failed)


def load():
    parent = json.loads((d.OUT / 'final.json').read_text())
    if parent['status'] != 'complete' or not parent['frozen_unchanged']:
        raise ValueError('Finish all GSD01 cases first')
    model, stack, _ = d.load_frozen()
    if d.contract(model, stack) != parent['protocol']:
        raise ValueError('The completed GSD01 contract changed')
    manifest = json.loads((d.OUT / 'controls_manifest.json').read_text())
    if d.u.similarity.sha(d.OUT / 'controls.pt') != manifest['sha']:
        raise ValueError('Parent control bank changed')
    bank = torch.load(d.OUT / 'controls.pt', map_location='cpu', weights_only=False)
    selected = [r for r in parent['cases'] if not r['passed'] and not r['native_failed']]
    sources = (PROTOCOL, Path(__file__), *d.SOURCES)
    contract = dict(study='GOAL-SKILL-DISTURBANCE-TAIL-01', version='1.0',
        parent_result_sha=d.u.similarity.sha(d.OUT / 'final.json'),
        identities=d.identities(model, stack), selected_ids=[r['id'] for r in selected],
        change='only horizon6->12s; keep first6s exact; no force after the original pulse',
        success='all final500ms within2mm/10mm_s and native survival',
        sources={str(p.relative_to(d.ROOT)):d.u.similarity.sha(p) for p in sources})
    return model, stack, parent, bank, selected, contract


def evaluate(env, model, original, baseline):
    pulse = d.Pulse(**original['pulse'])
    a, f = d.continuation(env, model, baseline, pulse)
    old_path = d.OUT / original['trace']
    assert d.u.similarity.sha(old_path) == original['trace_sha']
    with np.load(old_path) as old:
        old_a, old_f = old['rows'], old['fine']
        np.testing.assert_array_equal(a[:len(old_a)], old_a)
        np.testing.assert_allclose(f[:len(old_f)], old_f, rtol=0, atol=1e-12)
    assert (a[:len(old_a), 0] <= 6.+1e-9).all()
    if not a[:, 12].any():
        assert len(a) == 600 and len(f) == 2400
        np.testing.assert_allclose(np.diff(a[:, 0]), .02, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.diff(f[:, 0]), .005, rtol=0, atol=1e-12)
        assert (a[:, 5].reshape(-1, 5) == a[:, 5].reshape(-1, 5)[:, :1]).all()
    good = (abs(a[:, 1]-a[:, 3]) <= .002) & (abs(a[:, 2]-a[:, 4]) <= .010)
    final = a[:, 0] >= 11.5-1e-9
    passed = bool(a[-1, 0] >= 12.-1e-9 and not a[:, 12].any() and good[final].all())
    first = start = None
    for i in np.flatnonzero(a[:, 0] >= pulse.end_s-1e-9):
        if not good[i]:
            start = None
        elif start is None:
            start = i
        if start is not None and a[i, 0]-a[start, 0] >= .5-1e-9:
            first = float(max(0., a[start, 0]-pulse.end_s))
            break
    return dict(id=original['id'], task=original['task'], pulse=original['pulse'],
        passed6=original['passed'], passed12=passed, native_failed=bool(a[:, 12].any()),
        final_error_mm=float((a[-1, 1]-a[-1, 3])*1000),
        final_v_error_mm_s=float((a[-1, 2]-a[-1, 4])*1000),
        final_style=float(a[final, 8].mean()) if final.any() else None,
        recovery_delay_s=first, first6_exact=True,
        coverage_exit=bool((abs(f[:, 3]) > .018).any()),
        delivered_impulse_N_s=float(np.sum(f[:, 1]*f[:, 2]))), a, f


def run(mode, out, resume):
    model, stack, parent, bank, selected, contract = load()
    if not selected:
        out.mkdir(parents=True, exist_ok=True)
        write(out / 'final.json', dict(status='not_needed', selected=0, protocol=contract))
        print('TAIL NOT NEEDED', flush=True)
        return
    if mode == 'main':
        verification = json.loads((PREFLIGHT / 'verification.json').read_text())
        if verification['status'] != 'passed' or json.loads((PREFLIGHT / 'protocol.json').read_text()) != contract:
            raise ValueError('Pass the matching recovery-tail preflight first')
    if resume:
        if json.loads((out / 'protocol.json').read_text()) != contract:
            raise ValueError('Tail protocol changed on resume')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'cases').mkdir()
        write(out / 'protocol.json', contract)
        archive_sources(out, contract)
    if mode == 'preflight':
        scenarios = [parent['controls'][0], selected[0]]
    else:
        scenarios = parent['controls'] + selected
    started = time.monotonic()
    env = TailEnv(stack, 'test')
    reports = []
    try:
        for original in scenarios:
            path = out / 'cases' / (original['id'] + '.json')
            if path.exists():
                report = json.loads(path.read_text())
                assert d.u.similarity.sha(out / report['trace']) == report['trace_sha']
            else:
                report, a, f = evaluate(env, model, original, bank[original['task']['name']])
                report['control'] = original['pulse']['force_N'] == 0.
                report.update(trace_file(out, report['id'], a, f))
                write(path, report)
            reports.append(report)
            assert d.identities(model, stack) == contract['identities']
            print('TAIL', json.dumps({k:v for k,v in report.items() if k not in ('task', 'trace_sha')}), flush=True)
            write(out / 'progress.json', dict(completed=len(reports), total=len(scenarios),
                  elapsed_s=time.monotonic()-started))
        result = dict(status='passed' if mode == 'preflight' else 'complete',
            protocol=contract, cases=reports, selected=len(selected),
            controls_passed=sum(r['passed12'] for r in reports if r['control']),
            force_passed=sum(r['passed12'] for r in reports if not r['control']),
            frozen_unchanged=True, elapsed_s=time.monotonic()-started)
        write(out / ('verification.json' if mode == 'preflight' else 'final.json'), result)
        print('TAIL COMPLETE', json.dumps({k:v for k,v in result.items() if k not in ('protocol', 'cases')}), flush=True)
    except Exception as error:
        write(out / 'failure.json', dict(status='interrupted', error=repr(error), completed=len(reports)))
        raise
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight', 'main'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    run(args.mode, args.output or (PREFLIGHT if args.mode == 'preflight' else OUT), args.resume)
