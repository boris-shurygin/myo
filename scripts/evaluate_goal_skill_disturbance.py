"""Evaluate frozen GSU01 recovery over a registered external-force grid."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np
import torch

from myo import goal_skill_disturbance as d


def write(path, value):
    d.u.similarity.write(path, value)


def archive_sources(out, contract):
    bundle = out / 'source_bundle'
    for source in contract['sources']:
        target = bundle / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(d.ROOT / source, target)


def trace_file(out, key, rows, fine):
    path = out / 'traces' / (key + '.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, rows=rows, fine=fine)
    os.replace(temporary, path)
    return dict(trace=str(path.relative_to(out)), trace_sha=d.u.similarity.sha(path))


def run_preflight(out):
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    model, stack, _ = d.load_frozen()
    original = d.identities(model, stack)
    contract = d.contract(model, stack)
    write(out / 'protocol.json', contract)
    archive_sources(out, contract)
    env = d.DisturbanceEnv(stack, 'test')
    checks = {}
    try:
        task = d.u.compact_tasks('test')[0]
        env.reset(seed=0, options=dict(task=asdict(task)))
        p = env.physical
        snapshot = copy.deepcopy(p.snapshot())
        body = d.ForcePulse(env, d.Pulse(0., .01, .8)).body
        mujoco.mj_forward(p.model, p.data)
        baseline_acceleration = p.data.qacc.copy()
        muscle_qfrc = p.data.qfrc_applied.copy()
        acceleration_deltas = {}
        for force in (-1., 1.):
            p.data.xfrc_applied[body, 2] = force
            mujoco.mj_forward(p.model, p.data)
            delta = float((p.data.qacc-baseline_acceleration)[0])
            np.testing.assert_allclose(delta, force/p.config.mass_kg, atol=1e-11, rtol=0)
            np.testing.assert_array_equal(p.data.qfrc_applied, muscle_qfrc)
            np.testing.assert_array_equal(p.data.xfrc_applied[body, 3:], np.zeros(3))
            acceleration_deltas[str(force)] = delta
        p.restore(snapshot)
        assert not p.data.xfrc_applied.any()
        checks['acceleration_delta_m_s2'] = acceleration_deltas
        bank = d.controls(model, stack)
        prior = json.loads((d.u.OUT / 'final.json').read_text())['best']['test']['cases']
        controls = []
        for name, control in bank.items():
            reference = next(c for c in prior if c['task']['name'] == name)
            np.testing.assert_array_equal(control['rows'], np.asarray(reference['samples']))
            task = d.u.Task(**control['task'])
            result = d.summarize(task, d.Pulse(0., .01, .8), control['rows'], control['fine'], control)
            assert result['passed'] and result['strict_parent_passed']
            result.update(trace_file(out, result['id'], control['rows'], control['fine']))
            controls.append(result)
        checks['zero_controls_exact'] = len(controls)
        write(out / 'controls.json', controls)
        selected = next(v for v in bank.values() if v['task']['name'] == 'test_hold_-0.0055')
        probes = []
        for pulse in (d.Pulse(1., .01, .8), d.Pulse(-1., .04, 3.)):
            full, full_fine = d.continuation(env, model, selected, pulse, use_prefix=False)
            branch, branch_fine = d.continuation(env, model, selected, pulse)
            np.testing.assert_array_equal(full, branch)
            np.testing.assert_allclose(full_fine, branch_fine, atol=1e-12, rtol=0)
            prefix = full[:, 0] <= pulse.onset_s+1e-10
            np.testing.assert_array_equal(full[prefix], selected['rows'][prefix])
            assert not env.physical.data.xfrc_applied.any()
            result = d.summarize(d.u.Task(**selected['task']), pulse, branch, branch_fine, selected)
            assert abs(result['delivered_duration_s']-pulse.duration_s) < 1e-10
            result.update(trace_file(out, result['id'], branch, branch_fine))
            result['branch_max_fine_error'] = float(abs(full_fine-branch_fine).max())
            probes.append(result)
        checks['pulse_timing_and_branching'] = [dict(pulse=x['pulse'],
            delivered_impulse_N_s=x['delivered_impulse_N_s'],
            delivered_duration_s=x['delivered_duration_s'],
            branch_max_fine_error=x['branch_max_fine_error']) for x in probes]
        assert d.identities(model, stack) == original
        checks['frozen_weights_buffers_optimizer_counters'] = True
        checks['temporary_episodes'] = 12
        write(out / 'probes.json', probes)
        result = dict(status='passed', checks=checks, elapsed_s=time.monotonic()-started)
        write(out / 'verification.json', result)
        print('PREFLIGHT', json.dumps(result), flush=True)
    except Exception as error:
        write(out / 'verification.json', dict(status='failed', checks=checks,
              error=repr(error), elapsed_s=time.monotonic()-started))
        raise
    finally:
        env.close()


def run_main(out, preflight, resume):
    started = time.monotonic()
    verification = json.loads((preflight / 'verification.json').read_text())
    if verification['status'] != 'passed':
        raise ValueError('Pass preflight before running the registered force grid')
    model, stack, parent = d.load_frozen()
    contract = d.contract(model, stack)
    if json.loads((preflight / 'protocol.json').read_text()) != contract:
        raise ValueError('Main differs from the verified preflight contract')
    if resume:
        if json.loads((out / 'protocol.json').read_text()) != contract:
            raise ValueError('Do not change the protocol or frozen policy on resume')
        manifest = json.loads((out / 'controls_manifest.json').read_text())
        if d.u.similarity.sha(out / 'controls.pt') != manifest['sha']:
            raise ValueError('Control snapshots changed')
        bank = torch.load(out / 'controls.pt', map_location='cpu', weights_only=False)
        results = [json.loads(p.read_text()) for p in sorted((out / 'cases').glob('*.json'))]
        for result in results:
            if d.u.similarity.sha(out / result['trace']) != result['trace_sha']:
                raise ValueError('A completed case trace changed')
        previous = json.loads((out / 'progress.json').read_text())['elapsed_s']
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'cases').mkdir()
        write(out / 'protocol.json', contract)
        archive_sources(out, contract)
        write(out / 'environment.json', dict(python=__import__('sys').version,
            versions={name:importlib.metadata.version(name) for name in
                      ('torch', 'numpy', 'mujoco', 'gymnasium', 'stable-baselines3')},
            started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            resources='CPU12/nice0/idle I_O/Torch+OMP+BLAS1', parent_sha=parent['sha']))
        bank = d.controls(model, stack)
        baseline_results = []
        for control in bank.values():
            task = d.u.Task(**control['task'])
            result = d.summarize(task, d.Pulse(0., .01, .8), control['rows'], control['fine'], control)
            if not result['passed'] or not result['strict_parent_passed']:
                raise RuntimeError('Baseline did not pass; stop and inspect before force evaluation')
            result.update(trace_file(out, result['id'], control['rows'], control['fine']))
            baseline_results.append(result)
        write(out / 'controls.json', baseline_results)
        torch.save(bank, out / 'controls.pt')
        write(out / 'controls_manifest.json', dict(sha=d.u.similarity.sha(out / 'controls.pt')))
        results, previous = [], 0.
        write(out / 'progress.json', dict(status='running', completed=0, total=512,
              elapsed_s=time.monotonic()-started))
        print('CONTROLS', json.dumps(dict(passed=len(baseline_results), total=8)), flush=True)
    seen = {result['id'] for result in results}
    env = d.DisturbanceEnv(stack, 'test')
    try:
        for pulse in d.pulses():
            cell = []
            for control in bank.values():
                task = d.u.Task(**control['task'])
                key = d.case_id(task, pulse)
                if key in seen:
                    cell.append(next(r for r in results if r['id'] == key))
                    continue
                rows, fine = d.continuation(env, model, control, pulse)
                result = d.summarize(task, pulse, rows, fine, control)
                result.update(trace_file(out, key, rows, fine))
                write(out / 'cases' / (key + '.json'), result)
                results.append(result)
                seen.add(key)
                cell.append(result)
                write(out / 'progress.json', dict(status='running', completed=len(results), total=512,
                      elapsed_s=previous+time.monotonic()-started))
            if d.identities(model, stack) != contract['identities']:
                raise RuntimeError('Evaluation changed the frozen hierarchy')
            print('CELL', json.dumps(dict(pulse=asdict(pulse), passed=sum(r['passed'] for r in cell),
                  native_failures=sum(r['native_failed'] for r in cell),
                  coverage_exits=sum(r['coverage_exit'] for r in cell), completed=len(results))), flush=True)
        assert len(results) == 512
        assert d.identities(model, stack) == contract['identities']
        for path, digest in contract['sources'].items():
            if d.u.similarity.sha(d.ROOT / path) != digest:
                raise RuntimeError('An evaluation source changed: ' + path)
        write(out / 'final.json', dict(status='complete', protocol=contract, cases=results,
              controls=json.loads((out / 'controls.json').read_text()),
              frozen_unchanged=True, elapsed_s=previous+time.monotonic()-started))
        write(out / 'progress.json', dict(status='complete', completed=512, total=512,
              passed=sum(r['passed'] for r in results), native_failures=sum(r['native_failed'] for r in results),
              coverage_exits=sum(r['coverage_exit'] for r in results),
              elapsed_s=previous+time.monotonic()-started))
        print('DISTURBANCE COMPLETE', json.dumps(json.loads((out / 'progress.json').read_text())), flush=True)
    except Exception as error:
        write(out / 'progress.json', dict(status='interrupted', completed=len(results), total=512,
              error=repr(error), elapsed_s=previous+time.monotonic()-started))
        raise
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight', 'main'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', type=Path, default=d.OUT.parent/'preflight01')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    if args.mode == 'preflight':
        run_preflight(args.output or args.preflight)
    else:
        run_main(args.output or d.OUT, args.preflight, args.resume)
