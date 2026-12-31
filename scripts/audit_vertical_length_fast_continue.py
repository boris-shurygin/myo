"""Verify continuation identity, phase checkpoints and final physical metrics."""
import argparse
from dataclasses import asdict
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_length_fast_continue as e
from myo.vertical_motion_ppo import parameter_hash


def equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple, deque)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    elif hasattr(a, '__dict__'):
        assert type(a) is type(b)
        equal(vars(a), vars(b))
    else:
        assert a == b


def preflight(folder):
    parent = Path('runs/muscle_length_fast/fresh5/last.zip')
    a, ea, ma = e.previous.load(parent)
    b, eb, mb = e.load(folder/'start.zip')
    assert e.sha256(parent) == e.PARENT_SHA
    assert parameter_hash(a.policy) == parameter_hash(b.policy)
    equal(a.policy.optimizer.state_dict(), b.policy.optimizer.state_dict())
    equal(a.runtime_checkpoint, b.runtime_checkpoint)
    equal(a._last_obs, b._last_obs)
    equal(a.study['monitor'], b.study['monitor'])
    assert a.num_timesteps == b.num_timesteps == 196608
    e.verify_training_configuration(b)
    out = dict(passed=True, parent_sha256=e.sha256(parent), policy_sha256=parameter_hash(b.policy),
        exact_optimizer=True, exact_runtime_rng=True, exact_last_observation=True, exact_monitor=True,
        source_sha256=e.contract(eb.dataset)['sources'])
    a.get_env().close(); b.get_env().close()
    return out


def main(folder, only_preflight):
    torch.set_num_threads(1)
    checks = preflight(folder)
    if only_preflight:
        destination = folder.parent/'continuation_preflight.json'
    else:
        resolved = json.loads((folder/'protocol.json').read_text())
        assert resolved['sources'] == checks['source_sha256']
        count = 0
        for label, file in (('selected', 'best.zip'), ('last', 'last.zip')):
            model, env, meta = e.load(folder/file)
            for split in ('train', 'validation', 'test'):
                saved = json.loads((folder/f'{label}_{split}.json').read_text())
                assert e.evaluate(model, env.dataset, split) == saved
                for c in saved['cases']:
                    x = np.asarray(c['samples'])
                    assert not c['failed']
                    assert x.shape == (120, 17) and c['control_decisions'] == 480
                    np.testing.assert_allclose(np.diff(x[:, 0]), .02, rtol=0, atol=1e-12)
                    dl, dv = x[:, 1:3]-x[:, 5:7], x[:, 3:5]-x[:, 7:9]
                    lr, vr = np.sqrt(np.mean(dl**2, axis=0)), np.sqrt(np.mean(dv**2, axis=0))
                    mse = np.mean(.5*np.mean((dl/.005)**2, axis=1)+.5*np.mean((dv/.05)**2, axis=1))
                    np.testing.assert_allclose(lr, c['length_rmse_m'], rtol=0, atol=1e-15)
                    np.testing.assert_allclose(vr, c['velocity_rmse_m_s'], rtol=0, atol=1e-15)
                    assert abs(mse-c['mse']) < 1e-12
                    assert c['passed'] == bool(max(lr)<=.002 and max(vr)<=.02)
                    assert np.all((x[:, 9:13]>=0)&(x[:, 9:13]<=1)) and np.min(x[:, 13:15])>=0
                    count += 1
            model.get_env().close()
        phases = []
        for path in folder.glob('*_end.zip'):
            model, env, meta = e.load(path)
            phase = model.study['monitor']['phase']
            rate, k = e.PROTOCOL['phases'][phase]
            assert model.concentration == k and model.learning_rate <= rate
            phases.append(dict(file=path.name, phase=phase, lr=model.learning_rate, k=k))
            model.get_env().close()
        summary = json.loads((folder/'summary.json').read_text())
        start, start_env, _ = e.load(folder/'start.zip')
        monitor = e.Monitor(**start.study['monitor'])
        start.get_env().close()
        probe_anchor, reason = None, None
        transitions = []
        for row in summary['history'][summary['inherited_history_length']:]:
            old_phase, old_start = monitor.phase, monitor.phase_start
            reason = monitor.observe(row['steps'], dict(mean_profile_mse=row['m'],
                failures=row['failures'], successes=row['successes'], total=row['total']))
            if old_phase == 'probe' and row['steps']-old_start >= e.PROTOCOL['probe_steps']:
                progressed = row['m'] <= probe_anchor*(1-e.PROTOCOL['significant_fraction'])
                reason = None if progressed else 'motor_plateau'
                if progressed:
                    monitor.phase, monitor.phase_start, monitor.stale = 'post_probe', row['steps'], 0
            if old_phase != monitor.phase:
                transitions.append(dict(steps=row['steps'], old=old_phase, new=monitor.phase, anchor=monitor.anchor))
                if monitor.phase == 'probe':
                    probe_anchor = monitor.anchor
        assert asdict(monitor) == summary['monitor']
        assert reason == summary['stop_reason'] == 'motor_plateau'
        checks.update(monitor_replay=True, transitions=transitions,
            mean_cases_replayed=count, phase_checkpoints=phases,
            unchanged_dataset=e.sha256(env.dataset)==resolved['dataset_sha256'])
        assert checks['unchanged_dataset']
        destination = folder/'final_integrity.json'
    destination.write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps({k:v for k,v in checks.items() if k != 'source_sha256'}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/muscle_length_fast/continued5'))
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args()
    main(args.output, args.preflight_only)
