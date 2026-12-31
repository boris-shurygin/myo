"""AWA04: separate learned feedback oscillations from passive elastic ring-down."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_window_amp import FORK_INDICES, describe, network_hashes

PARENT = Path('runs/acceleration_window/ACC-WIN03')
DATA = Path('runs/acceleration_window_debug/AWA01')
PROTOCOL = Path('docs/acceleration-window-amp-debug.md')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'sources').mkdir()
    torch.set_num_threads(1)
    started = time.monotonic()
    manifest = dict(study='ACC-WIN03-DEBUG-01', version='1.3', run='AWA04',
        sources={}, parents={}, data={}, ppo_updates=0, d_updates=0,
        plan=dict(seconds=2., contexts=FORK_INDICES, controls=['policy_mean','held_first_mean','equilibrium']),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS,0), threads=1))
    for path in (Path(__file__), Path('scripts/audit_acceleration_window_amp.py'), PROTOCOL):
        manifest['sources'][str(path)] = e.sha256(path)
        shutil.copy2(path, output/'sources'/path.name)
    result = dict(status='running', parents={})
    for label, filename in (('best','best.zip'), ('last','last.zip')):
        model, _, _ = e.load(PARENT/filename, resume=True)
        original = network_hashes(model)
        manifest['parents'][str(PARENT/filename)] = e.sha256(PARENT/filename)
        path = DATA/label/'physical_snapshots.pt'
        manifest['data'][str(path)] = e.sha256(path)
        snapshots = torch.load(path, weights_only=False)
        env = e.WindowEnv()
        model.bind(env)
        cases = []
        for index in FORK_INDICES:
            env.restore(snapshots[index])
            first, _ = model.predict(env.observation(), deterministic=True)
            for mode in ('policy_mean','held_first_mean','equilibrium'):
                env.restore(snapshots[index])
                obs = env.observation()
                samples, failed = [], False
                for step in range(100):
                    if mode == 'policy_mean':
                        command, _ = model.predict(obs, deterministic=True)
                    else:
                        command = first if mode == 'held_first_mean' else e.native.witness()['baseline']
                    obs, reward, terminated, truncated, info = env.step(command)
                    assert not truncated
                    samples.append([step*e.DT, env.physical.position, env.physical.velocity,
                                    info['acceleration_m_s2'], *command, reward])
                    if terminated:
                        failed = True
                        break
                array = np.array(samples)
                cases.append(dict(index=index, mode=mode, failed=failed,
                    first_acceleration_rms=rms(array[:25,3]), last_acceleration_rms=rms(array[-25:,3]),
                    first_velocity_rms=rms(array[:25,2]), last_velocity_rms=rms(array[-25:,2]),
                    position_range=[float(array[:,1].min()), float(array[:,1].max())],
                    samples=samples))
        summary = {}
        for mode in ('policy_mean','held_first_mean','equilibrium'):
            group = [r for r in cases if r['mode'] == mode]
            summary[mode] = dict(failures=sum(r['failed'] for r in group),
                first_acceleration_rms=describe([r['first_acceleration_rms'] for r in group]),
                last_acceleration_rms=describe([r['last_acceleration_rms'] for r in group]),
                last_velocity_rms=describe([r['last_velocity_rms'] for r in group]))
        result['parents'][label] = dict(summary=summary, cases=cases)
        assert original == network_hashes(model)
        write(output/'protocol.json', manifest)
        write(output/'summary.json', result)
        print('FEEDBACK', label, summary, flush=True)
        model.get_env().close()
    for field in ('sources','parents','data'):
        assert all(e.sha256(Path(p)) == digest for p,digest in manifest[field].items())
    result.update(status='complete', elapsed_s=time.monotonic()-started,
                  original_networks_sources_data_unchanged=True, ppo_updates=0, d_updates=0)
    write(output/'summary.json', result)
    print('COMPLETE', result['elapsed_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
