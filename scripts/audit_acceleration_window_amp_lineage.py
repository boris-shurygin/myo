"""AWA05: the same perturbed physical states under historical policy weights."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_window_amp import describe, network_hashes

PARENT = Path('runs/acceleration_window/ACC-WIN03')
DATA = Path('runs/acceleration_window_debug/AWA01/best/physical_snapshots.pt')
PROTOCOL = Path('docs/acceleration-window-amp-debug.md')
INDICES = (64, 320, 576, 832)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'sources').mkdir()
    torch.set_num_threads(1)
    started = time.monotonic()
    snapshots = torch.load(DATA, weights_only=False)
    manifest = dict(study='ACC-WIN03-DEBUG-01', version='1.4', run='AWA05', sources={}, parents={},
        data_sha256=e.sha256(DATA), plan=dict(indices=INDICES, seconds=2., noise=False, ppo_updates=0,d_updates=0),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS,0), threads=1))
    for path in (Path(__file__), Path('scripts/audit_acceleration_window_amp.py'), PROTOCOL):
        manifest['sources'][str(path)] = e.sha256(path)
        shutil.copy2(path, output/'sources'/path.name)
    results = dict(status='running', parents={})
    for label, filename in (
        ('ready','ready.zip'), ('discovery_end','discovery_end.zip'), ('best','best.zip'),
        ('consolidation_end','consolidation_end.zip'), ('acquisition_end','acquisition_end.zip'),
        ('refinement_end','refinement_end.zip'), ('last','last.zip')):
        model, _, meta = e.load(PARENT/filename)
        original = network_hashes(model)
        manifest['parents'][str(PARENT/filename)] = e.sha256(PARENT/filename)
        env = e.WindowEnv()
        env.reward_evaluator = lambda history: 0.
        cases = []
        for index in INDICES:
            env.restore(snapshots[index])
            observation = torch.tensor(env.observation()[None], requires_grad=True)
            mean = model.policy.get_distribution(observation).distribution.mean[0]
            jacobian = np.stack([torch.autograd.grad(mean[m], observation, retain_graph=True)[0][0,12:27].numpy()
                                 for m in range(2)]) / e.ACC_SCALE
            obs = env.observation()
            acceleration, failed = [], False
            for _ in range(100):
                command, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(command)
                assert not truncated
                acceleration.append(info['acceleration_m_s2'])
                if terminated:
                    failed = True
                    break
            cases.append(dict(index=index, failed=failed,
                last_acceleration_rms=float(np.sqrt(np.mean(np.asarray(acceleration[-25:])**2))),
                command_history_jacobian_norm=float(np.linalg.norm(jacobian))))
        row = dict(parent_steps=meta['trained_steps'], failures=sum(r['failed'] for r in cases),
            last_acceleration_rms=describe([r['last_acceleration_rms'] for r in cases]),
            command_history_jacobian_norm=describe([r['command_history_jacobian_norm'] for r in cases]), cases=cases)
        results['parents'][label] = row
        assert original == network_hashes(model)
        write(output/'protocol.json', manifest)
        write(output/'summary.json', results)
        print('LINEAGE', label, row, flush=True)
        model.get_env().close()
    for field in ('sources','parents'):
        assert all(e.sha256(Path(p)) == digest for p,digest in manifest[field].items())
    assert e.sha256(DATA) == manifest['data_sha256']
    results.update(status='complete', elapsed_s=time.monotonic()-started,
                   ppo_updates=0, d_updates=0, original_networks_sources_data_unchanged=True)
    write(output/'summary.json', results)
    print('COMPLETE', results['elapsed_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
