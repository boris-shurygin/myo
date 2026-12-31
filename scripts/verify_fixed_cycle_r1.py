"""Independent physical-history and checkpoint checks for the closed R1 panel."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_kinematic_fixed_cycle as c

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/kinematic_fixed_cycle/KR01'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    manifest = json.loads((RUN / 'integrity.json').read_text())
    for path, digest in manifest['files'].items():
        assert sha(RUN / path) == digest, path
    protocol = json.loads((RUN / 'protocol.json').read_text())
    for path, digest in protocol['sources'].items():
        assert sha(ROOT / path) == sha(RUN / 'sources' / path) == digest
    summary = json.loads((RUN / 'summary.json').read_text())
    data = np.load(RUN / 'test_data.npz')
    rows = json.loads((RUN / 'test_physical_traces.json').read_text())
    reconstructed = 0
    for row in rows:
        raw = np.asarray(row['trace']).astype(np.float32)
        histories = np.asarray([(raw[i - np.arange(16)] / [.05, .1]).astype(np.float32).ravel()
                                for i in range(50, len(raw))])
        np.testing.assert_array_equal(histories, data[row['name']])
        assert row['physical_failures'] == 0
        reconstructed += len(histories)
    lower, identity = c.load_lower()
    model, env, _ = c.load(ROOT / 'runs/kinematic_fixed_cycle/KF01/sine1/last.zip', lower, identity)
    z = torch.as_tensor(np.load(RUN / 'data.npz')['z'])
    score_checks, optimizer_checks = 0, 0
    for run in summary['runs']:
        for which in ('best', 'last'):
            state = torch.load(RUN / run['name'] / f'{which}.pt', weights_only=False)
            for value in state['optimizer']['state'].values():
                assert int(value['step']) == 1208 + state['updates']
                optimizer_checks += 1
    for panel in summary['test']:
        directory = RUN / panel['name']
        checkpoint = torch.load(directory / 'last.pt', weights_only=False)
        discriminator = copy.deepcopy(model.discriminator)
        discriminator.load_state_dict(checkpoint['D'])
        scores = np.load(directory / 'test_scores.npz')
        for key in scores.files:
            with torch.no_grad():
                predictions = []
                for i in range(0, len(data[key]), 1024):
                    x = torch.as_tensor(data[key][i:i + 1024])
                    predictions.append(discriminator(x, z.expand(len(x), -1)).numpy())
            computed = np.concatenate(predictions)
            np.testing.assert_array_equal(computed, scores[key])
            rewards = np.clip(1 - ((computed - 1) / 2)**2, 0, None)
            report = panel['report'][key]
            np.testing.assert_allclose(rewards.mean(), report['reward_mean'], rtol=0, atol=1e-12)
            assert float((computed > 0).mean()) == report['positive_fraction']
            assert float((computed < 0).mean()) == report['negative_fraction']
            score_checks += 1
    assert c.parameter_hash(model.policy) == protocol['frozen']['policy']
    assert c.parameter_hash(lower.policy) == protocol['frozen']['lower']
    assert c.parameter_hash(model.discriminator) == protocol['frozen']['D']
    env.close()
    result = dict(archived_hashes_exact=True, source_hashes_exact=True,
                  reconstructed_new_physical_histories=reconstructed,
                  reloaded_test_score_arrays_exact=score_checks,
                  Adam_parameter_step_counters_exact=optimizer_checks,
                  frozen_hashes_exact=True)
    (RUN / 'independent_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    post = [ROOT / 'scripts/report_fixed_cycle_r1.py', Path(__file__), RUN / 'report_table.json',
            RUN / 'sensitivity.png', RUN / 'independent_verification.json']
    manifest['postprocessing'] = {str(p.relative_to(ROOT)): sha(p) for p in post}
    (RUN / 'integrity.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
