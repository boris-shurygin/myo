"""Independently replay both final policies and recompute common-grid metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_length_fast as e


def read(path):
    return json.loads(Path(path).read_text())


def main(folder):
    torch.set_num_threads(1)
    initial = read(folder.parent/'preflight.json')
    resolved = read(folder/'protocol.json')
    assert resolved['sources'] == initial['source_sha256']
    checks = []
    for label, file in (('selected', 'best.zip'), ('last', 'last.zip')):
        model, env, meta = e.load(folder/file)
        assert meta['contract']['physics']['config']['frame_skip'] == 5
        for split in ('train', 'validation', 'test'):
            saved = read(folder/f'{label}_{split}.json')
            actual = e.evaluate(model, env.dataset, split)
            assert actual == saved
            for c in saved['cases']:
                x = np.asarray(c['samples'])
                assert x.shape == (120, 17), c['name']
                np.testing.assert_allclose(np.diff(x[:, 0]), .02, rtol=0, atol=1e-12)
                dl, dv = x[:, 1:3]-x[:, 5:7], x[:, 3:5]-x[:, 7:9]
                lr, vr = np.sqrt(np.mean(dl**2, axis=0)), np.sqrt(np.mean(dv**2, axis=0))
                mse = np.mean(.5*np.mean((dl/.005)**2, axis=1)+.5*np.mean((dv/.05)**2, axis=1))
                np.testing.assert_allclose(lr, c['length_rmse_m'], rtol=0, atol=1e-15)
                np.testing.assert_allclose(vr, c['velocity_rmse_m_s'], rtol=0, atol=1e-15)
                assert abs(mse-c['mse']) < 1e-12
                assert c['passed'] == bool(max(lr)<=.002 and max(vr)<=.02 and not c['failed'])
                assert c['control_decisions'] == 480
                assert np.all((x[:, 9:13]>=0)&(x[:, 9:13]<=1))
                assert np.min(x[:, 13:15]) >= 0
            checks.append(dict(checkpoint=label, split=split, replayed_cases=len(saved['cases']),
                               checkpoint_sha256=meta['checkpoint_sha256']))
        model.get_env().close()
    summary = read(folder/'summary.json')
    assert summary['status'] == 'complete'
    assert summary['trained_steps'] % 4096 == 0
    report = dict(passed=True, mean_cases_replayed=sum(c['replayed_cases'] for c in checks),
                  unchanged_sources=True, unchanged_dataset=e.sha256(env.dataset)==initial['dataset_sha256'], checks=checks)
    assert report['unchanged_dataset']
    (folder/'final_integrity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/muscle_length_fast/fresh5'))
    main(p.parse_args().output)
