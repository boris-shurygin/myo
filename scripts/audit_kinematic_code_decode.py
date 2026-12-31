"""Independent array/metric audit and plots for the frozen-code diagnostic."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_skills_full_bank as runtime
from myo.kinematic_code_probe import ridge_fit, ridge_predict

ROOT = runtime.ROOT
RUN = ROOT/'runs/kinematic_code_decode/KCD01'


def main():
    torch.set_num_threads(1)
    protocol = json.loads((RUN/'protocol.json').read_text())
    results = json.loads((RUN/'results.json').read_text())
    for name, sha in protocol['sources'].items():
        assert runtime.sha256(ROOT/name) == sha, name
        target = RUN/'sources'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    assert runtime.sha256(RUN/'protocol.snapshot.md') == protocol['sources']['docs/kinematic-code-decoding-protocol.md']
    for identity in protocol['identities'].values():
        path = Path(identity['checkpoint'])
        assert runtime.sha256(path) == identity['sha256']
        assert runtime.sha256(str(path)+'.metadata.json') == identity['metadata_sha256']
        meta = json.loads(Path(str(path)+'.metadata.json').read_text())
        for name, sha in meta['contract']['sources'].items():
            assert runtime.sha256(ROOT/name) == sha
    bank = {s: dict(np.load(RUN/f'{s}_arrays.npz')) for s in ('train','validation','test')}
    checked = 0
    for label, panels in results['panels'].items():
        prediction = dict(np.load(RUN/f'{label}_predictions.npz'))
        for split, panel in panels.items():
            data = bank[split]
            error = (prediction[split]-data['target']).reshape(-1, 3, 2)
            rows = []
            for case in panel['cases']:
                selected = data['name'] == case['name']
                e = error[selected]
                rmse = 1000*np.sqrt(np.mean(e**2, axis=0))
                mse = np.mean((e/np.array([.005,.01]))**2)
                np.testing.assert_allclose(rmse, case['rmse_mm_mm_s'], rtol=0, atol=1e-12)
                np.testing.assert_allclose(mse, case['M'], rtol=0, atol=1e-12)
                passed = bool((rmse[:,0] <= 1).all() and (rmse[:,1] <= 2).all())
                assert passed == case['passed']
                rows.append((mse, rmse, passed))
                checked += 1
            np.testing.assert_allclose(panel['M'], np.mean([r[0] for r in rows]), rtol=0, atol=1e-12)
            assert sum(r[2] for r in rows) == panel['passed']
    common = {}
    for origin in ('best','last'):
        raw = results['fitting'][origin+'_raw_mlp']['history']
        norm = results['fitting'][origin+'_norm_mlp']['history']
        assert all(p['lr'] == 3e-4 for p in raw if p['step'] <= 4096)
        assert all(p['lr'] == 3e-4 for p in norm if p['step'] <= 4096)
        common[origin] = []
        for step in (512, 1024, 2048, 4096):
            a = next(p for p in raw if p['step']==step)
            b = next(p for p in norm if p['step']==step)
            common[origin].append(dict(step=step, raw_M=a['M'], norm_M=b['M'],
                ratio=a['M']/b['M'], raw=a['panels'], normalized=b['panels']))
    # Closed-form fits are deterministic: archive coefficients and verify predictions.
    for label, field in (('best_linear','best_z'),('last_linear','last_z'),('reference_linear','raw')):
        fit = ridge_fit(bank['train'][field].astype(np.float64), bank['train']['target'])
        saved = dict(np.load(RUN/f'{label}_predictions.npz'))
        for split, data in bank.items():
            np.testing.assert_array_equal(ridge_predict(fit,data[field].astype(np.float64)),saved[split])
        np.savez(RUN/(label+'_coefficients.npz'),**fit)
    fig, axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    labels = ['best_linear','best_raw_mlp','best_norm_mlp','reference_mlp']
    x = np.arange(len(labels))
    for j, ax in enumerate(axes):
        for i, split in enumerate(('train','validation','test')):
            vals = [results['panels'][label][split]['rmse_mm_mm_s'][0][j] for label in labels]
            ax.bar(x+.25*(i-1), vals, .25, label=split)
        ax.set_xticks(x, ['Linear z','MLP raw z','MLP normalized z','MLP reference'], rotation=15)
        ax.set(ylabel=('Position RMSE, mm' if j==0 else 'Velocity RMSE, mm/s'), title='Reference at command time')
        ax.grid(axis='y',alpha=.25)
    axes[0].legend()
    fig.savefig(RUN/'readout_comparison.png',dpi=160);plt.close(fig)
    summary = dict(independent_clip_metrics=checked, clip_horizon_pairs=checked*3,
        common_update_comparison=common, source_and_origin_hashes_unchanged=True,
        linear_replay_exact=True, audit_source_sha256=runtime.sha256(__file__))
    (RUN/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
