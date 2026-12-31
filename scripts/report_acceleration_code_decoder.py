"""Read-only validation and scientific figures for ACC-CODE-DECODE-01."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def audit(root):
    import torch
    from study_acceleration_code_decoder import (
        SCALE, decoder, inputs, labels, make_panel, metrics, native, sha, short, tensor_hash,
    )
    torch.set_num_threads(1)
    summary = json.loads((root/'summary.json').read_text())
    rows, checks = [], []
    for result in summary['cases']:
        folder = root/result['case']
        arrays = np.load(folder/'predictions.npz')
        for which in ('best', 'last'):
            path = folder/(which+'.pt')
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            contract = checkpoint['contract']
            assert contract == json.loads((folder/'contract.json').read_text())
            cls = native.NativeSkill if result['case'].startswith('native') else short.ShortSkill
            bank = tuple(cls(**s) for s in contract['references'])
            codes = np.array(contract['codes'], np.float32)
            net = decoder(); net.load_state_dict(checkpoint['weights'])
            for split in ('dev', 'test') if which == 'best' else ('dev',):
                panel = make_panel(bank, result['case'].startswith('native'), split)
                for key, value in panel.items():
                    np.testing.assert_array_equal(value, arrays[split+'_'+key])
                x = torch.tensor(inputs(codes, panel['ids'], panel['phase'], panel['rate'], result['mode']))
                with torch.no_grad(): prediction = net(x).numpy()*SCALE
                if which == 'best':
                    np.testing.assert_array_equal(prediction, arrays[split+'_prediction'])
                    expected = result['metrics'][split]
                else:
                    trace = json.loads((folder/'trace.json').read_text())
                    expected = trace[-1]['dev']
                    assert checkpoint['update'] == trace[-1]['update'] == result['updates']
                actual = metrics(prediction.astype(np.float64), panel, bank)
                np.testing.assert_allclose(actual['macro_normalized_mse'], expected['macro_normalized_mse'], rtol=2e-6)
                checks.append(dict(case=result['case'], checkpoint=which, split=split,
                                   checkpoint_sha256=sha(path), exact_labels=True,
                                   exact_prediction=(which == 'best'), metric_reproduced=True))
        test = result['metrics']['test']
        rows.append(dict(case=result['case'], updates=result['updates'], best=result['best_update'],
                         stop=result['stop_reason'], macro_nrmse=test['macro_nrmse'],
                         rmse_0=test['rmse_m_s2'][0], rmse_40=test['rmse_m_s2'][1], rmse_80=test['rmse_m_s2'][2],
                         worst_profile_horizon_nrmse=max(max(r['nrmse']) for r in test['cases']),
                         decoder_pass=test['success']))
    with (root/'table.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    z = np.load(root/'codes_and_references.npz')['nine_codes'].astype(np.float64)
    distances = np.linalg.norm(z[:, None]-z[None], axis=-1)[np.triu_indices(9, 1)]
    # All traces and identities are inspected; no new model selection happens here.
    # The live study document receives its closing journal after the run. Its
    # pre-training snapshot, unlike that journal, is an immutable experiment input.
    unchanged = all(sha(root/'protocol.snapshot.md' if name == 'docs/acceleration-code-decoding-protocol.md'
                        else root.parents[2]/name) == digest
                    for name, digest in summary['protocol']['immutable_sha256'].items())
    assert unchanged
    report = dict(rows=rows, reload_checks=checks, all_frozen_inputs_valid=unchanged,
                  min_code_distance=float(distances.min()), max_code_distance=float(distances.max()),
                  note='Known-profile interpolation; no new physical states, motor learning, or latent generalization.')
    (root/'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['rows'], indent=2))


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    summary = json.loads((root/'summary.json').read_text())
    styles = dict(native_phase=('Phase only', '#888888'),
                  native_failed_code=('Code of failed policy', '#287d8e'),
                  native_success_code=('Code of successful policy', '#bc6a30'),
                  nine_phase=('Phase only', '#888888'), nine_code=('Frozen code', '#287d8e'),
                  nine_onehot=('Explicit skill ID', '#bc6a30'))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for result in summary['cases']:
        trace = json.loads((root/result['case']/'trace.json').read_text())
        ax = axes[0 if result['case'].startswith('native') else 1]
        label, color = styles[result['case']]
        ax.plot([r['update'] for r in trace], [r['dev']['macro_nrmse'] for r in trace], label=label, color=color)
    for ax, title in zip(axes, ('One recorded profile', 'Nine existing profiles')):
        ax.set(title=title, xlabel='Decoder gradient updates', ylabel='Dev macro NRMSE', yscale='log')
        ax.legend(fontsize=9); ax.grid(alpha=.15)
    fig.suptitle('Frozen motion encoder; no PPO, no discriminator updates')
    for ext in ('png', 'svg'): fig.savefig(root/('learning.'+ext), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for index, name in enumerate(('native_phase', 'native_failed_code', 'native_success_code')):
        data = np.load(root/name/'predictions.npz')
        for h, ax in enumerate(axes):
            if index == 0: ax.plot(data['test_phase'], data['test_target'][:, h], color='black', lw=2, label='Target')
            label, color = styles[name]
            ax.plot(data['test_phase'], data['test_prediction'][:, h], color=color, label=label)
    for h, ax in enumerate(axes):
        ax.set(title=f'Interval starting at +{(0,40,80)[h]} ms', xlabel='Phase fraction', ylabel='Acceleration, m/s²')
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    for ext in ('png', 'svg'): fig.savefig(root/('native_profile.'+ext), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout='constrained')
    result = next(r for r in summary['cases'] if r['case'] == 'nine_code')
    for j, name in enumerate(('nine_phase', 'nine_code', 'nine_onehot')):
        data = np.load(root/name/'predictions.npz')
        for i, ax in enumerate(axes.flat):
            mask = data['test_ids'] == i
            mask &= data['test_rate'] == data['test_rate'][mask].min()
            if j == 0: ax.plot(data['test_phase'][mask], data['test_target'][mask, 0], color='black', lw=2, label='Target')
            label, color = styles[name]
            ax.plot(data['test_phase'][mask], data['test_prediction'][mask, 0], color=color, label=label)
            ax.set(title=result['metrics']['test']['cases'][i]['skill'].replace('train_', ''),
                   xlabel='Phase fraction', ylabel='Acceleration, m/s²')
            ax.grid(alpha=.15)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Known nine-profile bank, held-out tempo 0.9; current interval')
    for ext in ('png', 'svg'): fig.savefig(root/('nine_profiles.'+ext), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/acceleration_code_decoding/ACD01'))
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.plot_only:
        plot(args.root)
    else:
        # Absolute paths keep original-file hash verification independent of cwd.
        audit(args.root.resolve())
