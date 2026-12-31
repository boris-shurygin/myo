"""Summarize matched value-normalization runs in original reward units."""
import argparse
import json
from pathlib import Path

import numpy as np

from myo.train_vertical_ppo import write_json


def describe(summary):
    rows = summary['history']
    ppo = [r['ppo'] for r in rows]
    keys = ('value_raw_mse', 'value_post_raw_mse', 'critic_explained_variance',
            'critic_post_explained_variance', 'gradient_actor_norm_mean',
            'gradient_critic_norm_mean', 'gradient_actor_after_clip_norm_mean',
            'gradient_critic_after_clip_norm_mean', 'gradient_clip_scale_mean',
            'max_accepted_kl')
    metrics = {key:dict(first=ppo[0][key], last=ppo[-1][key],
                       median=float(np.median([p[key] for p in ppo if p[key] is not None])))
               for key in keys}
    curve = []
    for row in rows:
        if 'validation' in row:
            curve.append(dict(new_steps=row['steps']-summary['initial_steps'],
                **{split:{k:v for k,v in result.items() if k!='cases'}
                   for split,result in row['validation'].items()}))
    return dict(actual_steps=summary['trained_steps']-summary['initial_steps'],
        stop_reason=summary['stop_reason'], elapsed_s=summary['elapsed_s'],
        accepted_updates=sum(p['accepted_steps'] for p in ppo),
        kl_rejected_rollouts=sum(bool(p['rejected_kl']) for p in ppo),
        d_passed_rollouts=sum(r['quality']['passed'] for r in rows),
        d_updates=sum(r['quality']['updates'] for r in rows),
        metrics=metrics, curve=curve,
        first_rollout_sha256=ppo[0]['rollout_sha256'],
        final_value_statistics={k:ppo[-1][k] for k in
            ('value_running_mean', 'value_running_std', 'value_running_count')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--normalized', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summaries = {name:json.loads((path/'summary.json').read_text())
                 for name,path in (('raw',args.raw), ('normalized',args.normalized))}
    a,b = summaries.values()
    if (a['parent_sha256'] != b['parent_sha256'] or a['initial_steps'] != b['initial_steps']
            or a['requested_steps'] != b['requested_steps'] or a['initial_validation'] != b['initial_validation']
            or a['history'][0]['ppo']['rollout_sha256'] != b['history'][0]['ppo']['rollout_sha256']):
        raise ValueError('Unmatched initial conditions/budget/first rollout')
    if any(s['status']!='complete' for s in summaries.values()):
        raise ValueError('Training still running')
    report = dict(common_parent_sha256=a['parent_sha256'], first_rollout_identical=True,
        initial_validation_identical=True, final_test_opened=False,
        **{name:describe(s) for name,s in summaries.items()})
    write_json(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
