"""Summarize physical reward ordering separately from raw D-score ordering."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from myo import vertical_five_skills_reference_start as c


def main():
    out = c.ROOT/'runs/five_D_degradation/FD02'
    rows = json.loads((out/'records.json').read_text())
    result = dict(posthoc_description='Separate raw-D mean ordering from clipped per-window reward; no reward changes',
                  records_sha=c.sha256(out/'records.json'), source_sha=c.sha256(Path(__file__)))
    for tag in ('best', 'last'):
        groups = {}
        for r in rows:
            if r['panel']=='physical' and r['skill']==3 and r['kind']=='slow':
                groups.setdefault((r['split'], r['context']), []).append(r)
        counts = dict(D_correct=0, D_inverted=0, D_flat=0,
                      reward_correct=0, reward_inverted=0, reward_flat=0,
                      reward_flat_D_correct=0, reward_flat_D_inverted=0)
        for group in groups.values():
            group.sort(key=lambda r:r['alpha'])
            for a, b in zip(group, group[1:]):
                gap = b['v_rmse_mm_s']-a['v_rmse_mm_s']
                if abs(gap)<.1:
                    continue
                d = np.sign(gap)*(a[tag]['D_mean']-b[tag]['D_mean'])
                r = np.sign(gap)*(a[tag]['reward_mean']-b[tag]['reward_mean'])
                counts['D_correct' if d>1e-8 else 'D_inverted' if d< -1e-8 else 'D_flat'] += 1
                counts['reward_correct' if r>1e-4 else 'reward_inverted' if r< -1e-4 else 'reward_flat'] += 1
                if abs(r)<=1e-4:
                    if d>1e-8:
                        counts['reward_flat_D_correct'] += 1
                    if d< -1e-8:
                        counts['reward_flat_D_inverted'] += 1
        result[tag] = dict(fast_up_slow_ordering=counts, physical_curves={})
        for kind in ('slow', 'ripple', 'pause'):
            selected = [r for r in rows if r['panel']=='physical' and r['skill']==3 and r['kind']==kind]
            curves = []
            for alpha in np.linspace(0, 1, 9):
                rr = [r for r in selected if r['alpha']==alpha]
                curves.append(dict(alpha=float(alpha),
                    v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rr])),
                    reward=float(np.mean([r[tag]['reward_mean'] for r in rr])),
                    zero_fraction=float(np.mean([r[tag]['zero_fraction'] for r in rr]))))
            result[tag]['physical_curves'][kind] = curves
        result[tag]['actual_fast_up_reward'] = {
            source:float(np.mean([r[tag]['reward_mean'] for r in rows
                                  if r['panel']=='actual' and r['skill']==3 and r['source']==source]))
            for source in ('best', 'last')}
    c.write(out/'interpretation.json', result)
    print(json.dumps({tag:result[tag]['fast_up_slow_ordering'] for tag in ('best', 'last')}))


if __name__ == '__main__':
    main()
