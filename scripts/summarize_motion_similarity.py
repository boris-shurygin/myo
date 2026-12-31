"""Apply the registered descriptive readiness checks to frozen MS01 results."""
from __future__ import annotations

import json
from pathlib import Path

from scripts import study_motion_similarity as study


def rate(row):
    return row['correct']/row['eligible']


def main():
    out=study.OUT
    result=json.loads((out/'summary.json').read_text())
    evaluations=result['evaluations'];table={};gates={}
    for seed in (0,1):
        for objective in ('identity','family'):
            arm=f'seed{seed}_{objective}'
            table[arm]={}
            for tag in ('initial','best','last'):
                e=evaluations[arm][tag];r=e['rankings'][str(1e-4)]
                table[arm][tag]=dict(step=e['step'],M=e['dev']['M'],
                    dev_top1=e['dev']['own_top1'],family_relations=e['dev']['family_relations'],
                    fast_up=r['fast_up'],physical=r['physical'])
        own=evaluations[f'seed{seed}_family']['best'];control=evaluations[f'seed{seed}_identity']['best']
        ranks=own['rankings'][str(1e-4)];other=control['rankings'][str(1e-4)];fast=ranks['fast_up']
        g=dict(dev_own=all(x>=.95 for x in own['dev']['own_top1']),
            dev_family=own['dev']['family_relations']>=.9,
            fast_up=rate(fast)>=.8 and fast['inverted']/fast['eligible']<=.1,
            protected_families={name:rate(ranks['physical'][name])>=rate(other['physical'][name])-.1
                                for name in study.s.NAMES})
        g['passed']=g['dev_own'] and g['dev_family'] and g['fast_up'] and all(g['protected_families'].values())
        gates[str(seed)]=g
    source=Path(__file__)
    analysis=dict(status='complete',table=table,registered_gate=gates,
        all_seeds_pass=all(g['passed'] for g in gates.values()),
        sources={str(source):study.s.sha(source)},PPO_updates=0)
    study.s.write(out/'analysis.json',analysis)
    print(json.dumps(dict(gates=gates,fast_up={k:{t:v['fast_up'] for t,v in row.items()} for k,row in table.items()})),flush=True)


if __name__=='__main__':main()
