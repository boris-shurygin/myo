"""ARF01: choose a D fitting duration on predeclared dev-only criteria."""
import argparse
import json
import os
from pathlib import Path
import shutil

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_discriminator_geometry import write

PROTOCOL=Path('docs/acceleration-reward-fit-protocol.md')
DATA=Path('runs/acceleration_reward_studies/ARD01')


def eligible(panel):
    q=panel['quality']
    return q['rank_zero']>=.9 and q['legacy_margin']>=.02 and min(panel[x]['real']['mean'] for x in ('best','last'))>=.75


def dev_score(panel):
    return min(panel['macro_fork_rank'],panel['macro_corpus_fork_rank'])


def choose(panels):
    choices=[p for p in panels if eligible(p)]
    if not choices:return None
    best=max(dev_score(p) for p in choices)
    near=[p for p in choices if dev_score(p)>=best-.00625-1e-12]
    return max(near,key=lambda p:(p['macro_gain_rank'],-p['updates']))


def run(output):
    output.mkdir(parents=True,exist_ok=False);(output/'sources').mkdir()
    manifest=dict(study='ACC-REWARD-FIT-01',version='1.0',run='ARF01',
        sources={},inputs={},resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0)))
    for path in (Path(__file__),PROTOCOL):
        manifest['sources'][str(path)]=e.sha256(path);shutil.copy2(path,output/'sources'/path.name)
    for path in (DATA/'summary.json',DATA/'finite_panels.json',DATA/'continuous_panels.json'):
        manifest['inputs'][str(path)]=e.sha256(path)
    data=json.loads((DATA/'summary.json').read_text());assert data['status']=='complete'
    result=dict(status='complete',selected={},panels={},ppo_updates=0,d_updates=0)
    for arm in ('finite','continuous'):
        panels=data['arms'][arm]['panels'];pick=choose(panels)
        if pick is not None:
            path=DATA/f"{arm}_{pick['updates']}.pt"
            result['selected'][arm]=dict(path=str(path),sha256=e.sha256(path),updates=pick['updates'],
                dev_score=dev_score(pick),macro_gain_rank=pick['macro_gain_rank'])
        else:result['selected'][arm]=None
        result['panels'][arm]=[dict(updates=p['updates'],eligible=eligible(p),dev_score=dev_score(p),
            fork=p['macro_fork_rank'],corpus_fork=p['macro_corpus_fork_rank'],gain=p['macro_gain_rank'],
            classification=p['last_batch_terms']['classification'],rank_zero=p['quality']['rank_zero'],
            real_reward=p['last']['real']['mean'],fake_reward=p['last']['heldout_continuation']['reward']['mean']) for p in panels]
    write(output/'protocol.json',manifest);write(output/'summary.json',result)
    print(json.dumps(result['selected'],indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
