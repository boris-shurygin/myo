"""Strictly replay CALM motor checkpoints and independently check physical scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from myo import vertical_servo_calm as c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=c.ROOT/'runs/servo_skills/calm1')
    args=p.parse_args();run=args.run
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    summary=json.loads((run/'summary.json').read_text())
    assert summary['final_evaluation_complete']
    evaluations=[json.loads(s) for s in (run/'evaluations.jsonl').read_text().splitlines()]
    monitor=c.Monitor();monitor.anchor=evaluations[0]['mean_profile_mse']
    stop=None
    for row in evaluations[1:]:
        assert stop is None
        stop=monitor.observe(row['steps'],row)
    from dataclasses import asdict
    assert stop==summary['study']['stop_reason']
    assert asdict(monitor)==summary['study']['monitor']
    best=min(evaluations,key=lambda x:(x['failures'],x['mean_profile_mse']))
    assert best['steps']==summary['study']['best_steps']
    updates=[json.loads(s) for s in (run/'updates.jsonl').read_text().splitlines()]
    assert sum(x['accepted_steps'] for x in updates)==summary['accepted_PPO_updates']
    assert summary['lower_decisions']==4*summary['steps']
    dataset,(lower,_)=c.ServoDataset(),c.load_servo()
    before=c.parameter_hash(lower.policy);rows=[]
    for name in ('best','last'):
        model,env,meta=c.load(run/f'{name}.zip',lower)
        expected=json.loads((run/f'{name}_evaluation.json').read_text())
        assert model.skill_contract==c.contract(dataset)
        for split in ('train','validation','test'):
            actual=c.evaluate(model,dataset,lower,split)
            assert actual==expected[split],(name,split)
            for case in actual['cases']:
                a=np.asarray(case['samples'])
                qe,ve=a[:,1]-a[:,3],a[:,2]-a[:,4]
                np.testing.assert_allclose(case['q_rmse_mm'],np.sqrt(np.mean(qe**2))*1000,atol=0,rtol=0)
                np.testing.assert_allclose(case['v_rmse_mm_s'],np.sqrt(np.mean(ve**2))*1000,atol=0,rtol=0)
                assert np.all((a[:,9:13]>=0)&(a[:,9:13]<=1))
            rows.append(dict(checkpoint=name,split=split,cases=actual['total'],exact=True))
        env.close()
    assert before==c.parameter_hash(lower.policy)
    report=dict(passed=True,strict_replays=rows,lower_unchanged=True,source_identity=True,
        independent_qv_rmse=True,monitor_stop_replayed=True,best_selection_replayed=True)
    (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
