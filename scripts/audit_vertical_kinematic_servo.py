"""Strict replay and independent metric/stop audit of the q/v servo study."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from myo import vertical_kinematic_servo as baseline
from myo import vertical_kinematic_error as error_view
from myo import vertical_kinematic_reward as reward_view


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=baseline.ROOT/'runs/muscle_kinematic/fresh5')
    run=p.parse_args().run;torch.set_num_threads(1);torch.set_flush_denormal(True)
    metadata=json.loads((run/'best.zip.metadata.json').read_text())
    e=(reward_view if metadata['contract']['schema']==reward_view.SCHEMA else
        error_view if metadata['contract'].get('goal_view')=='target_minus_actual' else baseline)
    summary=json.loads((run/'summary.json').read_text());assert summary['final_evaluation_complete']
    initial=json.loads((run/'initial_evaluation.json').read_text())['combined']
    monitor=e.Monitor(anchor=initial['mean_profile_mse']);best=[initial['failures'],initial['mean_profile_mse']]
    best_steps=0;reason=None;probe_anchor=None
    for row in summary['history']:
        assert reason is None
        phase,start=monitor.phase,monitor.phase_start
        reason=monitor.observe(row['steps'],row['combined'])
        if phase=='probe' and row['steps']-start>=32768 and reason!='success':
            improved=row['combined']['mean_profile_mse']<=probe_anchor*.98
            reason=None if improved else 'motor_plateau'
            if improved:monitor.phase,monitor.phase_start,monitor.stale='post_probe',row['steps'],0
        if phase!=monitor.phase and monitor.phase=='probe':probe_anchor=monitor.anchor
        key=[row['combined']['failures'],row['combined']['mean_profile_mse']]
        if key<best:best,best_steps=key,row['steps']
    assert reason==summary['stop_reason'] and best_steps==summary['best_steps']
    assert asdict(monitor)==summary['monitor']
    replayed=0
    for label in ('best','last'):
        model,env,_=e.load(run/f'{label}.zip');expected=json.loads((run/f'{label}_evaluation.json').read_text())
        for split in ('train','validation','test'):
            actual=e.evaluate(model,env.dataset,split);assert actual==expected[split]
            replayed+=actual['total']
            for case in actual['cases']:
                a=np.asarray(case['samples']);qe,ve=a[:,1]-a[:,3],a[:,2]-a[:,4]
                np.testing.assert_allclose(case['q_rmse_mm'],np.sqrt(np.mean(qe**2))*1000,atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(case['v_rmse_mm_s'],np.sqrt(np.mean(ve**2))*1000,atol=1e-12,rtol=1e-12)
                assert np.all((a[:,5:9]>=0)&(a[:,5:9]<=1))
                assert len(a)==120 and case['control_decisions']==480
        if label=='best':
            gate=json.loads((run/'transfer_gate.json').read_text())
            for split in ('train','validation','test'):
                assert e.evaluate(model,env.dataset,split,starts=(0,90))==gate['panels'][split]
                replayed+=gate['panels'][split]['total']
        env.close()
    report=dict(passed=True,mean_cases_replayed=replayed,source_identity=True,
        independent_qv_rmse=True,best_selection_and_stop_replayed=True)
    (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
