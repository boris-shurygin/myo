"""Replay the stopping/selection protocol and check actual long-run budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from myo.vertical_joint_training import PlateauMonitor, load_training, sha, sources
from myo.vertical_motion_ppo import parameter_hash


def rank(result):
    return (result['passed'],min(c['in_tolerance'] for c in result['cases']),-result['scored_rmse_m'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path('runs/vertical_joint_extended'))
    args=p.parse_args(); root=args.directory
    plan=json.loads((root/'plan.json').read_text())
    state=json.loads((root/'summary.json').read_text())
    assert plan['sources']==sources() and sha(root/'runner.py')==plan['runner_sha256']
    assert state['status'] in ('train_development_plateau','total_budget_cap')
    monitor=PlateauMonitor(plan['minimum_new_steps'],plan['patience'])
    monitor.observe(0,state['baseline'])
    best,best_steps=rank(state['baseline']['validation_mean']),0
    for row in state['history']:
        monitor.observe(row['new_steps'],row['results'])
        assert monitor.history[-1]==row['monitor']
        current=rank(row['results']['validation_mean'])
        if current>best:best,best_steps=current,row['new_steps']
    assert monitor.__dict__==state['monitor']
    assert best_steps==state['best_steps']
    steps=state['new_native_steps']
    if state['status']=='train_development_plateau':
        assert steps>=plan['minimum_new_steps'] and monitor.stale>=plan['patience']
    else:
        assert steps==plan['new_cap']
    assert state['total_native_steps']==steps+plan['pilot_native_steps']<=plan['total_cap']
    rows=[json.loads(s) for s in (root/'updates.jsonl').read_text().splitlines()]
    assert [r['new_steps'] for r in rows]==list(range(1280,steps+1,1280))
    accepted={n:sum(r['updates'][n]['accepted_steps'] for r in rows) for n in ('lower','upper')}
    assert accepted==state['accepted_updates']
    for row in rows:
        assert sum(row['exposure'].values())==1280
        assert row['upper_decisions']==256
        for n in ('lower','upper'):
            assert row['likelihood'][n]['max_log_error']<.002
            assert row['updates'][n]['max_accepted_kl']<=.03
        assert (root/f"rollout_{row['new_steps']}.npz").is_file()
    traces=np.concatenate([np.load(root/f"rollout_{r['new_steps']}.npz")['traces'] for r in rows])
    assert len(traces)==steps and not traces[:,11].any()
    episodes=[]
    for i in range(steps//300):
        a=traces[i*300:(i+1)*300]
        assert abs(a[0,2]-.02)<1e-8 and abs(a[-1,2]-6.)<1e-8
        case=i%8; valid=a[:,2]>=(1.4 if case>=4 else .4)
        fraction=float(((abs(a[:,3]-a[:,5])<=.002)&(abs(a[:,4]-a[:,6])<=.01))[valid].mean())
        episodes.append(dict(case=case,passed=fraction>=.9,fraction=fraction))
    outcomes={str(k):dict(passed=sum(e['passed'] for e in episodes if e['case']==k),
        total=sum(e['case']==k for e in episodes),
        best_fraction=max(e['fraction'] for e in episodes if e['case']==k)) for k in range(8)}
    upper,lower,collector,stored_monitor,stored=load_training(root/'last')
    assert collector.native_total==steps and stored_monitor.__dict__==state['monitor']
    initial=json.loads((root/'initial/metadata.json').read_text())
    assert lower.num_timesteps-initial['lower_steps']==steps
    assert upper.num_timesteps-initial['upper_steps']==steps//5
    assert parameter_hash(lower.policy.mlp_extractor.encoder)==state['frozen']['encoder']
    assert parameter_hash(lower.policy.mlp_extractor.predictor)==state['frozen']['predictor']
    assert stored['status']==state['status'] and stored['best_steps']==state['best_steps']
    collector.close()
    result=dict(status=state['status'],new_steps=steps,total_steps=state['total_native_steps'],
        checked_blocks=len(rows),accepted_updates=accepted,best_steps=best_steps,
        stale=monitor.stale,monitor_replay_exact=True,last_training_reload=True,
        training_case_outcomes=outcomes,
        rejected={n:sum(len(r['updates'][n]['rejected_kl']) for r in rows) for n in ('lower','upper')},
        backoffs={n:sum('backoff_to' in r['updates'][n] for r in rows) for n in ('lower','upper')})
    (root/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
