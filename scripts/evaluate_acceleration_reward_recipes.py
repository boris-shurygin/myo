"""Read-only APF01/APF02 comparison on the same previously pinned physical states."""
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from scripts import train_acceleration_reward_recipe as frozen
from scripts import train_acceleration_reward_online as online
from scripts.audit_acceleration_window_amp import network_hashes
from scripts.study_acceleration_reward_updates import ROOT,panel


def run():
    output=ROOT/'APC01';output.mkdir(exist_ok=False);(output/'sources').mkdir()
    torch.set_num_threads(1);started=time.monotonic()
    identities={}
    for run_name in ('APF01','APF02'):
        summary=json.loads((ROOT/run_name/'summary.json').read_text())
        assert summary['status']=='complete' and (ROOT/run_name/'final_evaluation.json').is_file()
        for label in ('start','best','last'):
            path=ROOT/run_name/(label+'.zip')
            identities[str(path)]=e.sha256(path)
    snapshots={name:ROOT/'ARU02'/f'{name}_test_snapshots.pt' for name in ('best','last')}
    identities.update({str(p):e.sha256(p) for p in snapshots.values()})
    sources=(Path(__file__),Path('scripts/study_acceleration_reward_updates.py'),
        Path(frozen.__file__),Path(online.__file__),Path('docs/acceleration-reward-comparison-protocol.md'))
    manifest=dict(study='ACC-REWARD-COMPARE-01',version='1.0',comparison='APC01',inputs=identities,
        sources={str(p):e.sha256(p) for p in sources},
        plan=dict(policy_selection='predeclared start and each run best/last; no reselection',
            contexts='same 16 ARU02 states',sampled_seeds=list(range(9701,9705)),
            commands_per_case=60,noise='native saved k and common multiplier729; mean isolates weights',updates=0),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for p in sources:shutil.copy2(p,output/'sources'/p.name)
    frozen.write(output/'protocol.json',manifest)
    starts=[]
    for name,loader in (('APF01',frozen),('APF02',online)):
        model,_=loader.load(ROOT/name/'start.zip');starts.append(network_hashes(model));model.get_env().close()
    assert starts[0]==starts[1],'A/B did not have identical network initialization'
    result=dict(status='running',initial_networks_equal=True,policies={})
    for run_name,label in (('APF01','start'),('APF01','best'),('APF01','last'),('APF02','best'),('APF02','last')):
        loader=frozen if run_name=='APF01' else online
        model,env=loader.load(ROOT/run_name/(label+'.zip'));before=network_hashes(model)
        training_snapshot=dict(position_m=env.physical.position,velocity_m_s=env.physical.velocity,
            time_s=env.physical.time)
        cases=[];panels={}
        for context,path in snapshots.items():
            selected=panel(model,torch.load(path,weights_only=False),tuple(range(9701,9705)))
            panels[context]=selected
            cases.extend([dict(context=context,**row) for row in selected['cases']])
        native_k=model.concentration
        if native_k==729.:
            matched_panels=panels
        else:
            model.concentration=729.;model.install_exploration()
            matched_panels={name:panel(model,torch.load(path,weights_only=False),tuple(range(9701,9705)))
                for name,path in snapshots.items()}
            for name in panels:
                old_mean=[c for c in panels[name]['cases'] if c['mode']=='mean']
                new_mean=[c for c in matched_panels[name]['cases'] if c['mode']=='mean']
                for old,new in zip(old_mean,new_mean):
                    np.testing.assert_allclose([old['m'],old['nearest_cost']],[new['m'],new['nearest_cost']],rtol=1e-6,atol=1e-6)
            model.concentration=native_k;model.install_exploration()
        assert before==network_hashes(model)
        summaries={}
        for mode in ('mean','sampled'):
            rows=[c for c in cases if c['mode']==mode]
            summaries[mode]=dict(cases=len(rows),failures=sum(c['failed'] for c in rows),
                m_mean=float(np.mean([c['m'] for c in rows])),m_max=max(c['m'] for c in rows),
                cost_mean=float(np.mean([c['nearest_cost'] for c in rows])),
                acceleration_rms_mean=float(np.mean([c['acceleration_rms'] for c in rows])),
                coverage_mean=float(np.mean([c['coverage'] for c in rows])))
        key=run_name+'/'+label
        matched_rows=[c for p in matched_panels.values() for c in p['cases'] if c['mode']=='sampled']
        matched_summary=dict(k=729.,cases=len(matched_rows),failures=sum(c['failed'] for c in matched_rows),
            m_mean=float(np.mean([c['m'] for c in matched_rows])),m_max=max(c['m'] for c in matched_rows),
            cost_mean=float(np.mean([c['nearest_cost'] for c in matched_rows])),
            coverage_mean=float(np.mean([c['coverage'] for c in matched_rows])))
        result['policies'][key]=dict(saved_k=native_k,training_snapshot=training_snapshot,
            summaries=summaries,panels=panels,matched_sampled=matched_summary,matched_panels=matched_panels)
        model.get_env().close();frozen.write(output/'summary.json',result)
        print('COMPARE',key,summaries,flush=True)
    assert all(e.sha256(p)==h for p,h in identities.items())
    result.update(status='complete',elapsed_s=time.monotonic()-started,inputs_unchanged=True)
    frozen.write(output/'summary.json',result)


if __name__=='__main__':run()
