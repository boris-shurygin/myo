"""APR01: read-only ten-second replays separate transient matching from skill."""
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
from scripts.study_acceleration_reward_updates import ROOT

PROTOCOL=Path('docs/acceleration-reward-replay-protocol.md')


def trace(model,env, *, oracle=False):
    obs=env.observation();rows=[]
    witness=e.native.witness()['commands'] if oracle else None
    before=network_hashes(model)
    for index in range(500):
        if oracle:
            action=witness[index if index<5 else 5+(index-5)%25]
        else:action,_=model.predict(obs,deterministic=True)
        obs,reward,terminated,truncated,info=env.step(action);assert not truncated
        rows.append(dict(index=index,position_m=env.physical.position,velocity_m_s=env.physical.velocity,
            acceleration_m_s2=info['acceleration_m_s2'],excitation=np.asarray(action).tolist(),
            reward=float(reward),scored=bool(info['reward_scored']),failed=bool(terminated)))
        if terminated:break
    assert before==network_hashes(model)
    blocks=[]
    for start in range(0,len(rows)-59,60):
        part=rows[start:start+60];metric=e.window_metrics([r['acceleration_m_s2'] for r in part])
        scored=[r['reward'] for r in part if r['scored']]
        blocks.append(dict(start_s=start*.02,end_s=(start+60)*.02,
            reward_mean=float(np.mean([r['reward'] for r in part])),
            scored_reward_mean=float(np.mean(scored)) if scored else None,**metric))
    return dict(rows=rows,blocks=blocks,failed=any(r['failed'] for r in rows))


def run():
    output=ROOT/'APR01';output.mkdir(exist_ok=False);(output/'sources').mkdir()
    torch.set_num_threads(1);started=time.monotonic()
    inputs={}
    for name,label in (('APF01','best'),('APF02','best'),('APF02','last')):
        for suffix in ('.zip','.zip.metadata.json'):
            p=ROOT/name/(label+suffix);inputs[str(p)]=e.sha256(p)
    p=ROOT/'APF02/final_evaluation.json';inputs[str(p)]=e.sha256(p)
    sources=(Path(__file__),Path(frozen.__file__),Path(online.__file__),PROTOCOL)
    for p in sources:shutil.copy2(p,output/'sources'/p.name)
    manifest=dict(study='ACC-REWARD-REPLAY-01',version='1.0',inputs=inputs,
        sources={str(p):e.sha256(p) for p in sources},
        plan=dict(commands=500,dt=.02,metric_block=60,updates=0),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    frozen.write(output/'protocol.json',manifest)
    expected=json.loads((ROOT/'APF02/final_evaluation.json').read_text())
    result=dict(status='running',replays={})
    for name,label in (('APF01','best'),('APF02','best'),('APF02','last')):
        loader=frozen if name=='APF01' else online
        model,env=loader.load(ROOT/name/(label+'.zip'));saved=env.snapshot()
        for context in ('equilibrium','actual'):
            if context=='equilibrium':env.reset()
            else:env.restore(saved)
            sample=trace(model,env)
            if name=='APF02':
                first=next(c for c in expected[label]['mean']['cases'] if c['context']==context)
                np.testing.assert_allclose([sample['blocks'][0]['m'],sample['blocks'][0]['coverage']],
                    [first['m'],first['coverage']],rtol=1e-6,atol=1e-6)
            result['replays'][name+'/'+label+'/'+context]=sample
            frozen.write(output/'summary.json',result)
            print('REPLAY',name,label,context,[(round(b['m'],4),b['coverage']) for b in sample['blocks']],flush=True)
        model.get_env().close()
    model,env=online.load(ROOT/'APF02/best.zip');env.reset()
    result['replays']['native_oracle']=trace(model,env,oracle=True);model.get_env().close()
    assert all(e.sha256(p)==h for p,h in inputs.items())
    result.update(status='complete',elapsed_s=time.monotonic()-started,inputs_unchanged=True)
    frozen.write(output/'summary.json',result)
    print('ORACLE',[(round(b['m'],4),b['coverage']) for b in result['replays']['native_oracle']['blocks']],flush=True)


if __name__=='__main__':run()
