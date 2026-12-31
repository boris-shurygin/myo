"""Read-only comparisons and actual-checkpoint continuation audit for ACC-WINDOW-03."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_acceleration_window as old
from myo import vertical_acceleration_window_amp as current
from myo.train_vertical_ppo import write_json


def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if hasattr(a,'__dict__'):return type(a) is type(b) and same(vars(a),vars(b))
    return a==b


def run(root, resume_audit):
    torch.set_num_threads(1)
    summary=json.loads((root/'summary.json').read_text())
    previous=Path('runs/acceleration_window/ACC-WIN02')
    parent=json.loads((previous/'summary.json').read_text())
    updates=[json.loads(line) for line in (root/'updates.jsonl').read_text().splitlines()]
    fits=[json.loads(line) for line in (root/'discriminator.jsonl').read_text().splitlines()]
    destination=root/'analysis';destination.mkdir(exist_ok=True)
    result=dict(stop_reason=summary['stop_reason'],steps=summary['trained_steps'],
        d_updates=summary['total_d_updates'],elapsed_s=summary['elapsed_s'],
        best_steps=summary['best_steps'],initialization_matches_parent=summary['initialization']==parent['initialization'],
        accepted_updates=sum(u['accepted_steps'] for u in updates),
        kl_rejections=sum(len(u['rejected_kl']) for u in updates),
        max_likelihood_ratio_error=max(u['ratio_recompute_max_error'] for u in updates),
        timeouts=sum(u['collection']['timeouts'] for u in updates),
        physical_failures=sum(u['collection']['physical_failures'] for u in updates),
        scored_commands=sum(u['collection']['scored'] for u in updates),
        raw_value_range=[min(u['raw_value_min'] for u in updates),max(u['raw_value_max'] for u in updates)],
        target_range=[min(u['target_min'] for u in updates),max(u['target_max'] for u in updates)],
        discriminator_fits=len(fits),d_ready=sum(f['stop_reason']=='ready' for f in fits),
        eval={})
    scored=sum(u['collection']['scored'] for u in updates)
    reward_sum=sum(u['collection']['scored_reward_sum'] for u in updates)
    square_sum=sum(u['collection']['scored_reward_square_sum'] for u in updates)
    result['scored_reward']=dict(mean=reward_sum/scored,std=float(np.sqrt(max(0.,square_sum/scored-(reward_sum/scored)**2))),
        zero_fraction=sum(u['collection']['zero_reward_steps'] for u in updates)/scored,
        minimum=min(u['collection']['scored_reward_min'] for u in updates if u['collection']['scored']),
        maximum=max(u['collection']['scored_reward_max'] for u in updates if u['collection']['scored']))
    result['by_phase']={}
    for phase in dict.fromkeys(u['phase'] for u in updates):
        rows=[u for u in updates if u['phase']==phase]
        count=sum(u['collection']['scored'] for u in rows)
        mean=sum(u['collection']['scored_reward_sum'] for u in rows)/count
        square=sum(u['collection']['scored_reward_square_sum'] for u in rows)/count
        result['by_phase'][phase]=dict(commands=sum(u['collection']['steps'] for u in rows),
            scored_reward_mean=mean,scored_reward_std=float(np.sqrt(max(0.,square-mean**2))),
            zero_fraction=sum(u['collection']['zero_reward_steps'] for u in rows)/count,
            accepted_updates=sum(u['accepted_steps'] for u in rows),
            kl_rejections=sum(len(u['rejected_kl']) for u in rows),
            learning_rate_range=[min(u['learning_rate'] for u in rows),max(u['learning_rate'] for u in rows)],
            raw_value_range=[min(u['raw_value_min'] for u in rows),max(u['raw_value_max'] for u in rows)])
    control_history={row['steps']:row for row in parent['history']}
    result['common_budget_comparison']=[dict(steps=row['steps'],amp_m=row['mean_m'],
        softplus_m=control_history[row['steps']]['mean_m'],amp_coverage=row['mean_coverage'],
        softplus_coverage=control_history[row['steps']]['mean_coverage'])
        for row in summary['history'] if row['steps'] in control_history]
    probes={}
    for label,filename in (('selected','best.zip'),('last','last.zip')):
        model,_,meta=current.load(root/filename)
        panel=json.loads((root/(label+'_evaluation.json')).read_text())
        sampled=json.loads((root/(label+'_sampled_evaluation.json')).read_text())
        env=old.WindowEnv();model.bind(env);obs,_=env.reset();rows=[]
        while not env.done:
            with torch.no_grad():
                value=float(model.policy.predict_values(torch.tensor(obs[None])).flatten()[0])
            action,_=model.predict(obs,deterministic=True)
            obs,reward,_,_,info=env.step(action)
            rows.append([env.physical.time,value,reward])
        with torch.no_grad():terminal=float(model.policy.predict_values(torch.tensor(obs[None])).flatten()[0])
        result['eval'][label]=dict(steps=meta['trained_steps'],mean={k:v for k,v in panel.items() if k!='cases'},
            sampled={k:v for k,v in sampled.items() if k!='cases'},probe_value_min=min(r[1] for r in rows),
            probe_value_max=max(r[1] for r in rows),terminal_value=terminal,
            actual_reward_sum=sum(r[2] for r in rows),value_reward_samples=rows)
        probes[label]=panel['cases'][0]['samples']
    if resume_audit:
        expected=None
        for index in range(2):
            model,env,_=current.load(root/'last.zip',resume=True)
            start=model.num_timesteps;d_start=model.total_d_updates
            model.learn(1024,reset_num_timesteps=False,callback=current.Capture())
            model.fit_discriminator(128)
            snapshot=copy.deepcopy((model.policy.state_dict(),model.discriminator.state_dict(),
                model.policy.optimizer.state_dict(),model.disc_optimizer.state_dict(),model.last_audit,
                env.snapshot(),model.replay))
            if index==0:expected=snapshot
            else:assert same(expected,snapshot),'Actual continuous checkpoint resume diverged'
        result['actual_resume_audit']=dict(exact=True,commands=model.num_timesteps-start,
            discriminator_updates=model.total_d_updates-d_start,parent_steps=summary['trained_steps'])
    for folder in (root,previous):
        identity=json.loads((folder/'protocol.json').read_text())['contract']['source_hashes']
        for name,digest in identity.items():
            path=Path('src/myo')/name
            if not path.exists():path=Path('scripts')/name
            assert current.sha256(path)==digest,(folder,name)
    result['historical_sources_unchanged']=True
    write_json(destination/'report.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='eval'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/acceleration_window/ACC-WIN03'))
    parser.add_argument('--resume-audit',action='store_true')
    args=parser.parse_args();run(args.root,args.resume_audit)
