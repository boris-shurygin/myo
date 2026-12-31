"""Finite-window study using the existing MF01 LR/noise/plateau driver."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import motion_similarity_window as c
from myo import motion_similarity as s
from scripts import train_motion_similarity_fresh as driver
from scripts.train_motion_similarity_ppo import identical

# Only this process's driver bindings change; all historical files/contracts stay intact.
driver.c=SimpleNamespace(**{**vars(c),'native':SimpleNamespace(**{
    **vars(c.native),'evaluate':c.evaluate,'monitor_panel':c.monitor_panel})})


class Callback(BaseCallback):
    def _on_rollout_start(self):self.rows=[]

    def _on_step(self):
        info=self.locals['infos'][0]
        self.rows.append([info['q_m'],info['v_m_s'],*info['target'],info['style_reward'],
            info['physical_failure'],info['skill'],info['context'],info['episode_step'],
            info['q_target_clipped'],info['reference_start'],info['start_q'],
            info['learning_reward'],info['score_active'],info['remaining_seconds'],info['skill_terminal']])
        np.testing.assert_array_equal(self.locals['obs_tensor'][0,18:60].numpy(),info['reference'])
        return True

    @torch.no_grad()
    def _on_rollout_end(self):
        self.cut_value=float(self.model.policy.predict_values(torch.as_tensor(self.model._last_obs)).flatten()[0])
        self.cut_done=bool(self.model._last_episode_starts[0])


driver.Callback=Callback
original_learn_one=driver.learn_one


def learn_one(model,out):
    cb=original_learn_one(model,out)
    s.write(out/f'rollout_{model.num_timesteps:07d}.json',dict(cut_value=cb.cut_value,cut_done=cb.cut_done))
    return cb


driver.learn_one=learn_one


def buffer_checks(model,cb):
    b=model.rollout_buffer;a=np.asarray(cb.rows)
    np.testing.assert_allclose(b.rewards.ravel(),a[:,12],atol=2e-8,rtol=0)
    terminal=a[:,15].astype(bool)|a[:,5].astype(bool)
    np.testing.assert_allclose(b.returns.ravel()[terminal],a[terminal,12],atol=2e-6,rtol=0)
    tail=a[-1,12]+(0. if cb.cut_done else cb.cut_value)
    np.testing.assert_allclose(b.returns.ravel()[-1],tail,atol=2e-6,rtol=0)
    return dict(terminals=int(terminal.sum()),timeout_reward_augmentation=False,
                cut_done=cb.cut_done,cut_value=cb.cut_value,cut_bootstrap_correct=True)


def preflight(out,dataset,lower,lower_id,data):
    model,env=driver.initialize(out,dataset,lower,lower_id,data)
    other,oe=c.fresh(dataset,lower,lower_id,data)
    identical(model.policy.state_dict(),other.policy.state_dict());oe.close()
    oracle={split:c.evaluate(model,dataset,lower,lower_id,data,split,oracle=True) for split in ('train','dev')}
    assert all(p['successes']==p['total'] and not p['failures'] for p in oracle.values())
    obs=torch.as_tensor(np.repeat(model._last_obs,2,axis=0));obs[0,-1]=.02;obs[1,-1]=.8
    with torch.no_grad():
        actor=model.policy.get_distribution(obs).distribution.mean
        np.testing.assert_array_equal(actor[0].numpy(),actor[1].numpy())
    assert model.policy.mlp_extractor.value_net[0].in_features==27
    custom={name:c.ScoreWindow(.4,end) for name,end in zip(c.native.NAMES,(.7,.8,.9,1.,.6))}
    varied=c.WindowEnv(dataset,lower,lower_id,data,windows=custom);model.bind(varied)
    varied.burnin_predictor=lambda x:model.predict(x,deterministic=True)[0]
    checks=[]
    for rsi in (False,True):
        for skill in range(5):
            obs,_=varied.reset(seed=0,options=dict(skill=skill,context=1,reference_start=rsi))
            scores=[];ret=0.;steps=0
            while not varied.done:
                obs,r,term,trunc,info=varied.step(model.predict(obs,deterministic=True)[0])
                assert not trunc and not info['physical_failure']
                if info['score_active']:scores.append(info['style_reward'])
                ret+=r;steps+=1
            assert term and info['skill_terminal'] and obs[-1]==0
            assert len(scores)==varied.window.count
            np.testing.assert_allclose(ret,np.mean(scores),atol=1e-12,rtol=0)
            checks.append(dict(skill=skill,RSI=rsi,steps=steps,active=len(scores),end=varied.window.end_s))
    varied.close();model.bind(env)
    first=learn_one(model,out);first_check=buffer_checks(model,first)
    checkpoint=out/'checkpoint.zip';c.save(model,env,checkpoint)
    second=learn_one(model,out);second_check=buffer_checks(model,second)
    expected={key:getattr(model.rollout_buffer,key).copy() for key in c.ARRAYS}
    weights=copy.deepcopy(model.policy.state_dict());optimizer=copy.deepcopy(model.policy.optimizer.state_dict())
    audit=copy.deepcopy(model.last_audit);state=env.snapshot()
    other,oe,_=c.load(checkpoint,lower,lower_id,resume=True)
    again=learn_one(other,out);buffer_checks(other,again)
    for key in c.ARRAYS:np.testing.assert_array_equal(expected[key],getattr(other.rollout_buffer,key))
    identical(weights,other.policy.state_dict());identical(optimizer,other.policy.optimizer.state_dict())
    identical(audit,other.last_audit);identical(state,oe.snapshot())
    try:c.load(c.previous.OUT/'best.zip',lower,lower_id)
    except ValueError:pass
    else:raise AssertionError('Accepted old continuing schema')
    assert c.native.parameter_hash(lower.policy)==lower_id['policy_sha256']
    s.write(out/'verification.json',dict(status='passed',actor_ignores_clock=True,
        oracle={k:driver.compact(v) for k,v in oracle.items()},variable_windows=checks,
        first_buffer=first_check,second_buffer=second_check,exact_resume=True,
        old_schema_rejected=True,lower_unchanged=True,temporary_PPO_decisions=3072,
        temporary_accepted_updates=model.accepted_steps+other.last_audit['accepted_steps']))
    print('PREFLIGHT COMPLETE',flush=True);env.close();oe.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('preflight','main','finalize'),required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    out=args.output or (c.ROOT/'runs/motion_similarity_window/preflight' if args.mode=='preflight' else c.OUT)
    out.mkdir(parents=True,exist_ok=True)
    lower,lower_id=c.native.load_lower();dataset,data=c.native.ServoDataset(),c.native.read_data()
    if args.mode=='finalize':return driver.finalize(out,lower,lower_id,data)
    if (out/'protocol.json').exists():
        if not args.resume:raise FileExistsError('Preserve run; exact resume required')
        if json.loads((out/'protocol.json').read_text())['contract']!=c.contract(dataset,lower_id):
            raise ValueError('Run source contract changed')
    if args.mode=='preflight':return preflight(out,dataset,lower,lower_id,data)
    if args.resume:model,env,_=c.load(out/'last.zip',lower,lower_id,resume=True)
    else:model,env=driver.initialize(out,dataset,lower,lower_id,data)
    try:
        while model.study['stop_reason'] is None:driver.take_step(model,env,out,lower,lower_id,data)
    except KeyboardInterrupt:
        print('INTERRUPTED; resume from last completed rollout',flush=True);return
    finally:env.close()
    driver.finalize(out,lower,lower_id,data)


if __name__=='__main__':main()
