"""Exact historical PPO replay with paired causal mean-policy exploration witnesses."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_kinematic_lambda as n
from myo.kinematic_reward_audit import rollout_gae

BASE = n.ROOT/'runs/kinematic_exploration_audit/KEA01'
SOURCE = n.ROOT/'runs/kinematic_lambda/KL01'
COLUMNS = ['episode', 'clip', 'start', 'episode_step', 'q', 'v', 'q_ref', 'v_ref',
           'q_target', 'v_target', 'reward', 'failed', 'mean_q', 'mean_v', 'mean_q_target',
           'mean_v_target', 'mean_reward', 'mean_failed', 'done', 'q_mu', 'v_mu',
           'q_sigma', 'v_sigma', 'alpha_q', 'beta_q', 'timeout', 'terminal_V']
IX = {key:i for i,key in enumerate(COLUMNS)}


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


@torch.no_grad()
def stats(model, obs, actions):
    d = model.policy.get_distribution(torch.as_tensor(obs)).distribution
    return d.mean.numpy().copy(), d.stddev.numpy().copy(), d.log_prob(torch.as_tensor(actions)).sum(-1).numpy().copy()


def metrics(rows, *, shadow=False):
    a = np.asarray(rows)
    q, v = (a[:,IX['mean_q']], a[:,IX['mean_v']]) if shadow else (a[:,IX['q']], a[:,IX['v']])
    refq, refv = a[:,IX['q_ref']], a[:,IX['v_ref']]
    qr, vr = float(np.sqrt(np.mean((q-refq)**2))), float(np.sqrt(np.mean((v-refv)**2)))
    moving = np.ptp(refq) >= .005
    gain = float(np.ptp(q)/np.ptp(refq)) if moving else None
    corr = float(np.corrcoef(q,refq)[0,1]) if moving and q.std() > 1e-12 else 0.
    failed = bool(a[:,IX['mean_failed' if shadow else 'failed']].any())
    cost = .5*((q-refq)/.005)**2+.5*((v-refv)/.05)**2
    rewards = a[:,IX['mean_reward' if shadow else 'reward']]
    return dict(q_rmse_mm=qr*1000, v_rmse_mm_s=vr*1000,
        M=.5*(qr/.005)**2+.5*(vr/.01)**2, C50=float(cost.mean()),
        G=float(.99**np.arange(len(a))@rewards), reward_mean=float(rewards.mean()),
        gain=gain, correlation=corr, failed=failed,
        passed=bool(not failed and qr <= .005 and vr <= .01 and (not moving or (.5 <= gain <= 1.5 and corr >= .5))))


class Record(BaseCallback):
    def __init__(self, env, lower, identity, gae_atol=3e-4):
        super().__init__()
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        self.shadow = n.SkillEnv(env.dataset, lower, identity)
        self.shadow.reward_evaluator = self.shadow.recorder = None
        self.sanity = n.SkillEnv(env.dataset, lower, identity)
        self.sanity.reward_evaluator = self.sanity.recorder = None
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        self.actual, self.episodes, self.rows = env, [], []
        self.gae_atol = gae_atol
        self.episode = -1
        self._begin()
        self.sanity.restore(copy.deepcopy(env.snapshot()))
        self.sanity_steps = 0

    def _begin(self):
        self.episode += 1
        self.shadow.restore(copy.deepcopy(self.actual.snapshot()))
        self.current_step = self.actual.steps
        self.episodes.append(dict(id=self.episode, clip=self.actual.clip_index,
            name=self.actual.clip['name'], family=self.actual.clip['family'], start=self.actual.start_frame,
            initial_steps=self.actual.steps, snapshot=copy.deepcopy(self.actual.snapshot())))
        self.shadow_failed = False

    def _on_rollout_start(self):
        self.rows = []

    @torch.no_grad()
    def _on_step(self):
        loc, env = self.locals, self.actual
        info = loc['infos'][0]
        # This is the distribution which actually produced the sampled action;
        # copy it before the shadow's deterministic predict replaces action_dist.
        d = self.model.policy.action_dist.distribution
        mu, sd = d.mean.numpy()[0].copy(), d.stddev.numpy()[0].copy()
        alpha, beta = float(d.concentration1[0,0]), float(d.concentration0[0,0])
        np.testing.assert_allclose(d.log_prob(torch.as_tensor(loc['actions'])).sum(-1).numpy(),
                                   loc['log_probs'].numpy(), atol=1e-10, rtol=0)
        mu_si = n.TARGET_CENTER+(2*mu-1)*n.TARGET_SCALE
        sd_si = 2*sd*n.TARGET_SCALE
        if self.shadow_failed:
            si = self.shadow_last
        else:
            action, _ = self.model.predict(self.shadow.observation(), deterministic=True)
            _, _, failed, _, si = self.shadow.step(action)
            self.shadow_failed = bool(failed)
            self.shadow_last = si
            if self.sanity_steps < 8:
                self.sanity.step(action)
                np.testing.assert_array_equal(self.shadow.physical.state(), self.sanity.physical.state())
                self.sanity_steps += 1
        self.current_step += 1
        timeout = bool(info.get('TimeLimit.truncated', False))
        tv = 0.
        if timeout:
            tv = float(self.model.policy.predict_values(torch.as_tensor(info['terminal_observation'][None]))[0,0])
        raw = float(info['tracking_reward'])
        expected = 1-min(info['tracking_reward_cost'],25)-10*info['physical_failure']
        np.testing.assert_allclose(raw, expected, atol=1e-12, rtol=0)
        row = [self.episode,self.episodes[-1]['clip'],self.episodes[-1]['start'],self.current_step,
            info['q_m'],info['v_m_s'],info['q_ref_m'],info['v_ref_m_s'],*info['target'],raw,int(info['physical_failure']),
            si['q_m'],si['v_m_s'],*si['target'],si['tracking_reward'],int(self.shadow_failed),
            int(loc['dones'][0]),*mu_si,*sd_si,alpha,beta,int(timeout),tv]
        assert len(row) == len(COLUMNS)
        self.rows.append(row)
        if loc['dones'][0]:
            self._begin()
        return True

    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        self.arrays = {k:getattr(b,k).copy() for k in ('observations','actions','rewards','advantages','returns','values','log_probs','episode_starts')}
        self.rows = np.asarray(self.rows)
        self.obs = b.observations.reshape(-1,60).copy()
        self.actions = b.actions.reshape(-1,2).copy()
        self.before_mean, self.before_std, self.before_logp = stats(self.model,self.obs,self.actions)
        np.testing.assert_allclose(self.before_logp,b.log_probs.ravel(),atol=1e-8,rtol=0)
        physical = self.rows[:,IX['reward']].astype(np.float32)
        for i in np.flatnonzero(self.rows[:,IX['timeout']]):
            physical[i] = float(physical[i])+.99*self.rows[i,IX['terminal_V']]
        np.testing.assert_array_equal(physical,b.rewards.ravel())
        with torch.no_grad():
            last_v = float(self.model.policy.predict_values(torch.as_tensor(self.model._last_obs))[0,0])
        gae = rollout_gae(b.rewards,b.values,b.episode_starts,last_v,
                          bool(self.model._last_episode_starts[0]),gamma=.99,lam=self.model.gae_lambda)
        np.testing.assert_allclose(gae,b.advantages.ravel(),atol=self.gae_atol,rtol=2e-5)
        self.gae_error = float(np.max(np.abs(gae-b.advantages.ravel())))


def evaluate_example(model, env, episode):
    env.restore(copy.deepcopy(episode['snapshot']))
    env.recorder = None
    rows = []
    while not env.done:
        a, _ = model.predict(env.observation(),deterministic=True)
        _,r,_,_,info = env.step(a)
        row = np.zeros(len(COLUMNS))
        for key, value in dict(q=info['q_m'],v=info['v_m_s'],q_ref=info['q_ref_m'],v_ref=info['v_ref_m_s'],
                               q_target=info['target'][0],v_target=info['target'][1],reward=r,failed=info['physical_failure']).items():
            row[IX[key]] = value
        rows.append(row)
    return metrics(rows),np.asarray(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',required=True,choices=tuple(n.VARIANTS))
    parser.add_argument('--revision',choices=('1.0','1.1'),default='1.0')
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    out=BASE/args.variant;out.mkdir(parents=True,exist_ok=False)
    originals=SOURCE/args.variant
    lower,identity=n.load_lower()
    lower_hash=n.parameter_hash(lower.policy)
    model,env,meta=n.load(originals/'initial.zip',lower,identity,resume=True)
    old_updates=[json.loads(line) for line in (originals/'updates.jsonl').read_text().splitlines()]
    paths=[Path(__file__),n.ROOT/'docs/kinematic-skills-exploration-audit-protocol.md']
    if args.revision=='1.1':paths.append(n.ROOT/'docs/kinematic-skills-exploration-audit-protocol-v1.1.md')
    gae_atol=2e-3 if args.revision=='1.1' else 3e-4
    resolved=dict(study='KS-EXPLORE-AUDIT-01',version=args.revision,variant=args.variant,base_protocol='PPO-MUSCLE-1.0',
        parent_sha256=meta['checkpoint_sha256'],sources={str(p.relative_to(n.ROOT)):n.sha256(p) for p in paths},
        inherited_contract=meta['contract'],historical_protocol=json.loads((originals/'protocol.json').read_text()),
        columns=COLUMNS,rounds=32,steps=32768,shadow='same initial state and current weights, feedback mean',
        before_mainline_steps=model.num_timesteps,independent_gae_atol=gae_atol,independent_gae_rtol=2e-5)
    write(out/'protocol.json',resolved)
    for path in paths:
        target=out/'sources'/path.relative_to(n.ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    callback=Record(env,lower,identity,gae_atol)
    records=[];all_arrays=[];updates=[]
    began=time.monotonic()
    for i,old in enumerate(old_updates):
        model.learn(1024,reset_num_timesteps=False,callback=callback)
        assert model.num_timesteps == old['steps']
        assert model.last_audit == {k:old[k] for k in model.last_audit},f'Native update {i} diverged'
        after_mean,_,after_logp=stats(model,callback.obs,callback.actions)
        arr=dict(**callback.arrays,rows=callback.rows,mean_before=callback.before_mean,
                 mean_after=after_mean,logp_before=callback.before_logp,logp_after=after_logp)
        np.savez_compressed(out/f'rollout_{i:02d}.npz',**arr)
        records.append(callback.rows.copy())
        all_arrays.append(dict(advantage=callback.arrays['advantages'].ravel().copy(),
            delta_logp=after_logp-callback.before_logp,delta_q_mean=(after_mean[:,0]-callback.before_mean[:,0])*2*n.TARGET_SCALE[0]))
        check=dict(round=i,steps=model.num_timesteps,exact_native_audit=True,
            policy_sha256=n.parameter_hash(model.policy),D_sha256=n.parameter_hash(model.discriminator),
            gae_max_error=callback.gae_error,mean_delta_logp=float((after_logp-callback.before_logp).mean()),
            advantage_delta_logp_corr=float(np.corrcoef(callback.arrays['advantages'].ravel(),after_logp-callback.before_logp)[0,1]),
            elapsed_s=time.monotonic()-began)
        for name in ('best','last'):
            checkpoint_meta=json.loads((originals/f'{name}.zip.metadata.json').read_text())
            if checkpoint_meta['steps']==model.num_timesteps:
                assert check['policy_sha256']==checkpoint_meta['policy_sha256']
                assert check['D_sha256']==checkpoint_meta['discriminator_sha256']
                check['exact_'+name]=True
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(check)+'\n')
        updates.append(check);print(json.dumps(check),flush=True)
    assert updates[-1]['exact_last']
    rows=np.concatenate(records);aux={k:np.concatenate([a[k] for a in all_arrays]) for k in all_arrays[0]}
    episode_rows=[]
    for episode in callback.episodes:
        mask=rows[:,IX['episode']]==episode['id'];a=rows[mask]
        if len(a)==0:continue
        full=len(a)==120 and a[0,IX['episode_step']]==1 and a[-1,IX['episode_step']]==120
        actual,shadow=metrics(a),metrics(a,shadow=True)
        gain=(shadow['C50']-actual['C50'])/max(shadow['C50'],1e-12)
        episode_rows.append({k:v for k,v in episode.items() if k!='snapshot'}|dict(full=bool(full),length=len(a),actual=actual,shadow=shadow,
            relative_C50_gain=float(gain),delta_logp_mean=float(aux['delta_logp'][mask].mean()),
            delta_logp_sum=float(aux['delta_logp'][mask].sum()),A_mean=float(aux['advantage'][mask].mean())))
    write(out/'episodes.json',episode_rows)
    full=[e for e in episode_rows if e['full']]
    paired=[e for e in full if e['actual']['passed'] and not e['shadow']['passed']]
    chosen=[e['id'] for e in paired[:3]]
    for e in (max(full,key=lambda e:e['relative_C50_gain']),min(full,key=lambda e:e['actual']['M'])):
        if e['id'] not in chosen:chosen.append(e['id'])
    hold=[e for e in full if e['name']=='train_hold_2']
    if hold:
        e=max(hold,key=lambda e:e['relative_C50_gain'])
        if e['id'] not in chosen:chosen.append(e['id'])
    witnesses=[]
    env.recorder=None
    for id_ in chosen[:6]:
        episode=callback.episodes[id_]
        actual=next(e for e in episode_rows if e['id']==id_)
        final,trace=evaluate_example(model,env,episode)
        witnesses.append(dict(**actual,final_mean=final))
        np.savez_compressed(out/f'example_{id_}.npz',during=rows[rows[:,IX['episode']]==id_],final=trace)
    write(out/'examples.json',witnesses)
    assert lower_hash==n.parameter_hash(lower.policy)
    assert n.parameter_hash(model.policy)==json.loads((originals/'last.zip.metadata.json').read_text())['policy_sha256']
    summary=dict(variant=args.variant,full_episodes=len(full),partial_episodes=len(episode_rows)-len(full),
        sampled_pass=sum(e['actual']['passed'] for e in full),mean_pass=sum(e['shadow']['passed'] for e in full),
        sampled_pass_mean_fail=len(paired),sampled_C50_better=sum(e['relative_C50_gain']>0 for e in full),
        sampled_C50_gain10pct=sum(e['relative_C50_gain']>=.1 for e in full),
        sampled_M_mean=float(np.mean([e['actual']['M'] for e in full])),
        shadow_M_mean=float(np.mean([e['shadow']['M'] for e in full])),
        relative_C50_gain_quantiles=np.quantile([e['relative_C50_gain'] for e in full],[0,.1,.5,.9,1]).tolist(),
        examples=len(witnesses),exact_replay_all_rounds=True,shadow_sanity_steps=callback.sanity_steps,
        lower_unchanged=True,mainline_unchanged=True,elapsed_s=time.monotonic()-began)
    write(out/'summary.json',summary);print('FINAL '+json.dumps(summary),flush=True)
    env.close();callback.shadow.close();callback.sanity.close()


if __name__=='__main__':main()
