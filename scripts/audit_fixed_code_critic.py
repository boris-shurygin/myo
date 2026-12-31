"""Read-only critic diagnostics for the completed KFD01 study."""
from pathlib import Path
import json
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_fixed_direct as c

RUN = c.ROOT/'runs/kinematic_fixed_direct/KFD01/sine1'
OUT = c.ROOT/'runs/kinematic_fixed_direct/KFD01/critic_audit'
GAMMA = .99


def stats(predicted, actual):
    p,y = np.asarray(predicted),np.asarray(actual)
    error = p-y
    return dict(count=len(y), predicted_mean=float(p.mean()), actual_mean=float(y.mean()),
        predicted_std=float(p.std()), actual_std=float(y.std()),
        bias=float(error.mean()), RMSE=float(np.sqrt((error**2).mean())),
        explained_variance=float(1-error.var()/y.var()), correlation=float(np.corrcoef(p,y)[0,1]))


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    OUT.mkdir(parents=True,exist_ok=True)
    updates = [json.loads(v) for v in (RUN/'updates.jsonl').read_text().splitlines()]
    files = sorted(RUN.glob('rollout_*.npz'))
    finite = [];max_error = 0.;gae_rows = 0
    for block,path in enumerate(files):
        with np.load(path) as a:
            rows = a['rows'];v = a['values'].ravel().astype(float)
            rr = a['rewards'].ravel().astype(float);raw = rows[:,6]
            for i in np.flatnonzero(rows[:,13] == 6):
                end = i+120
                if end > len(rows) or not np.array_equal(rows[i:end,13],np.arange(6,126)):
                    continue
                assert rows[end-1,14] == 1
                recursive = 0.
                for j in range(end-1,i-1,-1):
                    next_v = v[j+1] if j+1 < end else 0.
                    recursive = rr[j]+GAMMA*next_v-v[j]+GAMMA*.95*recursive
                    max_error = max(max_error,abs(recursive-float(a['advantages'][j,0])))
                    gae_rows += 1
                for offset in (0,30):
                    j = i+offset
                    observed = float(raw[j:j+60] @ GAMMA**np.arange(60))
                    predicted = float(v[j]-GAMMA**60*v[j+60])
                    finite.append((block,j,offset,predicted,observed))
    assert max_error < 2e-4,max_error
    f = np.array(finite)
    consistency = {}
    for name,mask in (('first30',f[:,0]<30),('last16',f[:,0]>=len(files)-16)):
        consistency[name] = {str(offset):stats(f[mask & (f[:,2]==offset),3],f[mask & (f[:,2]==offset),4])
                             for offset in (0,30)}
    lower,identity = c.load_lower()
    model,training_env,_ = c.load(RUN/'last.zip',lower,identity)
    policy_sha,D_sha = c.parameter_hash(model.policy),c.parameter_hash(model.discriminator)
    with np.load(files[-1]) as a:
        obs = torch.as_tensor(a['observations'].reshape(-1,60))
        with torch.no_grad(): post = model.policy.predict_values(obs).flatten().numpy()
        target = a['returns'].ravel().astype(float);pre = a['values'].ravel().astype(float)
        last_fit = dict(pre_update=stats(pre,target),post_update=stats(post,target))
        native_target = a['returns'].ravel()
        native_ev = float(1-np.var(native_target-post)/np.var(native_target))
        np.testing.assert_allclose(native_ev,updates[-1]['critic_explained_variance'],rtol=0,atol=1e-12)
        last_fit['native_dtype_EV'] = native_ev
        np.savez_compressed(OUT/'last_buffer.npz',pre=pre,post=post,target=target)
    env = c.SkillEnv(training_env.dataset,lower,identity,scored_steps=420)
    env.burnin_predictor = lambda obs:model.predict(obs,deterministic=True)[0]
    obs,_ = env.reset(seed=0,options=dict(clip_index=env.reference_index,start_frame=140))
    observations,values,phases,rows = [],[],[],[]
    while not env.done:
        observations.append(obs.copy());phases.append((env.frame-140)%140)
        with torch.no_grad():values.append(float(model.policy.predict_values(torch.as_tensor(obs[None]))[0,0]))
        obs,r,_,_,info = env.step(model.predict(obs,deterministic=True)[0])
        rows.append((info['q_m'],info['v_m_s'],r))
    x,val,phase,trace = np.asarray(observations),np.asarray(values),np.asarray(phases),np.asarray(rows)
    tail = slice(-140,None)
    q,v = trace[tail,:2].mean(0)
    cost = .5*((q-env.cycle_pairs[:,0].astype(float))/.005)**2+.5*((v-env.cycle_pairs[:,1].astype(float))/.05)**2
    periodic_r = 1-np.minimum(cost,25)
    periodic_G = np.array([periodic_r[(p+1+np.arange(140))%140] @ GAMMA**np.arange(140)/(1-GAMMA**140)
                           for p in phase[tail]])
    deterministic = dict(label='mean-policy periodic-tail diagnostic, not V of sampled training policy',
        q_mm=float(q*1000),v_mm_s=float(v*1000),
        maximum_full_observation_span=float(np.ptp(x[tail],axis=0).max()),
        largest_state18_feature_span=float(np.ptp(x[tail,:18],axis=0).max()),
        value_min=float(val[tail].min()),value_max=float(val[tail].max()),
        periodic_G_min=float(periodic_G.min()),periodic_G_max=float(periodic_G.max()),
        periodic_G_mean=float(periodic_G.mean()),
        mean_rewards_periodicity_max_error=float(np.max(np.abs(trace[tail,2]-periodic_r[(phase[tail]+1)%140]))))
    assert deterministic['maximum_full_observation_span'] < 1e-5
    assert deterministic['mean_rewards_periodicity_max_error'] < 1e-5
    np.savez_compressed(OUT/'diagnostics.npz',finite=f,observations=x,values=val,phases=phase,
                       trace=trace,periodic_G=periodic_G)
    assert c.parameter_hash(model.policy)==policy_sha and c.parameter_hash(model.discriminator)==D_sha
    assert c.parameter_hash(lower.policy)==identity['policy_sha256']
    env.close();training_env.close()
    fig,axes = plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    axes[0,0].plot([v['steps'] for v in updates],[v['critic_explained_variance'] for v in updates])
    axes[0,0].axhline(0,color='.5',lw=1);axes[0,0].set(title='EV после каждого PPO fit',xlabel='Переходы',ylabel='Explained variance')
    axes[0,1].plot(target,label='GAE target');axes[0,1].plot(post,label='V после fit')
    axes[0,1].set(title='Последний rollout: цель и прогноз',xlabel='Строка rollout',ylabel='Discounted reward');axes[0,1].legend()
    mask=(f[:,0]>=len(files)-16)&(f[:,2]==30)
    axes[1,0].scatter(f[mask,3],f[mask,4],s=12,alpha=.6)
    low=min(f[mask,3:5].min(),0);high=f[mask,3:5].max()
    axes[1,0].plot([low,high],[low,high],'k--');axes[1,0].set(title='Последние16 rollouts, через600мс после прогрева',
        xlabel='V(t) − γ⁶⁰V(t+60)',ylabel='Фактический G60')
    axes[1,1].plot(np.arange(140)*.02,periodic_G,label='Return неподвижной mean-policy')
    axes[1,1].plot(np.arange(140)*.02,val[tail],label='Прогноз V')
    axes[1,1].set(title='Одинаковые ощущения, разные фазы внешней награды',xlabel='Время в хвосте,с',ylabel='Discounted reward');axes[1,1].legend()
    for ax in axes.ravel():ax.grid(alpha=.2)
    fig.savefig(OUT/'critic.png',dpi=150);plt.close(fig)
    tail_ev=np.array([v['critic_explained_variance'] for v in updates[-16:]])
    result=dict(parent=str(RUN/'last.zip'),parent_SHA=c.sha256(RUN/'last.zip'),
        post_EV_last=float(tail_ev[-1]),post_EV_last16_median=float(np.median(tail_ev)),
        post_EV_last16_range=[float(tail_ev.min()),float(tail_ev.max())],
        last_fit=last_fit,finite_consistency=consistency,GAE_rows_checked=gae_rows,
        GAE_max_absolute_error=max_error,deterministic_diagnostic=deterministic,
        learned_parameters_unchanged=True,optimizer_updates=0,
        limitations='Finite consistency uses V endpoint; deterministic periodic G is not stochastic Vpi; no paired action ranking test')
    (OUT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    integrity={p.name:c.sha256(p) for p in OUT.iterdir() if p.is_file() and p.name!='integrity.json'}
    (OUT/'integrity.json').write_text(json.dumps(dict(files=integrity,script_SHA=c.sha256(Path(__file__))),indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
