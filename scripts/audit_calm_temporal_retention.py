"""Replay collected commands/rewards and exact PPO updates; never recycle as new on-policy data.

LR forks are SINGLE updates on their own behavior rollout, not longitudinal
training on stale data. Historical runtime sources/checkpoints stay untouched.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from stable_baselines3.common.logger import configure
from scipy.stats import spearmanr
from scipy.special import betainc

from myo.compact_temporal_exploration import ProbeEnv, evaluate_probe, load_probe
from myo.train_vertical_ppo import write_json
from myo.vertical_motion import REWARD
from myo.vertical_precision import position_reward
from myo.vertical_motion_ppo import parameter_hash


def archives(directory):
    result=[]
    for path in sorted((directory/'rollouts').glob('*.npz'),key=lambda p:int(p.stem)):
        with np.load(path) as a:
            result.append((int(path.stem),{k:a[k] for k in a.files}))
    return result


def rewards(args):
    summary=json.loads((args.run/'summary.json').read_text())
    pieces=archives(args.run)
    data={key:np.concatenate([a[key] for _,a in pieces]) for key in pieces[0][1]}
    initial=summary['initial_steps']; rows=[]; previous=initial
    model,original,_=load_probe(args.run/'initial.zip')
    before=parameter_hash(model.policy),parameter_hash(original.executor.policy)
    env=ProbeEnv(model.executor_bundle,0,probe_enabled=False,
        velocity_scale_m_s=original.velocity_scale_m_s,
        probe_settings=vars(original.probe_settings))
    started=time.monotonic()
    for episode in summary['episodes']:
        start=previous-initial;end=episode['upper_step']-initial;previous=episode['upper_step']
        if episode['task']['name']!='train_step_0.006_-0.006':continue
        obs,_=env.reset(options={'task':episode['task']})
        first_excitation=env.physical.excitation.copy(); native=[]; rs=[]
        for i in range(start,end):
            np.testing.assert_array_equal(obs[:14],data['observations'][i,0,:14])
            obs,r,_,_,info=env.step(data['actions'][i,0]);rs.append(r)
            native.extend(info['lower_samples'])
        assert info['probe_episode']=={k:episode[k] for k in info['probe_episode']}
        a=np.asarray(native); discount=.99**np.arange(len(a));mult=REWARD['training_multiplier']
        previous_excitation=np.vstack((first_excitation,a[:-1,5:7]))
        parts=dict(position=position_reward(a[:,1]-a[:,3]),
            velocity=REWARD['velocity_weight']*np.exp(-((a[:,2]-a[:,4])/env.velocity_scale_m_s)**2),
            effort=-REWARD['excitation_squared_weight']*np.mean(a[:,5:7]**2,axis=1),
            command_change=-REWARD['excitation_change_weight']*np.mean((a[:,5:7]-previous_excitation)**2,axis=1))
        component={k:float(mult*np.dot(discount,v)) for k,v in parts.items()}
        actual=float(np.dot(model.gamma**np.arange(len(rs)),rs))
        np.testing.assert_allclose(sum(component.values()),actual,rtol=0,atol=1e-12)
        # SB3 adds a terminal V bootstrap to rewards on TimeLimit truncation.
        # Keep this separate from the unbootstrapped physical episode return.
        saved_rewards=data['rewards'][start:end,0]
        np.testing.assert_allclose(saved_rewards[:-1],rs[:-1],rtol=0,atol=1e-7)
        monte=np.zeros(len(rs));future=0.
        for i in reversed(range(len(rs))):
            future=float(saved_rewards[i])+model.gamma*future;monte[i]=future
        v=data['values'][start:end,0];gae=data['advantages'][start:end,0]
        window=slice(4,14)
        row=dict(end_step=episode['upper_step'],passed=episode['passed'],in_tolerance=episode['in_tolerance'],
            physical_return=actual,components=component,
            full_bootstrapped_return=float(monte[0]),
            first_second=dict(value=float(v[window].mean()),gae=float(gae[window].mean()),
                mc_bootstrapped_advantage=float((monte-v)[window].mean()),
                real_reward=float(np.mean(rs[4:14]))))
        rows.append(row)
    successful=[r for r in rows if r['passed']];failed=[r for r in rows if not r['passed']]
    def group(values):
        r=np.array([v['physical_return'] for v in values])
        return dict(n=len(r),mean=float(r.mean()),std=float(r.std()),minimum=float(r.min()),maximum=float(r.max()),
            components={k:float(np.mean([v['components'][k] for v in values])) for k in values[0]['components']},
            first_second={k:float(np.mean([v['first_second'][k] for v in values])) for k in values[0]['first_second']})
    pair=float(np.mean([s['physical_return']>f['physical_return'] for s in successful for f in failed]))
    assert before==(parameter_hash(model.policy),parameter_hash(original.executor.policy))
    result=dict(success=group(successful),failure=group(failed),pairwise_success_higher=pair,
        return_vs_tolerance_spearman=float(spearmanr([r['physical_return'] for r in rows],[r['in_tolerance'] for r in rows]).statistic),
        episodes=rows,elapsed_s=time.monotonic()-started,weights_unchanged=True,
        caveat='Same initial physical state and fixed recorded commands, not new training. '
               'Monte Carlo advantages include recorded TimeLimit bootstrap; physical returns do not.')
    write_json(args.output,result);env.close();original.close()
    print({k:v for k,v in result.items() if k not in ('episodes',)},flush=True)


def fill(model,a):
    b=model.rollout_buffer;b.reset()
    for key in ('observations','actions','rewards','values','log_probs','episode_starts','returns','advantages'):
        setattr(b,key,a[key].copy())
    b.full=True;b.pos=b.buffer_size;b.generator_ready=False


@torch.no_grad()
def distributions(model,obs,actions):
    x=torch.as_tensor(obs.reshape(-1,15),device=model.device)
    a=torch.as_tensor(actions.reshape(-1,1),device=model.device)
    d=model.policy.get_distribution(x)
    zero=x.clone();zero[:,14]=0.
    base=model.policy.get_distribution(zero)
    return dict(conditional_mean=d.distribution.mean.cpu().numpy().reshape(-1),
        base_mean=base.distribution.mean.cpu().numpy().reshape(-1),
        log_prob=d.log_prob(a).cpu().numpy(),base_log_prob=base.log_prob(a).cpu().numpy())


def updates(args):
    source=json.loads((args.run/'summary.json').read_text())
    pieces=archives(args.run);initial=source['initial_steps']
    # Mark the first second of each successful/failed large-down episode.
    labels=np.zeros(len(pieces)*len(pieces[0][1]['observations']),dtype=int);previous=initial
    for episode in source['episodes']:
        begin=previous-initial;previous=episode['upper_step']
        if episode['task']['name']=='train_step_0.006_-0.006':
            labels[begin+4:begin+14]=1 if episode['passed'] else -1
    model,env,_=load_probe(args.run/'initial.zip',resume=True)
    model.set_logger(configure(format_strings=[]));results=[];checks=[]
    started=time.monotonic()
    for index,(end,a) in enumerate(pieces):
        model.num_timesteps=end;model._current_progress_remaining=1.
        before=distributions(model,a['observations'],a['actions'])
        # Same matrix evaluation used by the original rollout logger.
        delta=float(np.max(abs(before['conditional_mean']-a['conditional_mean'].reshape(-1))))
        checks.append(delta)
        if delta>2e-6:
            raise AssertionError(f'Behavior replay diverged at {end}: {delta}')
        if index in (0,len(pieces)-1):
            state=copy.deepcopy(model.policy.state_dict());optimizer=copy.deepcopy(model.policy.optimizer.state_dict())
            counters=model.accepted_steps,model.rejected_steps,model._n_updates
            rng=random.getstate(),np.random.get_state(),torch.get_rng_state()
            actual=None
            for lr in (1e-5,3e-6,1e-6):
                model.policy.load_state_dict(state);model.policy.optimizer.load_state_dict(optimizer)
                model.accepted_steps,model.rejected_steps,model._n_updates=counters
                random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
                model.learning_rate=lr;model._setup_lr_schedule();fill(model,a);model.train()
                after=distributions(model,a['observations'],a['actions'])
                start=end-len(a['observations'])-initial
                groups={}
                for name,label in (('success',1),('failure',-1)):
                    select=labels[start:start+len(a['observations'])]==label
                    groups[name]=dict(n=int(select.sum()),changes={k:float(np.mean(after[k][select]-before[k][select]))
                        for k in after} if select.any() else {})
                # Evaluate each fork on all known train/dev cases, with probe0.
                evaluation={s:evaluate_probe(model,s) for s in ('train','validation')}
                results.append(dict(rollout_end=end,lr=lr,audit=copy.deepcopy(model.last_audit),
                    groups=groups,evaluation=evaluation))
                print('fork',end,lr,{s:r['passed'] for s,r in evaluation.items()},groups,flush=True)
                if lr==1e-5:
                    actual=(copy.deepcopy(model.policy.state_dict()),copy.deepcopy(model.policy.optimizer.state_dict()),
                        (model.accepted_steps,model.rejected_steps,model._n_updates),
                        (random.getstate(),np.random.get_state(),torch.get_rng_state()))
            model.policy.load_state_dict(actual[0]);model.policy.optimizer.load_state_dict(actual[1])
            model.accepted_steps,model.rejected_steps,model._n_updates=actual[2]
            random.setstate(actual[3][0]);np.random.set_state(actual[3][1]);torch.set_rng_state(actual[3][2])
            model.learning_rate=1e-5;model._setup_lr_schedule()
        else:
            fill(model,a);model.train()
    last,other,_=load_probe(args.run/'last.zip')
    exact=parameter_hash(model.policy)==parameter_hash(last.policy)
    torch.testing.assert_close(model.policy.optimizer.state_dict(),last.policy.optimizer.state_dict(),rtol=0,atol=0)
    if not exact:raise AssertionError('Replayed final weights differ')
    write_json(args.output,dict(forks=results,exact_final_weights=exact,exact_final_optimizer=True,
        maximum_behavior_mean_error=max(checks),rollouts=len(pieces),elapsed_s=time.monotonic()-started,
        caveat='LR forks are one-update causal comparisons on the SAME behavior rollout. '
               'The reference chain exactly reproduces the original final model; no new longitudinal training.'))
    env.close();other.close()
    print('exact final replay',exact,'elapsed',time.monotonic()-started,flush=True)


def gradients(args):
    source=json.loads((args.run/'summary.json').read_text());pieces=archives(args.run)
    data={k:np.concatenate([a[k] for _,a in pieces]) for k in pieces[0][1]}
    labels=np.zeros(len(data['actions']),dtype=int);previous=source['initial_steps']
    # Disjoint groups: successful/failed first second of down; later down; up; others.
    for e in source['episodes']:
        begin=previous-source['initial_steps'];end=e['upper_step']-source['initial_steps'];previous=e['upper_step']
        name=e['task']['name']
        if name=='train_step_0.006_-0.006':
            labels[begin:end]=3;labels[begin+4:begin+14]=1 if e['passed'] else 2
        elif name=='train_step_-0.006_0.006':labels[begin:end]=4
    initial,env,_=load_probe(args.run/'initial.zip',resume=True)
    last,other,_=load_probe(args.run/'last.zip')
    selected=labels==1
    fixed={}
    for name,model in (('initial',initial),('last',last)):
        d=distributions(model,data['observations'][selected],data['actions'][selected])
        fixed[name]={k:float(v.mean()) for k,v in d.items()}
        with torch.no_grad():
            x=torch.tensor(data['observations'][selected].reshape(-1,15));x[:,14]=0.
            b=model.policy.get_distribution(x).distribution
            alpha,beta=b.concentration1.numpy(),b.concentration0.numpy()
            mass=betainc(alpha,beta,.15)-betainc(alpha,beta,.05)
            fixed[name]['nominal_band_0_05_0_15_mean_mass']=float(mass.mean())
    fixed['sampled_action_mean']=float(data['actions'][selected].mean())
    # Sum the first epoch's objectives at the initial weights. Reproduce each
    # minibatch's advantage normalization, without advancing weights between batches.
    a=pieces[0][1];n=len(a['observations']);permutation=np.random.permutation(n)
    weights=np.zeros(n,dtype=np.float32)
    raw=torch.tensor(a['advantages'].reshape(-1))
    for start in range(0,n,initial.batch_size):
        indices=permutation[start:start+initial.batch_size]
        values=raw[indices];weights[indices]=((values-values.mean())/(values.std()+1e-8)).numpy()
    x=torch.tensor(a['observations'].reshape(-1,15));actions=torch.tensor(a['actions'].reshape(-1,1))
    lp=initial.policy.get_distribution(x).log_prob(actions)
    named=[(name,p) for name,p in initial.policy.named_parameters()
           if name.startswith(('mlp_extractor.encoder.','action_net.'))]
    parameters=[p for _,p in named]
    def vector(objective):
        gs=torch.autograd.grad(objective,parameters,retain_graph=True,allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                          for p,g in zip(parameters,gs,strict=True)]).detach().double()
    success_x=torch.tensor(data['observations'][selected].reshape(-1,15));success_x[:,14]=0.
    success_actions=torch.tensor(data['actions'][selected].reshape(-1,1))
    target=vector(initial.policy.get_distribution(success_x).log_prob(success_actions).mean())
    # Frozen RMSprop metric, not the changing preconditioner of actual minibatches.
    inverse=[]
    for _,p in named:
        state=initial.policy.optimizer.state[p]
        inverse.append((state['square_avg'].sqrt()+initial.policy.optimizer.param_groups[0]['eps']).reciprocal().reshape(-1))
    inverse=torch.cat(inverse).double()
    names={0:'other_tasks',1:'successful_down_first_second',2:'failed_down_first_second',3:'remaining_down',4:'large_up'}
    groups={};vectors={}
    for label,name in names.items():
        mask=labels[:n]==label
        g=vector((torch.tensor(weights)*lp*torch.tensor(mask)).sum()/n)
        vectors[name]=g
        groups[name]=dict(samples=int(mask.sum()),norm=float(g.norm()),
            projection_on_nominal_winning_log_prob=float(torch.dot(g,target)),
            rmsprop_metric_projection=float(torch.dot(g*inverse,target)))
    cosine={i:{j:float(torch.dot(g,h)/(g.norm()*h.norm()).clamp_min(1e-30))
               for j,h in vectors.items()} for i,g in vectors.items()}
    # Counterfactual score of a learnable stationary OU mean, at its ACTUAL m0.
    # This parameter does not exist in the trained policy. No update is applied.
    reward_path=args.run.parent/'retention_rewards.json'
    probe_direction=None
    if reward_path.exists():
        rewards_by_end={r['end_step']:r['physical_return'] for r in json.loads(reward_path.read_text())['episodes']}
        tau=source['settings']['correlation_s']
        rho=np.exp(-.1/tau) if tau else 0.
        records=[];previous=source['initial_steps']
        for e in source['episodes']:
            begin=previous-source['initial_steps'];end=e['upper_step']-source['initial_steps'];previous=e['upper_step']
            if e['upper_step'] not in rewards_by_end:continue
            z=data['observations'][begin:end,0,14].astype(float)
            score_mean=z[0]+np.sum(z[1:]-rho*z[:-1])/(1+rho)
            def log_density(mean):
                return -.5*(z[0]-mean)**2-.5*np.sum(
                    (z[1:]-rho*z[:-1]-(1-rho)*mean)**2)/(1-rho*rho)
            finite_difference=(log_density(1e-5)-log_density(-1e-5))/2e-5
            np.testing.assert_allclose(score_mean,finite_difference,rtol=1e-7,atol=1e-7)
            records.append((rewards_by_end[e['upper_step']],score_mean))
        r,s=np.asarray(records).T
        estimate=float(np.mean((r-r.mean())*s))
        generator=np.random.default_rng(0);draw=generator.integers(0,len(r),size=(2000,len(r)))
        sampled_r,sampled_s=r[draw],s[draw]
        estimates=np.mean((sampled_r-sampled_r.mean(1,keepdims=True))*sampled_s,axis=1)
        probe_direction=dict(episodes=len(r),reinforce_score_for_hypothetical_probe_mean=estimate,
            bootstrap_95_interval=np.quantile(estimates,[.025,.975]).tolist(),
            caveat='Descriptive covariance across changing behavior policies. Hypothetical OU mean '
                   'is absent from current trainable parameters; no new policy or training result.')
    result=dict(fixed_success_states=fixed,initial_epoch_gradient_groups=groups,gradient_cosine=cosine,
        counterfactual_probe_mean_score=probe_direction,
        caveat='Fixed-weight local diagnostic, using the first epoch minibatch normalizations; '
               'not a reconstruction of sequential clipped/RMSprop updates. Positive projection '
               'increases log probability of winning commands with probe0. RMSprop metric is frozen.')
    write_json(args.output,result);env.close();other.close()
    print(result,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('rewards','updates','gradients'))
    p.add_argument('--run',type=Path,default=Path('runs/calm_temporal/persistent'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(1)
    {'rewards':rewards,'updates':updates,'gradients':gradients}[args.phase](args)


if __name__=='__main__':main()
