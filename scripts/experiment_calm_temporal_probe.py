"""Matched iid/persistent code-choice probes and subsequent conditional PPO."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo.calm_training_protocol import Progress
from myo.compact_temporal_exploration import migrate, ProbeSettings, load_probe, evaluate_probe
from myo.compact_velocity_reward import load_velocity_compact
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import save_compact, evaluate_compact, compact_tasks
from myo.vertical_motion_ppo import parameter_hash
from train_calm_compact_upper_velocity import panel, rank


def probe(args):
    results = {}; identity = None; successes = {}
    parent, env, _ = load_velocity_compact(args.controller)
    baseline = {s: evaluate_compact(parent, s) for s in ('train','validation')}
    parent.get_env().close()
    started = time.monotonic()
    for name, tau in (('iid',0.),('persistent',1.)):
        directory = args.output/name; directory.mkdir()
        model, env = migrate(args.controller, ProbeSettings(correlation_s=tau))
        before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
        if identity is not None:
            assert before == identity
        identity = before
        deterministic = {s: evaluate_probe(model,s) for s in ('train','validation')}
        for s in deterministic:
            assert deterministic[s]['passed'] == baseline[s]['passed']
            assert abs(deterministic[s]['scored_rmse_m']-baseline[s]['scored_rmse_m']) < 1e-12
        save_compact(model,env,directory/'initial.zip')
        records = []
        for seed in range(9000,9000+args.repetitions):
            result = evaluate_probe(model, sampled=True, seed=seed,
                task_list=[compact_tasks(s,0)[-1] for s in ('train','validation')], samples=True)
            for c in result['cases']:
                rows = c.pop('samples')
                if c['passed']:
                    successes[f'{name}_{seed}_{c["task"]["name"]}'] = np.asarray(rows)
            records.append(dict(seed=seed,**result))
        assert before == (parameter_hash(model.policy),parameter_hash(env.executor.policy))
        results[name] = dict(settings=asdict(env.probe_settings), deterministic=deterministic,
            records=records, per_task={t.name: dict(passed=sum(c['passed'] for r in records for c in r['cases']
                if c['task']['name']==t.name),total=args.repetitions)
                for t in (compact_tasks(s,0)[-1] for s in ('train','validation'))})
        env.close()
        write_json(args.output/'summary.json',dict(results=results,elapsed_s=time.monotonic()-started,
            weights_unchanged=True,training_updates=0,cpu_affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),marginal='same stationary Gaussian probe; tau alone differs'))
        np.savez_compressed(args.output/'successful_native.npz',**successes)
        print(name,results[name]['per_task'],'elapsed',time.monotonic()-started,flush=True)


def train(args):
    model, env, meta = load_probe(args.controller,resume=True)
    model.learning_rate = args.learning_rate; model._setup_lr_schedule()
    frozen = parameter_hash(env.executor.policy)
    start_steps = model.num_timesteps; accepted = model.accepted_steps
    initial = {s:evaluate_probe(model,s) for s in ('train','validation')}
    monitor = Progress(); monitor.observe(panel(initial['train'],initial['validation']),initial=True)
    model.progress = dict(history=[],stale=0,confirmations=0)
    progress = model.progress
    best = rank(initial['validation'])
    save_compact(model,env,args.output/'initial.zip');save_compact(model,env,args.output/'best.zip')
    summary = dict(status='running',parent_sha256=meta['checkpoint_sha256'],initial_steps=start_steps,
        initial=initial,settings=asdict(env.probe_settings),learning_rate=args.learning_rate,
        minimum_new_steps=args.minimum_steps,maximum_new_steps=args.max_steps,
        episodes=[],updates=[],history=[],cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=torch.get_num_threads(),lower_sha256=model.executor_bundle['parent_sha256'],
        probe_free_evaluation=True,original_reward_gate_timing=True,normalized_value=True,
        gamma=model.gamma,gae_lambda=model.gae_lambda,n_steps=model.n_steps)
    (args.output/'rollouts').mkdir()

    class Audit(BaseCallback):
        def _on_step(self):
            for info in self.locals['infos']:
                if 'probe_episode' in info:
                    row = dict(upper_step=model.num_timesteps,**info['probe_episode'])
                    summary['episodes'].append(row)
                    with (args.output/'episodes.jsonl').open('a') as f:
                        f.write(json.dumps(row,allow_nan=False)+'\n')
            return True

        def _on_rollout_end(self):
            b = model.rollout_buffer
            with torch.no_grad():
                observations=torch.as_tensor(b.observations.reshape(-1,15),device=model.device)
                d=model.policy.get_distribution(observations).distribution
                zero=observations.clone();zero[:,14]=0.
                base=model.policy.get_distribution(zero).distribution
            np.savez_compressed(args.output/'rollouts'/f'{model.num_timesteps}.npz',
                observations=b.observations,actions=b.actions,advantages=b.advantages,
                returns=b.returns,values=b.values,log_probs=b.log_probs,rewards=b.rewards,
                episode_starts=b.episode_starts,base_mean=base.mean.cpu().numpy(),
                conditional_mean=d.mean.cpu().numpy(),alpha=d.concentration1.cpu().numpy(),
                beta=d.concentration0.cpu().numpy())

        def _on_rollout_start(self):
            if model.last_audit:
                summary['updates'].append(dict(steps=model.num_timesteps,**model.last_audit))
                backoff_rejected_rollout(model,progress)

    started=time.monotonic(); stop='step_cap'
    print('initial',panel(initial['train'],initial['validation']),'lr',args.learning_rate,flush=True)
    write_json(args.output/'summary.json',summary)
    for _ in range(args.max_steps//2048):
        model.learn(2048,reset_num_timesteps=False,callback=Audit())
        assert parameter_hash(env.executor.policy)==frozen
        results={s:evaluate_probe(model,s) for s in ('train','validation')}
        monitor.observe(panel(results['train'],results['validation']))
        progress.update(stale=monitor.stale,confirmations=monitor.ready_streak,independent_monitor=monitor.state())
        row=dict(steps=model.num_timesteps,**results)
        progress['history'].append(row); summary['history'].append(row)
        if rank(results['validation'])<best:
            best=rank(results['validation']);save_compact(model,env,args.output/'best.zip')
        save_compact(model,env,args.output/'last.zip')
        hard=[e for e in summary['episodes'] if e['task']['name']==compact_tasks('train',0)[-1].name]
        summary.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started,
                       accepted_updates_added=model.accepted_steps-accepted,current_learning_rate=model.learning_rate,
                       successful_large_down=sum(e['passed'] for e in hard),large_down_episodes=len(hard))
        write_json(args.output/'summary.json',summary)
        print('steps',model.num_timesteps,'train',results['train']['passed'],'dev',results['validation']['passed'],
              'rmse_mm',round(results['validation']['scored_rmse_m']*1000,4),
              'sampled_down',summary['successful_large_down'],'/',len(hard),
              'stale',monitor.stale,'elapsed',round(time.monotonic()-started,1),flush=True)
        if monitor.ready_streak>=2:
            stop='ready_twice';save_compact(model,env,args.output/'ready.zip');break
        if model.num_timesteps-start_steps>=args.minimum_steps and monitor.stale>=4:
            stop='train_development_plateau';break
    summary.update(status='complete',stop_reason=stop,lower_weights_unchanged=parameter_hash(env.executor.policy)==frozen,
                   elapsed_s=time.monotonic()-started)
    write_json(args.output/'summary.json',summary)
    model.get_env().close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('probe','train'))
    p.add_argument('--controller',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repetitions',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=1e-5)
    p.add_argument('--max-steps',type=int,default=32768)
    p.add_argument('--minimum-steps',type=int,default=32768)
    args=p.parse_args()
    if args.repetitions<=0 or args.max_steps<=0 or args.max_steps%2048 or args.minimum_steps<0:
        p.error('Positive repetitions and complete training blocks required')
    torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=False)
    (probe if args.phase=='probe' else train)(args)


if __name__=='__main__':
    main()
