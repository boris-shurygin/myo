"""Continue exactly one neutral-start motor task; retain the parent's D/PPO."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.distributions import Beta
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_acceleration_single as experiment
from myo.acceleration_fraction_recovery import RecoveryMonitor
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.train_vertical_ppo import write_json


def correlation(x, y):
    if len(x) < 3 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return None
    return float(np.corrcoef(x, y)[0, 1])


class Capture(BaseCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model, self.model.single_study)
        self.rows, self.dones, self.concentrations = [], [], []

    def _on_step(self):
        m = self.model; info = self.locals['infos'][0]
        m.pending_h.append(info['amp_history'].copy()); m.pending_r.append(info['amp_reference'].copy())
        action = self.locals['actions'][0]
        self.rows.append([info['physical_time_s'], info['physical_q_m'], info['physical_v_m_s'],
            info['acceleration_m_s2'], info['target_acceleration_m_s2'], *action,
            float(self.locals['rewards'][0])])
        self.dones.append(bool(self.locals['dones'][0]))
        d = m.policy.action_dist.distribution
        self.concentrations.append(torch.cat((d.concentration1, d.concentration0), -1).detach().cpu().numpy()[0])
        return True

    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        obs = torch.as_tensor(b.observations.reshape(-1, experiment.base.OBS_SIZE))
        actions = torch.as_tensor(b.actions.reshape(-1, 2))
        with torch.no_grad():
            d = self.model.policy.get_distribution(obs).distribution
            lp32 = d.log_prob(actions).sum(-1)
            lp64 = Beta(d.concentration1.double(), d.concentration0.double()).log_prob(actions.double()).sum(-1)
            old = torch.tensor(np.asarray(self.concentrations), dtype=torch.float64)
            old64 = Beta(old[:, :2], old[:, 2:]).log_prob(actions.double()).sum(-1)
        delta32 = lp32.numpy()-b.log_probs.reshape(-1)
        delta64 = (lp64-old64).numpy()
        self.numeric = dict(pre_update_log_ratio32_rmse=float(np.sqrt(np.mean(delta32**2))),
            pre_update_log_ratio32_max=float(np.max(abs(delta32))),
            pre_update_log_ratio64_rmse=float(np.sqrt(np.mean(delta64**2))),
            log_prob32_error_rmse=float(np.sqrt(np.mean((b.log_probs.reshape(-1)-old64.numpy())**2))))


def rollout_audit(model, capture):
    b = model.rollout_buffer; starts = b.episode_starts.reshape(-1).astype(bool)
    obs = torch.as_tensor(b.observations.reshape(-1, experiment.base.OBS_SIZE))
    actions = torch.as_tensor(b.actions.reshape(-1, 2))
    with torch.no_grad():
        _, lp, _ = model.policy.evaluate_actions(obs, actions)
    change = lp.cpu().numpy()-b.log_probs.reshape(-1)
    episodes, start = [], None
    for i, done in enumerate(capture.dones):
        if starts[i]:
            start = i
        if done and start is not None:
            rows = np.asarray(capture.rows[start:i+1]); result = experiment.metrics(rows)
            raw = rows[:, -1]
            result.update(reward_return=float(np.sum(raw)),
                discounted_raw_return=float(np.sum(raw*model.gamma**np.arange(len(raw)))),
                bootstrap_component=float(np.sum(b.rewards[start:i+1])-np.sum(raw)),
                advantage_mean=float(np.mean(b.advantages[start:i+1])),
                log_probability_change=float(np.sum(change[start:i+1])))
            episodes.append(result); start = None
    error = [e['total_acceleration_rmse_m_s2'] for e in episodes]
    return dict(**capture.numeric, episodes=episodes,
        reward_vs_error=correlation([e['reward_return'] for e in episodes], error),
        advantage_vs_error=correlation([e['advantage_mean'] for e in episodes], error),
        likelihood_change_vs_error=correlation([e['log_probability_change'] for e in episodes], error))


def run(args):
    args.output.mkdir(parents=True, exist_ok=False); (args.output/'audit').mkdir()
    torch.set_num_threads(1); started = time.monotonic()
    if args.resume:
        model, env, _ = experiment.load(args.resume, resume=True)
        study = model.single_study; started -= study['elapsed_s']
        for key, value in (('minimum_fresh_steps', args.minimum_fresh_steps),
                           ('patience', args.patience), ('evaluation_every', args.evaluate_every)):
            if study['protocol'][key] != value:
                raise ValueError('Resume stopping protocol differs from the checkpoint')
    else:
        model, env = experiment.migrate(args.parent)
        study = dict(status='running', parent=model.single_parent, baseline_steps=model.num_timesteps,
            history=[], records={}, stale=0, confirmations=0, best_key=None, best_fresh_steps=None,
            stop_reason=None, elapsed_s=0., cpu_affinity=sorted(os.sched_getaffinity(0)),
            nice=os.getpriority(os.PRIO_PROCESS, 0), torch_threads=1,
            protocol=dict(minimum_fresh_steps=args.minimum_fresh_steps, patience=args.patience,
                evaluation_every=args.evaluate_every, progress_fraction=.02,
                learning_rate=float(model.learning_rate), concentration=model.concentration,
                success='three deterministic practical passes after >=16384 fresh steps; report original formal pass too',
                task='fast +20mm/0.5s; q=v=0, tempo=1; motor tasks only; D/uniformity retain all nine'))
        model.single_study = study
        model.single_recovery = RecoveryMonitor()
        initial = experiment.evaluate(model)
        write_json(args.output/'initial_evaluation.json', initial)
        c = initial['cases'][0]
        study['initial_metrics'] = {k:v for k,v in c.items() if k != 'samples'}
        study['records'] = {k:c[k] for k in ('total_acceleration_rmse_m_s2', 'position_rmse_m', 'velocity_rmse_m_s')}
        study.update(best_key=[int(c['practical_pass']), -int(c['failed']), -c['total_acceleration_rmse_m_s2']],
                     best_fresh_steps=0)
    capture = Capture()

    def persist(name='last.zip'):
        study.update(elapsed_s=time.monotonic()-started, trained_steps=model.num_timesteps,
            fresh_steps=model.num_timesteps-study['baseline_steps'], recovery=asdict(model.single_recovery))
        experiment.save(model, env, args.output/name)
        write_json(args.output/'summary.json', study)

    persist('start.zip')
    if not args.resume:
        persist('best.zip')
    while study['stop_reason'] is None:
        fit = model.fit_discriminator(maximum_updates=args.d_updates)
        with (args.output/'discriminator.jsonl').open('a') as f:
            f.write(json.dumps(dict(steps=model.num_timesteps, **fit))+'\n')
        print('D', model.num_timesteps-study['baseline_steps'], fit['updates'], fit['stop_reason'],
              round(fit['quality']['score'], 4), flush=True)
        if not fit['quality']['passed']:
            if model.single_recovery.observe([fit]):
                study['stop_reason'] = 'extended_discriminator_plateau'
            persist(); continue
        model.single_recovery = RecoveryMonitor()
        model.bind(env); model.learn(model.n_steps, reset_num_timesteps=False, callback=capture)
        audit = rollout_audit(model, capture)
        fresh = model.num_timesteps-study['baseline_steps']
        with (args.output/'updates.jsonl').open('a') as f:
            f.write(json.dumps(dict(fresh_steps=fresh, **model.last_audit, **audit))+'\n')
        if fresh == model.n_steps or fresh % 8192 == 0:
            b = model.rollout_buffer
            np.savez_compressed(args.output/'audit'/f'rollout_{fresh:07d}.npz',
                observations=b.observations, actions=b.actions, rewards=b.rewards, values=b.values,
                returns=b.returns, advantages=b.advantages, old_log_probs=b.log_probs,
                episode_starts=b.episode_starts, physical_rows=np.asarray(capture.rows),
                concentrations=np.asarray(capture.concentrations), dones=np.asarray(capture.dones))
        if fresh % args.evaluate_every == 0 or args.smoke:
            result = experiment.evaluate(model); c = result['cases'][0]
            sampled = experiment.evaluate(model, deterministic=False, seeds=(101, 102, 103, 104))
            write_json(args.output/'audit'/f'evaluation_{fresh:07d}.json', dict(mean=result, sampled=sampled))
            improved = False
            for key in ('total_acceleration_rmse_m_s2', 'position_rmse_m', 'velocity_rmse_m_s'):
                old = study['records'].get(key, float('inf'))
                if c[key] <= .98*old:
                    study['records'][key] = c[key]; improved = True
            study['stale'] = 0 if improved else study['stale']+1
            key = [int(c['practical_pass']), -int(c['failed']), -c['total_acceleration_rmse_m_s2']]
            study['history'].append(dict(fresh_steps=fresh, metrics={k:v for k,v in c.items() if k != 'samples'},
                sampled=[{k:v for k,v in x.items() if k != 'samples'} for x in sampled['cases']], stale=study['stale']))
            if study['best_key'] is None or key > study['best_key']:
                study.update(best_key=key, best_fresh_steps=fresh); persist('best.zip')
            study['confirmations'] = study['confirmations']+1 if c['practical_pass'] else 0
            print('EVAL',fresh,'aRMSE',round(c['total_acceleration_rmse_m_s2'],5),'aNRMSE',round(c['active_nrmse'],3),
                'q_end_mm',round(c['end_q_m']*1000,2),'v_end_mm_s',round(c['end_v_m_s']*1000,2),
                'q_final_mm',round(c['final_q_m']*1000,2),'formal',c['formal_pass'],
                'practical',c['practical_pass'],'stale',study['stale'],flush=True)
            if fresh >= 16384 and study['confirmations'] >= 3:
                study['stop_reason'] = 'practical_success_three_times'
            elif fresh >= args.minimum_fresh_steps and study['stale'] >= args.patience:
                study['stop_reason'] = 'single_task_development_plateau'
        if args.smoke:
            study['stop_reason'] = 'smoke_only'
        if args.maximum_fresh_steps and fresh >= args.maximum_fresh_steps:
            study['stop_reason'] = 'explicit_debug_budget'
        persist()
    study['status'] = 'complete'; persist()
    if (args.output/'best.zip').exists():
        chosen, _, _ = experiment.load(args.output/'best.zip')
        write_json(args.output/'selected_evaluation.json', dict(mean=experiment.evaluate(chosen),
            sampled=experiment.evaluate(chosen, deterministic=False, seeds=tuple(range(201, 217)))))
    print('END',study['fresh_steps'],study['stop_reason'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path('runs/acceleration_reward_ready/full_seed0/segment_000/best.zip'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--minimum-fresh-steps',type=int,default=131072)
    parser.add_argument('--patience',type=int,default=12)
    parser.add_argument('--evaluate-every',type=int,default=4096)
    parser.add_argument('--d-updates',type=int,default=65536)
    parser.add_argument('--maximum-fresh-steps',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args())
