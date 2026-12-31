"""Fresh, matched upper PPO over all codes, retaining the old eight task goals."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo.train_vertical_hierarchy import backoff_rejected_rollout, configure_gae
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import save_compact
from myo.vertical_motion_ppo import parameter_hash
from myo import vertical_repertoire_upper as upper


def metrics(panel):
    return {s: dict(passed=r['passed'], rmse=r['scored_rmse_m'],
                    fractions=[c['in_tolerance'] for c in r['cases']]) for s, r in panel.items()}


def observe(progress, panel):
    candidate = metrics(panel); improved = False
    if not progress['records']:
        progress['records'] = candidate
        return True
    for split, row in candidate.items():
        best = progress['records'][split]
        if row['passed'] > best['passed']:
            best['passed'] = row['passed']; improved = True
        if row['rmse'] <= best['rmse']*.98:
            best['rmse'] = row['rmse']; improved = True
        for i, fraction in enumerate(row['fractions']):
            if fraction >= best['fractions'][i]+.02:
                best['fractions'][i] = fraction; improved = True
    progress['stale'] = 0 if improved else progress['stale']+1
    return improved


def run(args):
    torch.set_num_threads(1); args.output.mkdir(parents=True, exist_ok=False)
    data = upper.bundle(args.lower, old=args.old)
    env = upper.RepertoireEnv(data)
    model = upper.make_upper(env, seed=args.seed, learning_rate=3e-4, n_steps=1024)
    configure_gae(model, .95)
    frozen = parameter_hash(env.executor.policy)
    progress = dict(phase=0, phase_start=0, stale=0, records={}, confirmations=0, best_key=None)
    progress.update(training_episodes=0, training_physical_failures=0, native_transitions=0,
                    training_code_counts=[0]*env.action_space.n)
    model.repertoire_progress = progress
    plan = dict(lower_path=str(args.lower), lower_sha256=data['parent_sha256'], seed=args.seed,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                interface='categorical choice of existing canonical train codes; same4x128 actor/critic in both arms',
                goals='unchanged compact stage0 eight goals', plateau='minimum32768 per strategy,6 stale checks every4096',
                strategies=[dict(lr=3e-4), dict(lr=5e-5), dict(lr=1e-5)])
    write_json(args.output/'plan.json', plan)
    summary = dict(status='running', plan=plan, progress=progress, history=[], test_opened=False)
    started = time.monotonic(); stop = None

    class Audit(BaseCallback):
        def _on_step(self):
            progress['training_code_counts'][int(self.locals['actions'][0])] += 1
            progress['native_transitions'] += len(self.locals['infos'][0]['lower_samples'])
            if self.locals['dones'][0]:
                progress['training_episodes'] += 1
                progress['training_physical_failures'] += int(self.locals['infos'][0]['physical_failure'])
            return True

        def _on_rollout_start(self):
            backoff_rejected_rollout(model, model.progress)

    while stop is None:
        model.learn(4096, reset_num_timesteps=False, callback=Audit())
        if parameter_hash(env.executor.policy) != frozen:
            raise RuntimeError('Upper training changed frozen lower')
        panel = {s: upper.evaluate(model, s) for s in ('train', 'validation')}
        improved = observe(progress, panel)
        ready = all(r['passed'] == 8 and not r['failures'] for r in panel.values())
        progress['confirmations'] = progress['confirmations']+1 if ready else 0
        dev = panel['validation']
        key = [dev['passed'], -dev['failures'], min(c['in_tolerance'] for c in dev['cases']), -dev['scored_rmse_m']]
        if progress['best_key'] is None or key > progress['best_key']:
            progress.update(best_key=key, best_steps=model.num_timesteps)
            save_compact(model, env, args.output/'best.zip')
        row = dict(steps=model.num_timesteps, phase=progress['phase'], panel=panel,
                   improved=improved, stale=progress['stale'], ppo=model.last_audit)
        summary['history'].append(row)
        print('EVAL', model.num_timesteps, 'phase', progress['phase'],
              [(s, r['passed'], round(r['scored_rmse_m']*1000, 3)) for s, r in panel.items()],
              'stale', progress['stale'], flush=True)
        if progress['confirmations'] >= 2:
            stop = 'all_train_development_twice'
        elif model.num_timesteps-progress['phase_start'] >= 32768 and progress['stale'] >= 6:
            if progress['phase'] == 2:
                stop = 'train_development_plateau'
            else:
                save_compact(model, env, args.output/f"phase{progress['phase']}_end.zip")
                progress.update(phase=progress['phase']+1, phase_start=model.num_timesteps, stale=0)
                strategy = plan['strategies'][progress['phase']]
                model.learning_rate = strategy['lr']; model._setup_lr_schedule()
        summary.update(status='complete' if stop else 'running', stop_reason=stop,
                       trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
        save_compact(model, env, args.output/'last.zip')
        write_json(args.output/'summary.json', summary)
    best, best_env, _ = upper.load(args.output/'best.zip')
    selected = {s: upper.evaluate(best, s, samples=True) for s in ('train', 'validation', 'test')}
    write_json(args.output/'selected_evaluation.json', selected)
    summary.update(selected_steps=best.num_timesteps, test_opened=True,
                   elapsed_s=time.monotonic()-started)
    write_json(args.output/'summary.json', summary)
    best.get_env().close(); model.get_env().close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lower', type=Path, required=True)
    parser.add_argument('--old', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
