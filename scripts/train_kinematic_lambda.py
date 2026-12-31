"""KS-LAMBDA-01: matched native continuations with GAE lambda .95/1."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_kinematic_lambda as c


def write(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def append(path, data):
    with Path(path).open('a') as f:
        f.write(json.dumps(data, allow_nan=False)+'\n')


class Callback(BaseCallback):
    def _on_step(self):
        return True


def compact(panel):
    return {k:v for k,v in panel.items() if k != 'cases'}


def check_initial(panel):
    panels = json.loads((c.PARENT.parent/'best_evaluation.json').read_text())
    expected = c.parent.combine_panels(panels['train'], panels['validation'])
    for key in ('successes', 'total', 'failures'):
        assert panel[key] == expected[key]
    for row, original in zip(panel['cases'], expected['cases'], strict=True):
        assert (row['name'], row['start_frame'], row['passed']) == (original['name'], original['start_frame'], original['passed'])
        np.testing.assert_allclose(row['samples'], original['samples'], atol=1e-8, rtol=0)
        np.testing.assert_allclose(row['M'], original['M'], atol=1e-8, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', required=True, choices=tuple(c.VARIANTS))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = c.ROOT/'runs/kinematic_lambda/KL01'/args.variant
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    args.output.mkdir(parents=True, exist_ok=True)
    lower, identity = c.load_lower()
    lower_hash = c.parameter_hash(lower.policy)
    if args.resume:
        model, env, _ = c.load(args.resume, lower, identity, resume=True)
        if model.study.get('stop_reason') not in (None, 'interrupted'):
            raise ValueError('Finished lambda branch requires a new protocol')
        if model.lambda_study['variant'] != args.variant:
            raise ValueError('Resume variant mismatch')
        model.study.update(status='running', stop_reason=None)
    else:
        if (args.output/'protocol.json').exists():
            raise FileExistsError('Use --resume; preserve the study')
        model, env, meta = c.parent.load(c.PARENT, lower, identity, resume=True)
        assert meta['checkpoint_sha256'] == c.PARENT_SHA and model.num_timesteps == c.PARENT_STEPS
        counters = dict(accepted=model.accepted_steps, rejected=model.rejected_steps, D=model.disc_updates)
        c.configure_lambda(model, args.variant)
        initial = c.evaluate_monitor(model, env.dataset, lower, identity)
        check_initial(initial)
        model.lambda_parent_study = copy.deepcopy(model.study)
        monitor = c.Monitor(phase='post_probe', phase_start=c.PARENT_STEPS, anchor=initial['mean_profile_mse'])
        model.study = dict(status='running', stop_reason=None, best_rank=[initial['failures'], initial['mean_profile_mse']],
            best_steps=c.PARENT_STEPS, start_steps=c.PARENT_STEPS, monitor=asdict(monitor),
            elapsed_s=0., parent_elapsed_s=model.lambda_parent_study['elapsed_s'], parent_counters=counters,
            events=[dict(kind='GAE_lambda_branch_preserved_optimizer', steps=c.PARENT_STEPS,
                         variant=args.variant, lr=float(model.learning_rate), concentration=model.concentration)])
        assert float(model.learning_rate) == 7.5e-6 and model.concentration == 81.
        resolved = dict(study='KS-LAMBDA-01', version='1.0',
            contract=c.contract(env.dataset, identity, model.lambda_study),
            parent=dict(path=str(c.PARENT), sha256=c.PARENT_SHA, counters=counters, initial_native_replay=True),
            gae=model.lambda_study, phase='post_probe', lr=7.5e-6, k=81,
            rollout=model.n_steps, batch=model.batch_size, epochs=model.n_epochs,
            gamma=model.gamma, gae_lambda=model.gae_lambda, entropy=model.ent_coef,
            value_coefficient=model.vf_coef, max_grad_norm=model.max_grad_norm, target_kl=model.target_kl,
            cap=c.CAP, controls=8192, min_new_steps=32768, patience=4, improvement=.02,
            optimizer=dict(name='RMSprop', alpha=.99, eps=1e-5, momentum=0., weight_decay=0.),
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
            affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), threads=torch.get_num_threads(),
            started_utc=datetime.now(timezone.utc).isoformat())
        write(args.output/'protocol.json', resolved)
        (args.output/'protocol.snapshot.md').write_bytes((c.ROOT/'docs/kinematic-skills-lambda-protocol.md').read_bytes())
        for name in resolved['contract']['sources']:
            target = args.output/'sources'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((c.ROOT/name).read_bytes())
        append(args.output/'evaluations.jsonl', initial)
        write(args.output/'best_monitor.json', initial)
        for name in ('initial', 'best', 'last'):
            c.save(model, env, args.output/f'{name}.zip')
        print('INITIAL '+json.dumps(compact(initial)), flush=True)
    dataset = env.dataset
    monitor = c.Monitor(**model.study['monitor'])
    stop, started, prior = None, time.monotonic(), model.study['elapsed_s']
    try:
        if model.pending_h:
            model.fit_discriminator()
        while stop is None:
            began = time.monotonic()
            model.learn(1024, reset_num_timesteps=False, callback=Callback())
            c.validate_lambda(model)
            values = model.rollout_buffer.values
            audit = dict(steps=model.num_timesteps, new_steps=model.num_timesteps-c.PARENT_STEPS,
                phase=monitor.phase, lr=float(model.learning_rate), concentration=model.concentration,
                gae_lambda=model.gae_lambda, buffer_gae_lambda=model.rollout_buffer.gae_lambda,
                advantage_std=float(model.rollout_buffer.advantages.std()),
                return_min=float(model.rollout_buffer.returns.min()), return_max=float(model.rollout_buffer.returns.max()),
                elapsed_s=time.monotonic()-began, raw_V_min=float(values.min()), raw_V_max=float(values.max()),
                raw_V_above100=int((values > 100).sum()), **model.last_audit)
            append(args.output/'updates.jsonl', audit)
            print(json.dumps(audit), flush=True)
            if not audit.get('bootstrap_only') and audit['accepted_steps'] == 0:
                model.learning_rate = max(1e-7, float(model.learning_rate)/2)
                model._setup_lr_schedule()
                for g in model.policy.optimizer.param_groups:
                    g['lr'] = model.learning_rate
                model.study['events'].append(dict(kind='whole_rollout_KL_backoff', steps=model.num_timesteps, lr=model.learning_rate))
            if model.num_timesteps%8192:
                continue
            panel = c.evaluate_monitor(model, dataset, lower, identity)
            append(args.output/'evaluations.jsonl', panel)
            stop = monitor.observe(model.num_timesteps, panel)
            if stop is None and model.num_timesteps >= c.CAP:
                stop = 'motor_budget'
            model.study['monitor'] = asdict(monitor)
            model.study['elapsed_s'] = prior+time.monotonic()-started
            rank = [panel['failures'], panel['mean_profile_mse']]
            if rank < model.study['best_rank']:
                model.study.update(best_rank=rank, best_steps=model.num_timesteps)
                write(args.output/'best_monitor.json', panel)
                c.save(model, env, args.output/'best.zip')
            write(args.output/'last_monitor.json', panel)
            c.save(model, env, args.output/'last.zip')
            print('EVALUATION '+json.dumps(compact(panel)), flush=True)
    except KeyboardInterrupt:
        stop = 'interrupted'
    except c.DiscriminatorFailure as error:
        stop = 'discriminator_plateau' if 'plateau' in str(error) else 'discriminator_budget'
        write(args.output/'failure.json', dict(steps=model.num_timesteps, error=str(error), qa=model.discriminator_quality()))
    except (FloatingPointError, c.RewardGateFailure) as error:
        stop = 'numerical_failure'
        write(args.output/'failure.json', dict(steps=model.num_timesteps, error=str(error)))
    model.study.update(status='complete' if stop in ('success', 'motor_plateau') else 'stopped',
        stop_reason=stop, monitor=asdict(monitor), elapsed_s=prior+time.monotonic()-started)
    assert lower_hash == c.parameter_hash(lower.policy)
    c.save(model, env, args.output/'last.zip')
    summary = dict(variant=args.variant, steps=model.num_timesteps, new_steps=model.num_timesteps-c.PARENT_STEPS,
        accepted=model.accepted_steps, rejected=model.rejected_steps, disc_updates=model.disc_updates,
        study=model.study, lower_unchanged=True, final_evaluation_complete=False)
    write(args.output/'summary.json', summary)
    env.close()
    if stop not in ('interrupted', 'numerical_failure'):
        for name in ('best', 'last'):
            selected, other, _ = c.load(args.output/f'{name}.zip', lower, identity)
            result = {split:c.evaluate(selected, dataset, lower, identity, split) for split in ('train', 'validation', 'test')}
            if name == 'best':
                result['sampled_test'] = c.evaluate(selected, dataset, lower, identity, 'test',
                    deterministic=False, seeds=range(801, 817), samples=False)
            write(args.output/f'{name}_evaluation.json', result)
            other.close()
        summary['final_evaluation_complete'] = True
        write(args.output/'summary.json', summary)
    print('FINAL '+json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
