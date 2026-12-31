"""Shared-trajectory PPO versus short alternating updates at a fixed budget."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiment_vertical_consistent_exploration import construct, NARROW_STAGES
from experiment_vertical_alternating import retention
from myo.vertical_alternating import save_pair
from myo.vertical_consistent_exploration import evaluate, set_exploration
from myo.vertical_joint_ppo import (SharedCollector, adopt_joint, likelihood_audit,
                                    load_pair, sources)
from myo.vertical_motion_ppo import parameter_hash


STAGES = [dict(blocks=12, actor_lr=6.25e-7, ratio=9.),
          dict(blocks=6, actor_lr=6.25e-7/math.sqrt(3), ratio=27.),
          dict(blocks=6, actor_lr=6.25e-7/3, ratio=81.)]
BRANCHES = ('alternating', 'joint_matched_updates', 'joint_full')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def brief(result):
    return {k: v for k, v in result.items() if k != 'cases'}


def run(args, branch, data):
    directory = args.output/branch
    directory.mkdir()
    upper, lower, old_env = construct(args, 'consistent_annealed', data)
    adopt_joint(upper, lower)
    lower.task_contract['experiment'] = dict(branch=branch, stages=STAGES,
        parent_sha256=sha(args.parent), critic_sha256=sha(args.data/'critic_warm.pt'),
        training_seed=90000, rollout_native=1280, rollout_upper=256,
        upper_lr=1e-5, critic_lr=2.5e-6, native_budget=30720,
        epochs=5 if branch == 'joint_matched_updates' else 10,
        comparison='Both sample in every branch; alternating updates one level per block; joint updates both')
    collector = SharedCollector(upper, lower)
    old_env.close()
    initial = dict(upper=parameter_hash(upper.policy), lower=parameter_hash(lower.policy))
    frozen = dict(encoder=parameter_hash(lower.policy.mlp_extractor.encoder),
                  predictor=parameter_hash(lower.policy.mlp_extractor.predictor))
    initial_upper_steps = upper.num_timesteps
    initial_accepted = dict(lower=lower.accepted_steps, upper=upper.accepted_steps)
    summary = dict(status='running', branch=branch, sources=sources(),
        runner_sha256=sha(__file__), contract=copy.deepcopy(lower.task_contract),
        initial_hashes=initial, history=[], cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=torch.get_num_threads(),
        baseline_mean=evaluate(upper, lower),
        baseline_sample=evaluate(upper, lower, sampled=True, seeds=(33000,33001,33002)),
        note='One training seed; fixed plan, no plateau or general reproducibility claim')
    save_pair(upper, lower, directory/'initial')
    random.seed(90000); np.random.seed(90000); torch.manual_seed(90000)
    started = time.monotonic()
    trained = dict(lower=0, upper=0)
    for stage, settings in enumerate(STAGES, 1):
        set_exploration(lower, settings['ratio'], settings['actor_lr'], 2.5e-6)
        for block in range(settings['blocks']):
            rollout = collector.collect(1280)
            # Finish and check BOTH old likelihoods/GAEs before any optimizer.
            audits = {name: likelihood_audit(model) for name, model in (('lower',lower),('upper',upper))}
            for audit in audits.values():
                # Float32 hidden layers have a different GEMM rounding in
                # batched evaluation versus single-step collection. At the
                # narrow Beta this is amplified in log density (~1e-4).
                assert audit['max_log_error'] < .002 and audit['max_value_error'] < 2e-5, audits
            arrays = {'traces': rollout.pop('traces')}
            for name, model in (('lower', lower), ('upper', upper)):
                b = model.rollout_buffer
                for field in ('observations','actions','rewards','values','log_probs',
                              'episode_starts','advantages','returns'):
                    arrays[f'{name}_{field}'] = getattr(b, field).copy()
            np.savez_compressed(directory/f'rollout_{collector.native_total}.npz', **arrays)
            selected = (['lower'] if block % 2 == 0 else ['upper']) if branch == 'alternating' else ['lower','upper']
            updates = {}
            for name, model in (('lower', lower), ('upper', upper)):
                if name not in selected:
                    continue
                model.n_epochs = 5 if branch == 'joint_matched_updates' else 10
                model._current_progress_remaining = 1.
                model.train()
                trained[name] += model.rollout_buffer.buffer_size
                updates[name] = copy.deepcopy(model.last_audit)
                if model.last_audit['accepted_steps'] == 0:
                    if name == 'lower':
                        set_exploration(lower, settings['ratio'], model.learning_rate/2, 2.5e-6)
                    else:
                        model.learning_rate /= 2; model._setup_lr_schedule()
                    updates[name]['backoff_to'] = float(model.learning_rate)
            for name, model in (('lower', lower), ('upper', upper)):
                if name not in selected:
                    assert parameter_hash(model.policy) == rollout['hashes'][name]
            row = dict(stage=stage, block=block, native_total=collector.native_total,
                **rollout, likelihood=audits, updated=selected, updates=updates,
                policy_after=dict(lower=parameter_hash(lower.policy), upper=parameter_hash(upper.policy)))
            with (directory/'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
        result = dict(mean=evaluate(upper,lower), sample=evaluate(upper,lower,sampled=True))
        summary['history'].append(dict(stage=stage, native_steps=collector.native_total,
            exploration=copy.deepcopy(lower.task_contract['exploration']), results=result))
        save_pair(upper,lower,directory/f'stage{stage}')
        write(directory/'summary.json', summary)
        print(branch, 'stage', stage, {k:brief(v) for k,v in result.items()}, flush=True)
    assert collector.native_total == 30720
    assert parameter_hash(lower.policy.mlp_extractor.encoder) == frozen['encoder']
    assert parameter_hash(lower.policy.mlp_extractor.predictor) == frozen['predictor']
    summary.update(status='complete_budget', native_steps=collector.native_total,
        collected_lower_steps=lower.num_timesteps,
        collected_upper_steps=upper.num_timesteps-initial_upper_steps,
        trained_samples=trained,
        accepted_updates=dict(lower=lower.accepted_steps-initial_accepted['lower'],
                              upper=upper.accepted_steps-initial_accepted['upper']),
        final=dict(train_mean=evaluate(upper,lower,'train'),
            validation_mean=summary['history'][-1]['results']['mean'],
            validation_sample=evaluate(upper,lower,sampled=True,seeds=(33000,33001,33002)),
            test_mean=evaluate(upper,lower,'test'),
            test_sample=evaluate(upper,lower,'test',sampled=True,seeds=(33000,33001,33002))),
        old9_mean=retention(upper,lower,'validation'), elapsed_s=time.monotonic()-started)
    save_pair(upper,lower,directory/'last')
    a,b,c = load_pair(directory/'last',sampled=True)
    for sampled in (False,True):
        replay = evaluate(a,b,'test',sampled=sampled,seeds=(33000,33001,33002) if sampled else (33000,))
        assert replay == summary['final']['test_sample' if sampled else 'test_mean']
    c.close(); collector.close()
    summary['reload_exact'] = dict(mean=True,sample=True)
    summary['elapsed_s'] = time.monotonic()-started
    write(directory/'summary.json', summary)
    print(branch, 'complete', {k:brief(v) for k,v in summary['final'].items()}, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('runs/vertical_joint_ppo'))
    p.add_argument('--data',type=Path,default=Path('runs/vertical_adaptation_study'))
    p.add_argument('--parent',type=Path,default=Path('runs/calm_staged_upper/position_focused_lr/best.zip'))
    p.add_argument('--branches',nargs='+',choices=BRANCHES,default=list(BRANCHES))
    args = p.parse_args()
    # Reuse the exact parent/task-critic construction from the previous study.
    args.profile, args.stages = 'narrow_start', NARROW_STAGES
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=False)
    plan = dict(branches=args.branches, stages=STAGES, native_steps=30720,
        rollout_native=1280, rollout_upper=256, training_seed=90000,
        sources=sources(), runner_sha256=sha(__file__),
        constructor_sha256=sha(Path(__file__).with_name('experiment_vertical_consistent_exploration.py')),
        parent_sha256=sha(args.parent), data_sha256=sha(args.data/'dataset.npz'),
        critic_sha256=sha(args.data/'critic_warm.pt'),
        comparison='Equal physics/noise/LR/native budget; joint_matched halves epochs to match attempted optimizer steps')
    write(args.output/'plan.json',plan)
    (args.output/'runner.py').write_text(Path(__file__).read_text())
    data = dict(np.load(args.data/'dataset.npz'))
    summaries = [run(args,branch,data) for branch in args.branches]
    assert all(s['initial_hashes'] == summaries[0]['initial_hashes'] for s in summaries)
    write(args.output/'completed.json',dict(branches=args.branches,
        total_native_steps=sum(s['native_steps'] for s in summaries)))


if __name__ == '__main__':
    main()
