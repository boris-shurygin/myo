"""FB01: compare partial/full repertoire PPO blocks, stopping on success or plateau."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch

from myo import vertical_calm_full_batch as experiment
from myo.body_predictor import load_predictor
from myo.train_vertical_ppo import write_json


DOCUMENT = Path('docs/calm-full-batch-protocol.md')
EVALUATION_INTERVAL = 10240
PHASES = {
    'discovery': (3e-4, 1., 32768),
    'consolidation': (3e-5, 81., 32768),
    'acquisition': (1.5e-5, 729., 131072),
    'refinement': (7.5e-6, 729., 65536),
    'probe': (7.5e-6, 81., 10240),
    'post_probe': (7.5e-6, 81., 65536),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


def set_phase(model, env, state, phase):
    cap, concentration, _ = PHASES[phase]
    model.learning_rate = min(float(model.learning_rate), cap)
    model._setup_lr_schedule()
    model.concentration = concentration
    model.install_exploration()
    env.phase = 'warm' if phase == 'discovery' else 'canonical'
    state.update(phase=phase, phase_start=int(model.num_timesteps), stale=0,
                 phase_anchor=state.get('last_m'), probe_improved=False, needs_d=True, recovery=None)
    state['events'].append(dict(kind='phase', steps=int(model.num_timesteps), phase=phase,
                                learning_rate=model.learning_rate, concentration=concentration))


def observe(state, panel, steps):
    """One external validation score; gains in one skill cannot erase forgetting."""
    metric = float(panel['validation']['position_rmse_m'])
    anchor = state['phase_anchor']
    improved = anchor is None or metric <= anchor * .98
    state['last_m'] = metric
    if improved:
        state['phase_anchor'], state['stale'] = metric, 0
    else:
        state['stale'] += 1
    ready = all(p['passed'] == 50 and p['failures'] == 0 for p in panel.values())
    state['confirmations'] = state['confirmations'] + 1 if ready else 0
    changes = {}
    for split, result in panel.items():
        current = [i for i, case in enumerate(result['cases']) if case['passed']]
        previous = set(state['previous_pass'].get(split, []))
        changes[split] = dict(gained=sorted(set(current)-previous), lost=sorted(previous-set(current)))
        state['previous_pass'][split] = current
        state['ever_pass'][split] = sorted(set(state['ever_pass'].get(split, [])) | set(current))
    if state['confirmations'] >= 2:
        return improved, changes, 'success', None
    phase = state['phase']
    elapsed = steps-state['phase_start']
    if phase == 'probe':
        state['probe_improved'] |= improved
    next_phase = None
    stop = None
    if elapsed >= PHASES[phase][2]:
        if phase == 'discovery':
            next_phase = 'consolidation'
        elif phase == 'consolidation':
            next_phase = 'acquisition'
        elif phase == 'acquisition' and state['stale'] >= 6:
            next_phase = 'refinement'
        elif phase == 'refinement' and state['stale'] >= 6:
            next_phase = 'probe'
        elif phase == 'probe':
            if state['probe_improved']:
                next_phase = 'post_probe'
            else:
                stop = 'motor_plateau'
        elif phase == 'post_probe' and state['stale'] >= 6:
            stop = 'motor_plateau'
    return improved, changes, stop, next_phase


def quality_record(quality):
    ratios = []
    for row in quality['splits'].values():
        ratios.extend((row['real']/.85, row['wrong']/.85, row['rank']/.9,
                       min(row['family_ranking'].values())/.8, row['margin']/.2))
    return dict(score=quality['score'], mean_score=float(np.mean(ratios)),
                loss=quality['splits']['validation']['loss'])


def recover_discriminator(model, state, output, persist):
    recovery = state.get('recovery')
    if recovery is None:
        recovery = dict(updates=0, stale=0, anchor=quality_record(model.quality()))
        state['recovery'] = recovery
    while True:
        result = model.fit_discriminator(maximum_updates=32768)
        model.last_quality = result
        recovery['updates'] += result['updates']
        state['d_updates'] += result['updates']
        current = quality_record(result['after'])
        anchor = recovery['anchor']
        improved = False
        for key, threshold in (('score', .002), ('mean_score', .0005)):
            if current[key] >= anchor[key]+threshold:
                anchor[key] = current[key]
                improved = True
        if current['loss'] <= anchor['loss']*.995:
            anchor['loss'] = current['loss']
            improved = True
        recovery['stale'] = 0 if improved else recovery['stale']+1
        append(output/'discriminator.jsonl', dict(steps=model.num_timesteps, phase=state['phase'],
               total_d_updates=state['d_updates'], recovery=copy.deepcopy(recovery), **result))
        print('D_READY' if result['passed'] else 'D_RECOVERY', model.num_timesteps,
              recovery['updates'], 'score', round(current['score'], 4), flush=True)
        if result['passed']:
            state['needs_d'], state['recovery'] = False, None
            persist()
            return None
        if recovery['updates'] >= 32768 and recovery['stale'] >= 6:
            return 'discriminator_plateau'
        persist()


def summary(model, state):
    return dict(status='complete' if state['stop_reason'] else 'running', **state,
                trained_steps=int(model.num_timesteps), learning_rate=float(model.learning_rate),
                concentration=float(model.concentration), value_count=int(model.policy.value_net.count),
                lr_backoffs=model.progress.get('lr_backoffs', []))


def compact(panel):
    return {split: {key: value for key, value in result.items() if key != 'cases'}
            for split, result in panel.items()}


def sampled_evaluation(model, split, seed):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    original = model.predict
    try:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model.predict = lambda obs, **kwargs: original(obs, deterministic=False)
        result = experiment.evaluate(model, split)
    finally:
        model.predict = original
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    return result


def finalize(output):
    for name in ('best', 'best_pass', 'last'):
        path = output/(name+'.zip')
        if not path.exists():
            continue
        model, _, metadata = experiment.load(path)
        before = experiment.parameter_hash(model.policy)
        panel = {s: experiment.evaluate(model, s, samples=True) for s in ('train', 'validation', 'test')}
        write_json(output/(name+'_evaluation.json'), dict(steps=model.num_timesteps,
                   checkpoint_sha256=metadata['checkpoint_sha256'], panels=panel))
        print('FINAL', name, model.num_timesteps, compact(panel), flush=True)
        if name != 'best_pass':
            rows = []
            for seed in range(801, 817):
                row = dict(seed=seed, panels={s: sampled_evaluation(model, s, seed)
                           for s in ('validation', 'test')})
                rows.append(row)
                append(output/(name+'_sampled.jsonl'), row)
                print('SAMPLED', name, seed, compact(row['panels']), flush=True)
        if experiment.parameter_hash(model.policy) != before:
            raise RuntimeError('Evaluation changed policy parameters')
        model.get_env().close()


def run(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    runtime_sources = {str(p): sha(p) for p in sorted(Path('src/myo').glob('*.py'))}
    runtime_sources[str(Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute()
                        else Path(__file__))] = sha(__file__)
    if args.resume:
        if args.resume.name != 'last.zip':
            raise ValueError('Resume uses last.zip only; branching an older checkpoint needs a new run protocol')
        model, env, _ = experiment.load(args.resume, resume=True)
        state = model.full_batch_study
        if state['runner_sha256'] != sha(__file__) or state['sources'] != runtime_sources:
            raise ValueError('Resume source changes need a new protocol revision')
        if state['stop_reason'] is not None:
            raise ValueError('This study has already stopped; a new protocol is required')
        if state['variant'] != args.variant:
            raise ValueError('Resume cannot change the rollout variant')
        for name, step_key in (('best.zip', 'best_steps'), ('best_pass.zip', 'best_pass_steps')):
            metadata = args.resume.parent/(name+'.metadata.json')
            if metadata.exists():
                saved = json.loads(metadata.read_text())
                if saved['trained_steps'] != state[step_key] or saved['trained_steps'] > model.num_timesteps:
                    raise ValueError('Best artifact is newer than the resumed experiment state')
        for name in ('evaluations.jsonl', 'updates.jsonl', 'discriminator.jsonl'):
            source = args.resume.parent/name
            if source.exists() and any(json.loads(line)['steps'] > model.num_timesteps
                                       for line in source.read_text().splitlines()):
                raise ValueError('Experiment log contains future steps relative to resume checkpoint')
        started -= state['elapsed_s']
        for name in ('best.zip', 'best_pass.zip'):
            for suffix in ('', '.metadata.json'):
                source = args.resume.parent/(name+suffix)
                if source.exists():
                    shutil.copy2(source, args.output/(name+suffix))
        for name in ('evaluations.jsonl', 'updates.jsonl', 'discriminator.jsonl'):
            source = args.resume.parent/name
            if source.exists():
                shutil.copy2(source, args.output/name)
        state['events'].append(dict(kind='resume', parent=str(args.resume), steps=model.num_timesteps))
    else:
        predictor, _, identity = load_predictor(args.predictor)
        covered = args.variant == 'covered'
        model, env = experiment.fresh(predictor, identity, seed=0,
                         n_steps=5120 if covered else 1024, coverage=covered)
        state = dict(protocol='CALM-FULL-BATCH-01 v1.0', variant=args.variant,
                     runner_sha256=sha(__file__), sources=runtime_sources,
                     phase='discovery', phase_start=0, phase_anchor=None, stale=0,
                     confirmations=0, probe_improved=False, previous_pass={}, ever_pass={},
                     best_key=None, best_steps=None, best_pass_key=None, best_pass_steps=None,
                     last_m=None, events=[], d_updates=0, needs_d=True, recovery=None,
                     stop_reason=None, elapsed_s=0., history=[], bootstrap_done=False,
                     pending_evaluation='initial', pending_phase=None,
                     initial_policy_sha256=experiment.parameter_hash(model.policy),
                     initial_discriminator_sha256=experiment.parameter_hash(model.discriminator))
        model.full_batch_study = state
        set_phase(model, env, state, 'discovery')

    sources = args.output/'sources'
    sources.mkdir()
    for source in runtime_sources:
        destination = sources/source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    protocol_source = args.resume.parent/'sources/protocol.snapshot.md' if args.resume else DOCUMENT
    shutil.copy2(protocol_source, sources/'protocol.snapshot.md')
    bank_hashes = {}
    for split in ('train', 'validation', 'test'):
        # Inspect definitions only; no test execution or selection before training.
        items = [vars(skill) for skill in experiment.skills(split)]
        bank_hashes[split] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    write_json(args.output/'protocol.json', dict(protocol=state['protocol'], variant=state['variant'],
               protocol_sha256=sha(sources/'protocol.snapshot.md'), sources=runtime_sources,
               model_contract=experiment.contract(env, model.predictor_identity), banks=bank_hashes,
               phases=PHASES, evaluation_interval=EVALUATION_INTERVAL, motor_budget=None, d_budget=None,
               plateau_checks=6, significant_fraction=.02, minibatch=128, epochs=10,
               gamma=model.gamma, gae_lambda=model.gae_lambda, entropy=model.ent_coef,
               value_coefficient=model.vf_coef, kl_guard=model.target_kl,
               cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
               python=sys.version,
               versions={p: importlib.metadata.version(p) for p in
                         ('numpy', 'torch', 'mujoco', 'stable-baselines3')}))

    def persist(name='last.zip'):
        state['elapsed_s'] = time.monotonic()-started
        experiment.save(model, env, args.output/name)
        write_json(args.output/'summary.json', summary(model, state))

    def check(initial=False):
        panel = {s: experiment.evaluate(model, s) for s in ('train', 'validation')}
        if initial:
            state['last_m'] = state['phase_anchor'] = panel['validation']['position_rmse_m']
            changes = {}
            for split, result in panel.items():
                ids = [i for i, case in enumerate(result['cases']) if case['passed']]
                state['previous_pass'][split] = ids
                state['ever_pass'][split] = ids.copy()
            improved, stop, next_phase = False, None, None
        else:
            improved, changes, stop, next_phase = observe(state, panel, model.num_timesteps)
        key = [panel['validation']['failures'], panel['validation']['position_rmse_m']]
        pass_key = [-panel['validation']['passed'], *key]
        row = dict(steps=model.num_timesteps, phase=state['phase'], improved=improved,
                   stale=state['stale'], changes=changes, panels=panel)
        append(args.output/'evaluations.jsonl', row)
        state['history'].append({**row, 'panels': compact(panel)})
        if state['best_key'] is None or key < state['best_key']:
            state.update(best_key=key, best_steps=int(model.num_timesteps))
            save_best = True
        else:
            save_best = False
        if state['best_pass_key'] is None or pass_key < state['best_pass_key']:
            state.update(best_pass_key=pass_key, best_pass_steps=int(model.num_timesteps))
            save_best_pass = True
        else:
            save_best_pass = False
        print('EVAL', model.num_timesteps, state['phase'], 'stale', state['stale'], compact(panel), flush=True)
        if state['stop_reason'] is not None:
            # A failed D gate must not become a motor plateau/success or start a new phase.
            pass
        elif stop:
            state['stop_reason'] = stop
        elif next_phase:
            state['pending_phase'] = next_phase
        state['pending_evaluation'] = None
        if initial:
            state['bootstrap_done'] = True
        if save_best:
            persist('best.zip')
        if save_best_pass:
            persist('best_pass.zip')
        if state['pending_phase']:
            persist(state['phase']+'_end.zip')
        persist()

    persist('start.zip')
    while state['stop_reason'] is None:
        if state['pending_phase']:
            next_phase = state['pending_phase']
            state['pending_phase'] = None
            set_phase(model, env, state, next_phase)
            persist()
        if state['needs_d']:
            state['stop_reason'] = recover_discriminator(model, state, args.output, persist)
            if state['stop_reason']:
                check(initial=not state['bootstrap_done'])
                break
        if state['pending_evaluation']:
            initial = state['pending_evaluation'] == 'initial'
            if initial:
                state['ready_initial_policy_sha256'] = experiment.parameter_hash(model.policy)
                state['ready_initial_discriminator_sha256'] = experiment.parameter_hash(model.discriminator)
            check(initial=initial)
            if initial:
                persist('initial.zip')
            # Apply scheduled phase/D changes before collecting another block.
            continue
        model.learn(model.n_steps, reset_num_timesteps=False, callback=experiment.FullBatchCallback())
        if int(model.policy.value_net.count) != model.num_timesteps:
            raise RuntimeError('Value statistics no longer match all consumed transitions')
        state['needs_d'] = True
        if model.num_timesteps % EVALUATION_INTERVAL == 0:
            state['pending_evaluation'] = 'regular'
        append(args.output/'updates.jsonl', dict(steps=model.num_timesteps, phase=state['phase'],
               learning_rate=float(model.learning_rate), concentration=float(model.concentration),
               **model.last_audit))
        persist()
        print('PPO', model.num_timesteps, state['phase'], 'coverage',
              model.last_coverage['completed_skills'], 'accepted', model.last_audit['accepted_steps'], flush=True)
        persist()
    persist()
    model.get_env().close()
    finalize(args.output)
    state['final_evaluation_complete'] = True
    state['elapsed_s'] = time.monotonic()-started
    write_json(args.output/'summary.json', summary(model, state))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('covered', 'control'), required=True)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    run(parser.parse_args())
