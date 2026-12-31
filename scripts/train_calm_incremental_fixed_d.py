"""CALM-INCREMENTAL-01 v1.3: motor curriculum with a fixed ten-reference discriminator bank."""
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

from myo import vertical_calm_incremental_fixed_d as experiment
from myo.body_predictor import load_predictor
from myo.train_vertical_ppo import write_json


DOCUMENT = Path('docs/calm-incremental-fixed-d-protocol.md')
PROTOCOL = 'CALM-INCREMENTAL-01 v1.3'
FIRST = experiment.FIRST_IDS
SECOND = experiment.SECOND_IDS
ALL = experiment.ALL_IDS
DISCRIMINATOR_IDS = experiment.DISCRIMINATOR_IDS
EVALUATION_INTERVAL = 8192
PHASES = {
    'discovery': (3e-4, 1., 32768),
    'consolidation': (3e-5, 81., 32768),
    'acquisition': (1.5e-5, 729., 32768),
    'refinement': (7.5e-6, 729., 32768),
    'probe': (7.5e-6, 81., 8192),
    'post_probe': (7.5e-6, 81., 32768),
}
MONITOR_FIELDS = ('phase', 'phase_start', 'phase_anchor', 'stale', 'confirmations',
                  'probe_improved', 'best_key', 'best_steps', 'best_pass_key',
                  'best_pass_steps', 'last_m', 'previous_pass', 'ever_pass')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


def reset_monitor(state):
    """The new bank has its own metric scale; lifetime accounting is untouched."""
    state.update(phase_anchor=None, stale=0, confirmations=0, probe_improved=False,
                 best_key=None, best_steps=None, best_pass_key=None, best_pass_steps=None,
                 last_m=None, previous_pass={}, ever_pass={})


def set_phase(model, env, state, phase, *, planned_restart=False):
    cap, concentration, _ = PHASES[phase]
    old_lr = float(model.learning_rate)
    model.learning_rate = cap if planned_restart else min(old_lr, cap)
    model._setup_lr_schedule()
    model.concentration = concentration
    model.install_exploration()
    env.phase = 'warm' if phase == 'discovery' else 'canonical'
    state.update(phase=phase, phase_start=int(model.num_timesteps), stale=0,
                 phase_anchor=state.get('last_m'), probe_improved=False,
                 needs_d=True, recovery=None)
    state['events'].append(dict(kind='phase', stage=state['stage'],
        steps=int(model.num_timesteps), phase=phase, old_learning_rate=old_lr,
        learning_rate=float(model.learning_rate), concentration=concentration,
        planned_learning_rate_restart=planned_restart))


def observe(state, panel, steps):
    """Continuous aggregate progress, with success required for every active skill."""
    expected = len(state['active_ids'])
    if any(p['total'] != expected for p in panel.values()):
        raise ValueError('A stage must be assessed on exactly its declared active bank')
    metric = float(panel['validation']['position_rmse_m'])
    anchor = state['phase_anchor']
    improved = anchor is None or metric <= anchor*.98
    state['last_m'] = metric
    if improved:
        state['phase_anchor'], state['stale'] = metric, 0
    else:
        state['stale'] += 1
    ready = all(p['passed'] == expected and p['failures'] == 0 for p in panel.values())
    state['confirmations'] = state['confirmations']+1 if ready else 0
    changes = record_passes(state, panel)
    if state['confirmations'] >= 2:
        return improved, changes, 'success', None
    phase = state['phase']
    if phase == 'probe':
        state['probe_improved'] |= improved
    next_phase = stop = None
    if steps-state['phase_start'] >= PHASES[phase][2]:
        if phase == 'discovery':
            next_phase = 'consolidation'
        elif phase == 'consolidation':
            next_phase = 'acquisition'
        elif phase == 'acquisition' and state['stale'] >= 4:
            next_phase = 'refinement'
        elif phase == 'refinement' and state['stale'] >= 4:
            next_phase = 'probe'
        elif phase == 'probe':
            if state['probe_improved']:
                next_phase = 'post_probe'
            else:
                stop = 'motor_plateau'
        elif phase == 'post_probe' and state['stale'] >= 4:
            stop = 'motor_plateau'
    return improved, changes, stop, next_phase


def record_passes(state, panel):
    changes = {}
    for split, result in panel.items():
        current = sorted(c['canonical_index'] for c in result['cases'] if c['passed'])
        previous = set(state['previous_pass'].get(split, []))
        changes[split] = dict(gained=sorted(set(current)-previous), lost=sorted(previous-set(current)))
        state['previous_pass'][split] = current
        state['ever_pass'][split] = sorted(set(state['ever_pass'].get(split, [])) | set(current))
    return changes


def subset_summary(result, indices):
    cases = [c for c in result['cases'] if c['canonical_index'] in indices]
    if not cases:
        return None
    return dict(total=len(cases), passed=sum(c['passed'] for c in cases),
                failures=sum(c['failed'] for c in cases),
                position_rmse_m=float(np.mean([c['position_rmse_m'] for c in cases])),
                velocity_rmse_m_s=float(np.mean([c['velocity_rmse_m_s'] for c in cases])),
                compatibility=float(np.mean([c['compatibility'] for c in cases])),
                families={family: dict(total=sum(c['skill']['family'] == family for c in cases),
                    passed=sum(c['passed'] for c in cases if c['skill']['family'] == family))
                    for family in ('hold', 'move', 'brake')})


def groups(panel):
    return {split: {name: subset_summary(result, ids)
                   for name, ids in (('old5', FIRST), ('new5', SECOND), ('all_active', ALL))}
            for split, result in panel.items()}


def compact(panel):
    return {split: {key: value for key, value in result.items() if key != 'cases'}
            for split, result in panel.items()}


@torch.no_grad()
def codes(model, ids):
    references = experiment.bank(active_ids=ids)['clips']
    tensor = torch.as_tensor(references, dtype=torch.float32, device=model.device)
    return model.policy.mlp_extractor.encoder(tensor).cpu().numpy()


def code_diagnostics(model, state):
    old = codes(model, FIRST)
    active = codes(model, state['active_ids'])
    distances = np.linalg.norm(active[:, None]-active[None, :], axis=-1)
    pairs = distances[np.triu_indices(len(active), 1)]
    delta = np.linalg.norm(old-np.asarray(state['code_baseline']['codes']), axis=-1)
    return dict(old_ids=list(FIRST), old_codes=old.tolist(),
                baseline_steps=state['code_baseline']['steps'],
                baseline_kind=state['code_baseline']['kind'],
                old_code_l2_delta=delta.tolist(), old_code_l2_mean=float(delta.mean()),
                old_code_l2_max=float(delta.max()), active_pairwise_min=float(pairs.min()),
                active_pairwise_median=float(np.median(pairs)))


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
        current, anchor = quality_record(result['after']), recovery['anchor']
        improved = False
        for key, threshold in (('score', .002), ('mean_score', .0005)):
            if current[key] >= anchor[key]+threshold:
                anchor[key], improved = current[key], True
        if current['loss'] <= anchor['loss']*.995:
            anchor['loss'], improved = current['loss'], True
        recovery['stale'] = 0 if improved else recovery['stale']+1
        append(output/'discriminator.jsonl', dict(stage=state['stage'],
            steps=model.num_timesteps, phase=state['phase'], total_d_updates=state['d_updates'],
            recovery=copy.deepcopy(recovery), **result))
        print('D_READY' if result['passed'] else 'D_RECOVERY', state['stage'], model.num_timesteps,
              recovery['updates'], 'score', round(current['score'], 4), flush=True)
        if result['passed']:
            state['needs_d'], state['recovery'] = False, None
            persist()
            return None
        if recovery['updates'] >= 32768 and recovery['stale'] >= 6:
            return 'discriminator_plateau'
        persist()


def stage_record(model, state):
    record = state['stages'][state['stage']]
    record.update({key: copy.deepcopy(state[key]) for key in MONITOR_FIELDS})
    record.update(through_steps=int(model.num_timesteps),
                  consumed_transitions=int(model.num_timesteps)-record['start_steps'],
                  consumed_d_updates=state['d_updates']-record['start_d_updates'])


def summary(model, state):
    return dict(status='complete' if state['stop_reason'] else 'running', **state,
                trained_steps=int(model.num_timesteps), learning_rate=float(model.learning_rate),
                concentration=float(model.concentration), value_count=int(model.policy.value_net.count),
                lr_backoffs=model.progress.get('lr_backoffs', []))


def enter_stage_b(model, env, state):
    if state['pending_stage'] != 'stage_b10' or state['stages']['stage_a5']['stop_reason'] != 'success':
        raise ValueError('Only confirmed five-skill success permits expansion')
    before = experiment.parameter_hash(model.policy)
    old_codes = codes(model, FIRST).tolist()
    experiment.configure_active(model, env, ALL)
    state.update(stage='stage_b10', active_ids=list(ALL), pending_stage=None,
                 pending_phase=None, pending_evaluation='initial',
                 code_baseline=dict(kind='confirmed_stage_a_success', steps=int(model.num_timesteps),
                                    codes=old_codes))
    reset_monitor(state)
    state['stages']['stage_b10'] = dict(active_ids=list(ALL), start_steps=int(model.num_timesteps),
        start_d_updates=state['d_updates'], stop_reason=None, initial_policy_sha256=before,
        parent_stage='stage_a5', parent_steps=int(model.num_timesteps))
    # Planned curriculum restart is the only allowed increase of the nominal LR.
    set_phase(model, env, state, 'consolidation', planned_restart=True)
    if experiment.parameter_hash(model.policy) != before:
        raise RuntimeError('Expanding the task bank changed policy weights')
    state['events'].append(dict(kind='expand_active_bank', stage=state['stage'],
        steps=int(model.num_timesteps), old_ids=list(FIRST), new_ids=list(ALL),
        policy_sha256=before, value_count=int(model.policy.value_net.count)))


def sampled_evaluation(model, split, seed):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    original = model.predict
    try:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model.predict = lambda obs, **kwargs: original(obs, deterministic=False)
        return experiment.evaluate(model, split)
    finally:
        model.predict = original
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])


def finalize(output):
    """Only after motor selection: independent tests; never feed them into progression."""
    state = json.loads((output/'summary.json').read_text())
    if state['stop_reason'] is None:
        raise ValueError('Final tests require a completed training line')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        for stage, record in state['stages'].items():
            if record['stop_reason'] is None:
                continue
            for name in ('best', 'best_pass', 'last'):
                path = output/stage/(name+'.zip')
                if not path.exists():
                    continue
                model, _, metadata = experiment.load(path)
                before = experiment.parameter_hash(model.policy)
                panel = {s: experiment.evaluate(model, s, samples=True)
                         for s in ('train', 'validation', 'test')}
                write_json(output/stage/(name+'_evaluation.json'), dict(stage=stage,
                    steps=model.num_timesteps, checkpoint_sha256=metadata['checkpoint_sha256'],
                    panels=panel, groups=groups(panel)))
                print('FINAL', stage, name, model.num_timesteps, compact(panel), flush=True)
                if len(record['active_ids']) == 10 and name != 'best_pass':
                    destination = output/stage/(name+'_sampled.jsonl')
                    destination.write_text('')
                    for seed in range(801, 817):
                        sampled = {s: sampled_evaluation(model, s, seed) for s in ('validation', 'test')}
                        append(destination, dict(seed=seed, panels=sampled, groups=groups(sampled)))
                        print('SAMPLED', stage, name, seed, compact(sampled), flush=True)
                if experiment.parameter_hash(model.policy) != before:
                    raise RuntimeError('Final evaluation changed policy parameters')
                model.get_env().close()
    finally:
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    state['final_evaluation_complete'] = True
    write_json(output/'summary.json', state)


def resume_artifacts(source, output, model, state):
    """Only the latest root checkpoint may continue; future selections cannot leak in."""
    if source.name != 'last.zip' or not (source.parent/'protocol.json').exists():
        raise ValueError('Resume uses the latest root last.zip, not a selected or stage checkpoint')
    for stage, record in state['stages'].items():
        folder = output/stage
        folder.mkdir(exist_ok=True)
        for name, key in (('best.zip', 'best_steps'), ('best_pass.zip', 'best_pass_steps')):
            origin = source.parent/stage/name
            metadata = Path(str(origin)+'.metadata.json')
            if record.get(key) is None:
                if origin.exists():
                    raise ValueError('Selection artifact is newer than the resumed stage')
                continue
            saved = json.loads(metadata.read_text())
            if (saved['trained_steps'] != record[key] or saved['trained_steps'] > model.num_timesteps
                    or sha(origin) != saved['checkpoint_sha256']):
                raise ValueError('Stage best artifact does not match the resumed monitor')
            shutil.copy2(origin, folder/name)
            shutil.copy2(metadata, Path(str(folder/name)+'.metadata.json'))
        for origin in (source.parent/stage).glob('*.zip'):
            if origin.name in ('best.zip', 'best_pass.zip'):
                continue
            metadata = Path(str(origin)+'.metadata.json')
            saved = json.loads(metadata.read_text())
            if saved['trained_steps'] <= model.num_timesteps:
                if sha(origin) != saved['checkpoint_sha256']:
                    raise ValueError('Stage archive checkpoint hash mismatch')
                shutil.copy2(origin, folder/origin.name)
                shutil.copy2(metadata, Path(str(folder/origin.name)+'.metadata.json'))
    for name in ('evaluations.jsonl', 'updates.jsonl', 'discriminator.jsonl'):
        origin = source.parent/name
        if origin.exists():
            rows = [json.loads(line) for line in origin.read_text().splitlines()]
            if any(row['steps'] > model.num_timesteps for row in rows):
                raise ValueError('Experiment log contains future steps relative to resume')
            # D fitting and evaluation do not advance motor time. A crash
            # between journal append and checkpoint save can otherwise leak
            # future entries with exactly the same motor-step number.
            if name == 'discriminator.jsonl' and any(
                    row['total_d_updates'] > state['d_updates'] for row in rows):
                raise ValueError('Discriminator log contains future updates relative to resume')
            if name == 'evaluations.jsonl' and len(rows) != len(state['history']):
                raise ValueError('Evaluation log does not match the resumed monitor history')
            shutil.copy2(origin, output/name)


def run(args):
    numerics = experiment.enable_numerics()
    torch.set_num_threads(1)
    if args.finalize_only:
        finalize(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    runtime_sources = {str(p): sha(p) for p in sorted(Path('src/myo').glob('*.py'))}
    runner_name = str(Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__))
    runtime_sources[runner_name] = sha(__file__)
    if args.resume:
        model, env, _ = experiment.load(args.resume, resume=True)
        state = model.incremental_study
        if state['runner_sha256'] != sha(__file__) or state['sources'] != runtime_sources:
            raise ValueError('Resume source changes need a new protocol revision')
        if state['numerics'] != numerics:
            raise ValueError('Resume CPU numerics differ from the checkpoint')
        if state['discriminator_ids'] != list(DISCRIMINATOR_IDS):
            raise ValueError('Resume discriminator bank differs from the fixed ten-reference protocol')
        if state['stop_reason'] is not None or state['variant'] != args.variant:
            raise ValueError('A stopped line or a different variant requires a new protocol')
        resume_artifacts(args.resume, args.output, model, state)
        started -= state['elapsed_s']
        state['events'].append(dict(kind='resume', parent=str(args.resume), steps=model.num_timesteps))
    else:
        predictor, _, identity = load_predictor(args.predictor)
        stage, ids = ('stage_a5', FIRST) if args.variant == 'incremental' else ('control10', ALL)
        model, env = experiment.fresh(predictor, identity, seed=0, active_ids=ids,
                                     n_steps=1024, n_epochs=10)
        state = dict(protocol=PROTOCOL, variant=args.variant, stage=stage, active_ids=list(ids),
            discriminator_ids=list(DISCRIMINATOR_IDS),
            runner_sha256=sha(__file__), sources=runtime_sources, numerics=numerics, events=[], d_updates=0,
            needs_d=True, recovery=None, stop_reason=None, elapsed_s=0., history=[],
            pending_evaluation='initial', pending_phase=None, pending_stage=None,
            initial_policy_sha256=experiment.parameter_hash(model.policy),
            initial_discriminator_sha256=experiment.parameter_hash(model.discriminator))
        model.incremental_study = state
        reset_monitor(state)
        state['code_baseline'] = dict(kind='fresh_initial', steps=0, codes=codes(model, FIRST).tolist())
        state['stages'] = {stage: dict(active_ids=list(ids), start_steps=0, start_d_updates=0,
                                     stop_reason=None, initial_policy_sha256=state['initial_policy_sha256'])}
        set_phase(model, env, state, 'discovery')

    sources = args.output/'sources'
    sources.mkdir()
    for source in runtime_sources:
        destination = sources/source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    protocol_source = args.resume.parent/'sources/protocol.snapshot.md' if args.resume else DOCUMENT
    shutil.copy2(protocol_source, sources/'protocol.snapshot.md')
    banks = {split: hashlib.sha256(json.dumps([vars(s) for s in experiment.skills(split)],
             sort_keys=True).encode()).hexdigest() for split in ('train', 'validation', 'test')}
    write_json(args.output/'protocol.json', dict(protocol=PROTOCOL, variant=args.variant,
        discriminator_ids=list(DISCRIMINATOR_IDS),
        protocol_sha256=sha(sources/'protocol.snapshot.md'), sources=runtime_sources, numerics=numerics,
        initial_model_contract=experiment.contract(env, model.predictor_identity), banks=banks,
        first_ids=FIRST, second_ids=SECOND, phases=PHASES, evaluation_interval=EVALUATION_INTERVAL,
        motor_budget=None, d_budget=None, plateau_checks=4, significant_fraction=.02,
        rollout=1024, minibatch=128, epochs=10, gamma=model.gamma, gae_lambda=model.gae_lambda,
        entropy=model.ent_coef, value_coefficient=model.vf_coef, kl_guard=model.target_kl,
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(), python=sys.version,
        versions={p: importlib.metadata.version(p) for p in ('numpy', 'torch', 'mujoco', 'stable-baselines3')}))

    def persist(name='last.zip'):
        state['elapsed_s'] = time.monotonic()-started
        stage_record(model, state)
        target = args.output/name
        target.parent.mkdir(exist_ok=True, parents=True)
        experiment.save(model, env, target)
        write_json(args.output/'summary.json', summary(model, state))

    def check(initial=False, forced_stop=None):
        panel = {s: experiment.evaluate(model, s) for s in ('train', 'validation')}
        if initial:
            state['last_m'] = state['phase_anchor'] = panel['validation']['position_rmse_m']
            changes = record_passes(state, panel)
            improved, stop, next_phase = False, None, None
        else:
            improved, changes, stop, next_phase = observe(state, panel, model.num_timesteps)
        if forced_stop:
            stop, next_phase = forced_stop, None
        key = [panel['validation']['failures'], panel['validation']['position_rmse_m']]
        pass_key = [-panel['validation']['passed'], *key]
        save_best = state['best_key'] is None or key < state['best_key']
        save_best_pass = state['best_pass_key'] is None or pass_key < state['best_pass_key']
        if save_best:
            state.update(best_key=key, best_steps=int(model.num_timesteps))
        if save_best_pass:
            state.update(best_pass_key=pass_key, best_pass_steps=int(model.num_timesteps))
        row = dict(stage=state['stage'], active_ids=state['active_ids'], steps=model.num_timesteps,
            stage_steps=model.num_timesteps-state['stages'][state['stage']]['start_steps'],
            phase=state['phase'], improved=improved, stale=state['stale'], changes=changes,
            panels=panel, groups=groups(panel), codes=code_diagnostics(model, state))
        append(args.output/'evaluations.jsonl', row)
        state['history'].append({**row, 'panels': compact(panel)})
        state['pending_evaluation'] = None
        if stop:
            record = state['stages'][state['stage']]
            record.update(stop_reason=stop, end_steps=int(model.num_timesteps), final_groups=groups(panel),
                          final_policy_sha256=experiment.parameter_hash(model.policy))
            if state['stage'] == 'stage_a5' and stop == 'success':
                # The actual confirming weights continue, even when another checkpoint has lower M.
                state['pending_stage'] = 'stage_b10'
                state['stage_a_retention_baseline'] = copy.deepcopy(panel)
            else:
                state['stop_reason'] = stop
        elif next_phase:
            state['pending_phase'] = next_phase
        print('EVAL', state['stage'], model.num_timesteps, state['phase'], 'stale', state['stale'],
              compact(panel), flush=True)
        folder = Path(state['stage'])
        if save_best:
            persist(folder/'best.zip')
        if save_best_pass:
            persist(folder/'best_pass.zip')
        if state['pending_phase']:
            persist(folder/(state['phase']+'_end.zip'))
        if initial:
            state['stages'][state['stage']]['ready_policy_sha256'] = experiment.parameter_hash(model.policy)
            state['stages'][state['stage']]['ready_discriminator_sha256'] = experiment.parameter_hash(model.discriminator)
            persist(folder/'initial.zip')
        if stop:
            persist(folder/'last.zip')
        persist()

    persist('start.zip')
    while state['stop_reason'] is None:
        if state['pending_stage']:
            enter_stage_b(model, env, state)
            persist()
        if state['pending_phase']:
            next_phase = state['pending_phase']
            state['pending_phase'] = None
            set_phase(model, env, state, next_phase)
            persist()
        if state['needs_d']:
            failure = recover_discriminator(model, state, args.output, persist)
            if failure:
                check(initial=state['pending_evaluation'] == 'initial', forced_stop=failure)
                break
        if state['pending_evaluation']:
            check(initial=state['pending_evaluation'] == 'initial')
            continue
        model.learn(model.n_steps, reset_num_timesteps=False, callback=experiment.IncrementalCallback())
        if int(model.policy.value_net.count) != model.num_timesteps:
            raise RuntimeError('Value statistics no longer match all consumed transitions')
        state['needs_d'] = True
        if model.num_timesteps % EVALUATION_INTERVAL == 0:
            state['pending_evaluation'] = 'regular'
        append(args.output/'updates.jsonl', dict(stage=state['stage'], steps=model.num_timesteps,
            phase=state['phase'], learning_rate=float(model.learning_rate),
            concentration=float(model.concentration), **model.last_audit))
        persist()
        print('PPO', state['stage'], model.num_timesteps, state['phase'],
              'accepted', model.last_audit['accepted_steps'], flush=True)
    persist()
    model.get_env().close()
    finalize(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('incremental', 'control'), required=True)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--finalize-only', action='store_true')
    run(parser.parse_args())
