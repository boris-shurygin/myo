"""Cumulative rehearsal for normalized CALM, preserving earlier reference skills."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo.calm_training_protocol import Progress, protocol_contract
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_value import load_value as load_parent_value
from myo.vertical_calm_rehearsal import (RehearsalEnv as ValueEnv, load_rehearsal as load_value,
    save_rehearsal as save_value, configure_rehearsal as configure_curriculum, transfer_rehearsal,
    rehearsal_contract)
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_gate import calibrated_metrics
from myo.vertical_calm_direction import direction_metrics
from myo.vertical_motion_ppo import parameter_hash
from train_calm_history import diagnostics
from train_calm_curriculum import stage_rank


def evaluate(model):
    result = diagnostics(model)
    old_stage = model.curriculum_stage
    previous = {}
    try:
        for stage in range(old_stage):
            model.curriculum_stage = stage
            previous[str(stage)] = diagnostics(model)
    finally:
        model.curriculum_stage = old_stage
    return result, previous


def passed_names(previous):
    return {stage:{split:[c['task']['name'] for c in r['cases'] if c['phase_free_passed']]
                   for split,r in results.items()} for stage,results in previous.items()}


def retention(previous, required):
    actual = passed_names(previous)
    return all(set(names) <= set(actual[stage][split]) for stage,results in required.items()
               for split,names in results.items())


def expand_exploration(model, env):
    # Change only between complete rollouts. The sampled action and likelihood
    # during the following PPO update use exactly the same distribution.
    model.exploration_settings = replace(model.exploration_settings, concentration_multiplier=81.)
    env.exploration = model.exploration_settings
    model.install_exploration()


def transfer_stage(model, old, stage):
    env = ValueEnv(model.coverage_settings, model.exploration_settings, stage, model.value_settings)
    env.restore(old.snapshot()); env.done = True
    configure_curriculum(model, stage)
    model.replay_history = np.empty((0,20), dtype=np.float32)
    model.replay_reference = np.empty((0,42), dtype=np.float32)
    model.pending_history = []; model.pending_reference = []
    model.set_env(env, force_reset=True); model.bind(env); old.close()
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, default=Path('runs/calm_value_protocol/stage1/before_exploration.zip'))
    parser.add_argument('--stage', type=int, choices=[0,1,2])
    parser.add_argument('--restart-simple', action='store_true', help='Restore the small stage with the existing weights')
    parser.add_argument('--max-steps', type=int, default=0, help='Optional explicit smoke cap; 0 means adaptive only')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.max_steps < 0 or args.max_steps%1024:
        parser.error('Smoke cap must contain complete 1024-step rollouts')
    torch.set_num_threads(1)
    parent_metadata = json.loads(Path(str(args.resume)+'.metadata.json').read_text())
    transferred = 'rehearsal_training' not in parent_metadata
    if transferred:
        model, old, parent = load_parent_value(args.resume, resume=True)
        required_previous = copy.deepcopy(model.value_protocol_progress['required_previous'])
        env = transfer_rehearsal(model, old)
        del model.value_protocol_progress
    else:
        model, env, parent = load_value(args.resume, resume=True)
        required_previous = None
    if not model.value_settings.normalized:
        parser.error('This protocol requires normalized value targets')
    saved = getattr(model, 'value_protocol_progress', None)
    changed_stage = False
    if args.restart_simple:
        if args.stage not in (None, 0):
            parser.error('Simple restart uses stage0')
        args.stage = 0
    if args.stage is not None and args.stage != model.curriculum_stage:
        advancing = args.stage == model.curriculum_stage+1 and saved and saved['stop_reason'] == 'stage_ready'
        if not advancing and not args.restart_simple:
            parser.error('Advance one stage only after the confirmed preceding gate')
        env = transfer_stage(model, env, args.stage); saved = None; changed_stage = True
        if advancing:
            model.learning_rate = float(model.learning_rate)/2
            model._setup_lr_schedule()
    contract = {**protocol_contract(), 'rehearsal':rehearsal_contract(model.curriculum_stage), 'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if saved and saved['protocol'] != contract:
        raise ValueError('Adaptive training protocol changed; explicit migration required')
    started = time.monotonic(); initial_steps = model.num_timesteps
    args.output.mkdir(parents=True)
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    initial, previous = evaluate(model)
    if saved:
        progress = Progress(**copy.deepcopy(saved['progress']))
        state = copy.deepcopy(saved)
        progress.observe(initial, initial=True, retained=retention(previous, state['required_previous']))
    else:
        progress = Progress()
        # Inherit historical high-water marks, not just the latest (possibly worse) score.
        source = args.resume.parent/'summary.json'
        if source.exists():
            history = json.loads(source.read_text())
            if history.get('trained_steps') != initial_steps or changed_stage or transferred:
                history = {}
            panels = [history['initial_validation']] if 'initial_validation' in history else []
            panels += [r['validation'] for r in history.get('history', []) if 'validation' in r]
            for i,panel in enumerate(panels):
                progress.observe(panel, initial=i==0)
        progress.observe(initial, initial=True)
        state = dict(protocol=contract, stage=model.curriculum_stage,
            stage_start_steps=initial_steps, phase='normal', phase_start_steps=initial_steps,
            exploration_used=False, required_previous=passed_names(previous), stop_reason=None)
    if required_previous is not None:
        state['required_previous'] = required_previous
    quality = calibrated_metrics(model); direction = direction_metrics(model)
    bootstrap = dict(passed=quality['passed'] and direction['passed'], updates=0)
    if not bootstrap['passed']:
        bootstrap = model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    best = stage_rank(initial) if retention(previous, state['required_previous']) else None
    summary = dict(status='running', parent=str(args.resume), parent_sha256=parent['checkpoint_sha256'],
        protocol=contract, stage=model.curriculum_stage, initial_steps=initial_steps,
        initial_validation=initial, initial_previous=previous, bootstrap=bootstrap,
        history=[], final_test_opened=False, cumulative_rehearsal=True, best_eligible=best is not None)

    def save(name):
        state['progress'] = progress.state()
        model.value_protocol_progress = copy.deepcopy(state)
        save_value(model, env, args.output/name)

    save('initial.zip'); save('best.zip')
    stop = None if bootstrap['passed'] else 'bootstrap_quality_failure'
    updates = 0
    print(dict(initial={k:(v['passed'],v['total']) for k,v in initial.items()},
               previous=passed_names(previous), progress=progress.state()), flush=True)
    while stop is None:
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            stop = 'discriminator_quality_failure'
        updates += 1
        assert fixed == parameter_hash(model.policy.mlp_extractor.predictor)
        row = dict(steps=model.num_timesteps, phase=state['phase'],
            concentration=model.exploration_settings.concentration_multiplier,
            learning_rate=float(model.learning_rate), ppo=model.last_audit, quality=model.last_quality)
        if updates%8 == 0 or stop or (args.max_steps and model.num_timesteps-initial_steps >= args.max_steps):
            result, previous = evaluate(model)
            retained = retention(previous, state['required_previous'])
            improved, ready = progress.observe(result, retained=retained)
            row.update(validation=result, previous=previous, retained=retained,
                       significant_progress=improved, progress=progress.state())
            candidate = stage_rank(result)
            if retained and (best is None or candidate > best):
                best = candidate; summary['best_eligible'] = True; save('best.zip')
            if not stop and progress.ready_streak >= 2:
                stop = 'stage_ready'; state['stop_reason'] = stop; save('ready.zip')
            age = model.num_timesteps-state['stage_start_steps']
            if not stop and state['phase'] == 'exploration_probe':
                if improved:
                    state['phase'] = 'expanded_exploration'; progress.stale = 0
                else:
                    stop = 'plateau_after_exploration_probe'
            if not stop and age >= 32768 and progress.stale >= 4:
                if state['exploration_used']:
                    stop = 'train_and_development_plateau'
                else:
                    save('before_exploration.zip')
                    expand_exploration(model, env)
                    state.update(phase='exploration_probe', phase_start_steps=model.num_timesteps,
                                 exploration_used=True)
                    progress.stale = 0
            print(dict(steps=model.num_timesteps, passed={k:v['passed'] for k,v in result.items()},
                rmse={k:v['mean_position_rmse_mm'] for k,v in result.items()},
                retained=retained, stale=progress.stale, phase=state['phase'], stop=stop), flush=True)
        if not stop and args.max_steps and model.num_timesteps-initial_steps >= args.max_steps:
            stop = 'explicit_smoke_budget'
        state['stop_reason'] = stop
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started,
                       progress=progress.state(), phase=state['phase'], stop_reason=stop)
        save('last.zip'); write_json(args.output/'summary.json', summary)
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps, predictor_unchanged=True,
                   best_selection_score=list(best) if best is not None else None, elapsed_s=time.monotonic()-started)
    state['stop_reason'] = stop
    save('last.zip'); write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    main()
