"""Run ACC-LS01: only the discriminator regression objective changes."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_least_squares as experiment
from myo.acceleration_fraction_recovery import RecoveryMonitor
from myo.body_predictor import load_predictor
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash
from scripts.train_acceleration_native_single import Capture, fit_discriminator, compact
from scripts.train_acceleration_protocol import physical_controls


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic(); protocol = experiment.PROTOCOL
    if args.resume:
        model, env, _ = experiment.load(args.resume, resume=True)
        study = model.study
        if study['stop_reason'] is not None:
            raise ValueError('Completed study requires an explicit new protocol to continue')
        monitor = experiment.Monitor(**study['monitor'])
        recovery = RecoveryMonitor(**study['recovery'])
        started -= study['elapsed_s']
        prior = Path(study['best_checkpoint'])
        shutil.copy2(prior, args.output/'best.zip')
        shutil.copy2(Path(str(prior)+'.metadata.json'), args.output/'best.zip.metadata.json')
        study['events'].append(dict(kind='resume', steps=model.num_timesteps, parent=str(args.resume)))
        experiment.finish_pending_phase(model)
    else:
        predictor, _, identity = load_predictor(args.predictor)
        env = experiment.native.AccelerationEnv('discriminator')
        model = experiment.make_model(env, predictor, identity)
        initial = experiment.native.evaluate(model)
        monitor = experiment.Monitor(anchor=initial['mean_profile_mse'])
        recovery = RecoveryMonitor(minimum_updates=protocol['recovery_minimum'], patience=protocol['recovery_patience'])
        historical = json.loads((args.baseline/'start.zip.metadata.json').read_text())
        initial_hashes = dict(policy_sha256=parameter_hash(model.policy),
                              discriminator_sha256=parameter_hash(model.discriminator))
        if any(initial_hashes[key] != historical[key] for key in initial_hashes):
            raise ValueError('Fresh initialization differs from paired ACC-B01 control')
        current = experiment.baseline.contract(env, identity)
        if json.loads(json.dumps(current)) != historical['contract']:
            raise ValueError('Baseline sources, task or frozen predictor changed')
        study = dict(run_id=protocol['run_id'], protocol=protocol, status='running', stop_reason=None,
            best_key=[initial['failures'], initial['mean_profile_mse']], best_steps=0,
            total_d_updates=0, trained_steps=0, elapsed_s=0., history=[], events=[],
            controls_completed=False, witness_used_as_actions_for_training=False,
            cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS,0),
            torch_threads=1, initialization=dict(**initial_hashes, predictor_identity=identity),
            matched_control=dict(path=str(args.baseline), initial_hashes_equal=True,
                original_contract_equal=True, checkpoint_sha256=historical['checkpoint_sha256']))
        model.study = study
        write_json(args.output/'initial_evaluation.json', initial)
    study['best_checkpoint'] = str((args.output/'best.zip').resolve())
    verified = experiment.verify_training_configuration(model)
    sources = args.output/'sources'; sources.mkdir()
    contract = experiment.contract(env, model.predictor_identity)
    for name in contract['source_hashes']:
        source = Path(experiment.__file__).parent/name
        if not source.exists(): source = Path(__file__).parent/name
        shutil.copy2(source, sources/name)
    write_json(sources/'manifest.json', contract['source_hashes'])
    documents = {}
    for name in ('training-protocol.md', 'acceleration-protocol-review.md', 'acceleration-least-squares.md'):
        source = Path('docs')/name
        shutil.copy2(source, sources/name)
        documents[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(args.output/'protocol.json', dict(training=protocol, contract=contract, documents=documents,
                                               verified_trainer=verified))
    write_json(args.output/'environment.json', dict(python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, cpu=sorted(os.sched_getaffinity(0)),
        nice=os.getpriority(os.PRIO_PROCESS,0), threads=torch.get_num_threads()))

    def persist(filename='last.zip'):
        study.update(monitor=asdict(monitor), recovery=asdict(recovery),
                     trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
        experiment.save(model, env, args.output/filename)
        write_json(args.output/'summary.json', study)

    if not args.resume: persist('best.zip')
    persist('start.zip'); persist()
    while study['stop_reason'] is None:
        remaining_d = min(protocol['discriminator_budget']-study['total_d_updates'],
                          protocol['recovery_budget']-recovery.updates)
        if remaining_d <= 0:
            study['stop_reason'] = 'discriminator_budget'; break
        fit = fit_discriminator(model, min(protocol['discriminator_fit_budget'], remaining_d))
        study['total_d_updates'] += fit['updates']
        with (args.output/'discriminator.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps, **fit))+'\n')
        if not fit['quality']['passed']:
            if recovery.observe([fit]): study['stop_reason'] = 'discriminator_plateau'
            if (recovery.updates >= protocol['recovery_budget']
                or study['total_d_updates'] >= protocol['discriminator_budget']):
                study['stop_reason'] = 'discriminator_budget'
            persist(); continue
        recovery = RecoveryMonitor(minimum_updates=protocol['recovery_minimum'], patience=protocol['recovery_patience'])
        if not study['controls_completed']:
            before = parameter_hash(model.policy)
            write_json(args.output/'physical_controls.json', physical_controls(model, args.preview_control))
            assert before == parameter_hash(model.policy)
            study['controls_completed'] = True
            persist('ready.zip')
        old_backoffs = len(study.get('lr_backoffs', []))
        model.bind(env)
        model.learn(protocol['rollout'], reset_num_timesteps=False, callback=Capture())
        if len(study.get('lr_backoffs', [])) > old_backoffs:
            study['events'].append(dict(kind='kl_backoff', **study['lr_backoffs'][-1]))
        with (args.output/'updates.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps, phase=monitor.phase,
                learning_rate=float(model.learning_rate), concentration=model.concentration, **model.last_audit))+'\n')
        if model.num_timesteps % protocol['evaluation_interval'] == 0:
            panel = experiment.native.evaluate(model)
            key = [panel['failures'], panel['mean_profile_mse']]
            if not np.isfinite(key[1]):
                study['stop_reason'] = 'numerical_failure'; break
            old_phase = monitor.phase
            reason = monitor.observe(model.num_timesteps, panel)
            row = dict(asdict(monitor), steps=model.num_timesteps, learning_rate=float(model.learning_rate),
                concentration=model.concentration, **compact(panel))
            row['evaluated_phase'] = old_phase
            study['history'].append(row)
            write_json(args.output/f'evaluation_{model.num_timesteps:07d}.json', panel)
            study['pending_phase'] = monitor.phase if old_phase != monitor.phase else None
            if key < study['best_key']:
                study.update(best_key=key, best_steps=model.num_timesteps)
                persist('best.zip')
            print('EVAL', model.num_timesteps, old_phase, 'MSE', round(key[1],5),
                'active', round(panel['mean_active_nrmse'],4), 'gain', round(panel['mean_gain'],4),
                'stale', monitor.stale, 'D', study['total_d_updates'], flush=True)
            if old_phase != monitor.phase:
                persist(old_phase+'_end.zip')
                experiment.finish_pending_phase(model)
                print('PHASE', monitor.phase, 'LR', model.learning_rate, 'K', model.concentration, flush=True)
            study['stop_reason'] = reason
        if study['stop_reason'] is None and model.num_timesteps >= protocol['motor_budget']:
            study['stop_reason'] = 'motor_budget'
        persist()
    study['status'] = 'evaluating'; persist()
    for label, filename in (('selected','best.zip'), ('last','last.zip')):
        candidate, _, _ = experiment.load(args.output/filename)
        write_json(args.output/f'{label}_evaluation.json', experiment.native.evaluate(candidate))
        write_json(args.output/f'{label}_sampled_evaluation.json', experiment.native.evaluate(candidate,
            deterministic=False, seeds=tuple(protocol['sampled_seeds'])))
        write_json(args.output/f'{label}_witness_evaluation.json', experiment.native.evaluate(candidate, teacher=True))
        if label == 'last':
            write_json(args.output/'last_physical_controls.json', physical_controls(candidate, args.preview_control))
        candidate.get_env().close()
    study['status'] = 'complete'; persist()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--baseline', type=Path, default=Path('runs/acceleration_protocol_baseline/ACC-B01'))
    parser.add_argument('--preview-control', type=Path,
                        default=Path('runs/acceleration_native_single/preview_direct_seed0/best.zip'))
    run(parser.parse_args())
