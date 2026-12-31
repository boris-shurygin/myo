"""Train a fresh lower with recorded discovery, consolidation and expansion."""
import argparse
import copy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from train_calm_repertoire_ab import Settings, initialize, evaluate
from myo.body_predictor import load_predictor
from myo.calm_staged_protocol import PHASES, next_phase, new_progress
from myo.calm_training_protocol import Progress
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_direction import direction_metrics
from myo.vertical_calm_gate import calibrated_metrics
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_tempo import transfer_tempo, load_tempo, save_tempo
from myo.vertical_calm_value import load_value, save_value
from myo.vertical_motion_ppo import parameter_hash


def protocol():
    root = Path(__file__).parents[1]
    sources = ('scripts/train_calm_staged.py', 'scripts/train_calm_repertoire_ab.py',
               'scripts/train_calm_tempo_joint.py', 'scripts/evaluate_calm_lower_clips.py',
               'src/myo/calm_staged_protocol.py', 'src/myo/calm_training_protocol.py')
    return dict(schema='myo.calm_staged_protocol.v1', phases={k:asdict(v) for k,v in PHASES.items()},
                evaluate_every=8192, bootstrap_or_schedule_steps=32768, patience=4,
                success='same phase-free gate, all train/dev twice; original7 retained in fast9',
                d_recovery='one extra fit per incident, at most two incidents per phase; no PPO until QA passes',
                sources={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources})


def quality(model):
    return dict(global_metrics=calibrated_metrics(model), direction=direction_metrics(model))


def quality_passed(result):
    return result['global_metrics']['passed'] and result['direction']['passed']


def apply_phase(model, env, phase):
    config = PHASES[phase]
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    old_skills = len(env.bank['tasks'])
    with torch.no_grad():
        obs = torch.as_tensor(env.observation()[None], device=model.device)
        mean_before = model.policy.get_distribution(obs).distribution.mean.clone()
    if config.skills != old_skills:
        if old_skills != 7 or config.skills != 9:
            raise ValueError('Only cumulative7->9 expansion is permitted')
        env = transfer_tempo(model, env)
    # Do not undo an exact-KL learning-rate backoff at a later boundary.
    lr = min(float(model.learning_rate), config.learning_rate)
    model.learning_rate = lr; model._setup_lr_schedule()
    for group in model.policy.optimizer.param_groups:
        group['lr'] = lr
    model.exploration_settings = replace(model.exploration_settings,
                                         concentration_multiplier=config.concentration)
    env.exploration = model.exploration_settings; model.install_exploration()
    with torch.no_grad():
        torch.testing.assert_close(mean_before, model.policy.get_distribution(obs).distribution.mean,
                                   rtol=1e-6, atol=1e-8)
    if before != (parameter_hash(model.policy), parameter_hash(model.discriminator)):
        raise RuntimeError('Phase transfer changed learned weights')
    return env


def save(model, env, state, path):
    model.staged_training = copy.deepcopy(state)
    writer = save_value if PHASES[state['phase']].skills == 7 else save_tempo
    writer(model, env, path)
    p = Path(str(path)+'.metadata.json'); meta = json.loads(p.read_text())
    meta['staged_training'] = copy.deepcopy(state)
    meta['staged_runtime'] = dict(learning_rate=float(model.learning_rate),
        concentration=model.exploration_settings.concentration_multiplier)
    write_json(p, meta)


def load(path, *, resume=False):
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    state = meta['staged_training']
    if state['protocol'] != protocol():
        raise ValueError('Staged protocol/source changed; explicit migration required')
    loader = load_value if PHASES[state['phase']].skills == 7 else load_tempo
    model, env, meta = loader(path, resume=resume)
    if model.staged_training != state or meta['staged_runtime'] != dict(
            learning_rate=float(model.learning_rate),
            concentration=model.exploration_settings.concentration_multiplier):
        raise ValueError('Staged protocol/runtime identity mismatch')
    return model, env, copy.deepcopy(state)


def rank(result):
    # A new fast skill cannot displace a model preserving the original7.
    return (min(r['common_passed']/7 for r in result.values()),
            min(r['passed']/r['total'] for r in result.values()),
            sum(r['passed'] for r in result.values()),
            -result['validation']['mean_position_rmse_mm'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--max-steps', type=int, default=0, help='Optional additional smoke budget;0=adaptive')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.max_steps < 0 or args.max_steps % 1024:
        parser.error('Use complete1024-transition rollouts')
    args.output.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
    started = time.monotonic()
    if args.resume:
        model, env, state = load(args.resume, resume=True)
        if state.get('stop_reason') not in (None, 'explicit_step_cap'):
            raise ValueError('A completed/failed run requires an explicit new experiment')
    else:
        predictor, _, identity = load_predictor(args.predictor)
        model, env = initialize(predictor, identity, Settings(7, seed=args.seed, learning_rate=3e-4))
        del model.repertoire_comparison  # Construction helper, not this run's protocol identity.
        state = dict(protocol=protocol(), seed=args.seed, phase='discover', phase_start=0,
                     progress=Progress().state(), events=[], d_recoveries=0,
                     best_key=None, best_steps=None, best_skills=7, stop_reason=None)
    if state.get('pending_phase'):
        raise ValueError('Pre-boundary diagnostic snapshot: resume the following phase initial/last instead')
    state['stop_reason'] = None
    initial_steps = model.num_timesteps
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    progress = Progress(**state['progress'])
    history = []; recoveries = []

    def checkpoint(name):
        state['progress'] = progress.state()
        save(model, env, state, args.output/name)

    def fit_checked(minimum=32):
        fitted = model.fit_discriminator(minimum_updates=minimum)
        if not fitted['passed'] and state['d_recoveries'] < 2:
            state['d_recoveries'] += 1
            checkpoint(f'd_failure_{model.num_timesteps}_{state["d_recoveries"]}.zip')
            policy_before = parameter_hash(model.policy)
            again = model.fit_discriminator(minimum_updates=32)
            assert parameter_hash(model.policy) == policy_before
            recoveries.append(dict(steps=model.num_timesteps, phase=state['phase'],
                                   failed=fitted, recovery=again))
            fitted = again
        model.last_quality = fitted
        return fitted

    existing = quality(model)
    bootstrap = dict(passed=True, updates=0, after=existing) if quality_passed(existing) else fit_checked(512)
    initial = evaluate(model, PHASES[state['phase']].skills)
    progress.observe(initial, initial=True)
    if state['best_key'] is not None and args.resume:
        source = args.resume if state['best_steps'] == initial_steps else args.resume.parent/'best.zip'
        for suffix in ('', '.metadata.json'):
            shutil.copyfile(str(source)+suffix, str(args.output/'best.zip')+suffix)
    elif bootstrap['passed']:
        state.update(best_key=list(rank(initial)), best_steps=model.num_timesteps)
        checkpoint('best.zip')
    checkpoint('initial.zip')
    summary = dict(status='running', protocol=protocol(), initial_steps=initial_steps,
                   initialization='fresh E/actor/critic/D; pretrained frozen physical encoder; normalized value',
                   seed=state['seed'], initial_validation=initial, bootstrap=bootstrap,
                   history=history, d_recoveries=recoveries, final_test_opened=False)
    stop = None if bootstrap['passed'] else 'bootstrap_quality_failure'
    write_json(args.output/'summary.json', summary)
    print('initial', state['phase'], {s:r['passed'] for s,r in initial.items()}, 'D', bootstrap['passed'], flush=True)
    while stop is None:
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            if state['d_recoveries'] < 2:
                state['d_recoveries'] += 1
                checkpoint(f'd_failure_{model.num_timesteps}_{state["d_recoveries"]}.zip')
                failed = model.last_quality
                recovered = model.fit_discriminator(minimum_updates=32)
                recoveries.append(dict(steps=model.num_timesteps, phase=state['phase'],
                                       failed=failed, recovery=recovered))
                model.last_quality = recovered
            if not model.last_quality['passed']:
                stop = 'discriminator_quality_failure'
        assert fixed == parameter_hash(model.policy.mlp_extractor.predictor)
        row = dict(steps=model.num_timesteps, phase=state['phase'],
                   learning_rate=float(model.learning_rate),
                   concentration=model.exploration_settings.concentration_multiplier,
                   ppo=model.last_audit, quality=model.last_quality)
        capped = args.max_steps and model.num_timesteps-initial_steps >= args.max_steps
        if model.num_timesteps % 8192 == 0 or stop or capped:
            result = evaluate(model, PHASES[state['phase']].skills)
            improved, _ = progress.observe(result)
            row['validation'] = result
            if not stop and (state['best_key'] is None or rank(result) > tuple(state['best_key'])):
                state.update(best_key=list(rank(result)), best_steps=model.num_timesteps,
                             best_skills=PHASES[state['phase']].skills)
                checkpoint('best.zip')
            decision = None if stop else next_phase(state['phase'], model.num_timesteps-state['phase_start'], progress, improved)
            print('steps', model.num_timesteps, state['phase'],
                  {s:(r['common_passed'],r['fast_passed'],round(r['common_rmse_mm'],2)) for s,r in result.items()},
                  'stale', progress.stale, 'next', decision, 'stop', stop, flush=True)
            if decision in PHASES:
                old = state['phase']; changed_bank = PHASES[old].skills != PHASES[decision].skills
                state['pending_phase'] = decision
                checkpoint(f'{old}_end_{model.num_timesteps}.zip')
                env = apply_phase(model, env, decision)
                state['events'].append(dict(steps=model.num_timesteps, previous=old, phase=decision,
                    reason='ready_twice' if changed_bank else 'schedule_or_measured_plateau',
                    learning_rate=float(model.learning_rate), concentration=PHASES[decision].concentration))
                state.update(phase=decision, phase_start=model.num_timesteps, d_recoveries=0)
                state.pop('pending_phase')
                progress = new_progress(progress, changed_bank=changed_bank)
                if changed_bank:
                    state.update(best_key=None, best_steps=None, best_skills=9)
                    bootstrap_new = fit_checked(512)
                    result_new = evaluate(model, 9); progress.observe(result_new, initial=True)
                    row['expansion'] = dict(bootstrap=bootstrap_new, initial_validation=result_new)
                    if bootstrap_new['passed']:
                        state.update(best_key=list(rank(result_new)), best_steps=model.num_timesteps)
                        checkpoint('best.zip')
                    else:
                        stop = 'expansion_quality_failure'
                checkpoint(f'{decision}_initial.zip')
            elif decision:
                stop = decision
                if decision == 'ready_twice':
                    state['stop_reason'] = stop
                    checkpoint('ready.zip')
        if capped and stop is None:
            stop = 'explicit_step_cap'
        history.append(row)
        state['stop_reason'] = stop
        state['progress'] = progress.state()
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started,
                       state=copy.deepcopy(state), progress=progress.state())
        checkpoint('last.zip'); write_json(args.output/'summary.json', summary)
    state['stop_reason'] = stop
    state['progress'] = progress.state()
    summary.update(status='complete', trained_steps=model.num_timesteps, stop_reason=stop,
                   state=copy.deepcopy(state), progress=progress.state(),
                   elapsed_s=time.monotonic()-started, predictor_unchanged=True)
    checkpoint('last.zip'); write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    main()
