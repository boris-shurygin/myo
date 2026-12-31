"""Add two fast adversarial skills while retaining the original seven references."""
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

from evaluate_calm_lower_clips import evaluate_clips
from myo.calm_training_protocol import Progress
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback, CLIP_TIMES, SCALES, features
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_tempo import TempoEnv, tempo_bank, tempo_contract, transfer_tempo, load_tempo, save_tempo
from myo.vertical_calm_value import load_value
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def evaluate(model):
    rng = torch.get_rng_state()
    mode = model.policy.training
    original = model.get_env().envs[0].unwrapped
    results = {}
    try:
        for split in ('train', 'validation'):
            old, _ = evaluate_clips(model, split)
            cases = [{**c, 'passed': c['phase_free_passed'], 'fast': False} for c in old['cases']]
            env = TempoEnv(model.coverage_settings, model.exploration_settings, 0, model.value_settings)
            model.bind(env)
            try:
                for task in tempo_bank(0, split)['tasks'][7:]:
                    env.reset(seed=81000); env.motion = task
                    env.physical.reset(task.start_m); env.previous = env.physical.excitation.copy()
                    env.history[:] = np.array([env.physical.position, env.physical.velocity])/SCALES
                    env.condition = features(task, CLIP_TIMES); env.next_switch = 100000
                    rows = []; obs = env.observation()
                    while not env.done:
                        action, _ = model.predict(obs, deterministic=True)
                        obs, _, failed, _, _ = env.step(action)
                        q, v = task.reference(env.physical.time)
                        rows.append([env.physical.time, env.physical.position, env.physical.velocity, q, v])
                    a = np.asarray(rows); sign = np.sign(task.end_m-task.start_m)
                    reached = sign*(a[:, 1]-task.end_m) >= -.1*abs(task.end_m-task.start_m)
                    t90 = float(a[reached, 0][0]) if reached.any() else None
                    peak = float(np.max(sign*a[:, 2]))
                    required_peak = 1.875*abs(task.end_m-task.start_m)/task.duration_s
                    overshoot = float(max(0., np.max(sign*(a[:, 1]-task.end_m))))
                    late = a[:, 0] >= 1.4
                    endpoint = (abs(a[:, 1]-task.end_m) <= .002) & (abs(a[:, 2]) <= .01)
                    fraction = float(endpoint[late].mean())
                    passed = bool(not failed and t90 is not None and t90 <= 1.25*task.duration_s
                                  and peak >= .7*required_peak and overshoot <= .002 and fraction >= .9)
                    cases.append(dict(task=asdict(task), fast=True, passed=passed, failed=bool(failed),
                        moving_clip=True, first_90_percent_s=t90, peak_directional_speed_m_s=peak,
                        overshoot_m=overshoot, late_endpoint_fraction=fraction,
                        position_rmse_mm=float(np.sqrt(np.mean((a[:, 1]-a[:, 3])**2))*1000), samples=a.tolist()))
            finally:
                env.close(); model.bind(original)
            results[split] = dict(passed=sum(c['passed'] for c in cases), total=len(cases),
                moving_passed=sum(c['passed'] for c in cases if c['moving_clip']),
                failures=sum(c['failed'] for c in cases), retained_passed=sum(c['passed'] for c in cases[:7]),
                fast_passed=sum(c['passed'] for c in cases[7:]),
                mean_position_rmse_mm=float(np.mean([c['position_rmse_mm'] for c in cases])), cases=cases)
    finally:
        model.bind(original); torch.set_rng_state(rng); model.policy.set_training_mode(mode)
    return results


def rank(result):
    # Preserve mastered old skills before selecting faster new ones.
    return (min(r['retained_passed'] for r in result.values()),
            min(r['fast_passed'] for r in result.values()),
            sum(r['passed'] for r in result.values()),
            -result['validation']['mean_position_rmse_mm'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume', type=Path, default=Path('runs/calm_value_protocol/stage0/ready.zip'))
    p.add_argument('--max-steps', type=int, default=65536)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.max_steps <= 0 or args.max_steps % 8192:
        p.error('Use complete8192-step evaluation blocks')
    args.output.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
    metadata = json.loads(Path(str(args.resume)+'.metadata.json').read_text())
    continued = 'tempo_training' in metadata
    loader = load_tempo if continued else load_value
    model, env, parent = loader(args.resume, resume=True)
    if not continued:
        if model.curriculum_stage != 0 or not model.value_settings.normalized:
            raise ValueError('Original mastered normalized stage0 lower required')
        env = transfer_tempo(model, env)
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    saved = getattr(model, 'tempo_progress', None)
    if saved and saved['runner_sha256'] != runner:
        raise ValueError('Explicit tempo-runner migration required')
    progress = Progress(**copy.deepcopy(saved['progress'])) if saved else Progress()
    state = copy.deepcopy(saved) if saved else dict(runner_sha256=runner, phase='normal',
        exploration_used=False, stage_start_steps=model.num_timesteps)
    started = time.monotonic(); initial_steps = model.num_timesteps
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    bootstrap = model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    initial = evaluate(model); progress.observe(initial, initial=True)
    if 'best_key' not in state:
        state.update(best_key=list(rank(initial)), best_steps=model.num_timesteps)
    best = tuple(state['best_key'])
    summary = dict(status='running', parent_sha256=parent['checkpoint_sha256'], initial_steps=initial_steps,
        tempo=tempo_contract(0), bootstrap=bootstrap, initial_validation=initial, history=[], final_test_opened=False,
        learning_rate=float(model.learning_rate), gamma=model.gamma, gae_lambda=model.gae_lambda,
        rollout_steps=model.n_steps, concentration=model.exploration_settings.concentration_multiplier,
        runner_sha256=runner,
        fast_gate=dict(first90_duration_factor=1.25, minimum_reference_peak_fraction=.7,
                       maximum_overshoot_m=.002, late_after_s=1.4, late_position_m=.002,
                       late_velocity_m_s=.01, late_fraction=.9),
        old_gate='unchanged canonical phase-free7; reported separately from new tempo gates')

    def save(name):
        state['progress'] = progress.state(); model.tempo_progress = copy.deepcopy(state)
        save_tempo(model, env, args.output/name)

    save('initial.zip')
    if continued and saved:
        source = args.resume if state['best_steps'] == initial_steps else args.resume.parent/'best.zip'
        identity = json.loads(Path(str(source)+'.metadata.json').read_text())
        if (identity['trained_steps'] != state['best_steps']
                or identity['checkpoint_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()
                or identity['tempo_training'] != tempo_contract(0)):
            raise ValueError('Historical tempo best identity mismatch')
        for suffix in ('', '.metadata.json'):
            shutil.copyfile(str(source)+suffix, str(args.output/'best.zip')+suffix)
    else:
        save('best.zip')
    stop = None if bootstrap['passed'] else 'bootstrap_quality_failure'
    write_json(args.output/'summary.json', summary)
    print('bootstrap', bootstrap['passed'], 'initial', {s:(r['retained_passed'],r['fast_passed']) for s,r in initial.items()}, flush=True)
    blocks = 0
    while stop is None and model.num_timesteps-initial_steps < args.max_steps:
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            stop = 'discriminator_quality_failure'
        blocks += 1
        assert fixed == parameter_hash(model.policy.mlp_extractor.predictor)
        row = dict(steps=model.num_timesteps, ppo=model.last_audit, quality=model.last_quality, phase=state['phase'])
        if blocks % 8 == 0 or stop:
            result = evaluate(model); improved, _ = progress.observe(result)
            row['validation'] = result
            if rank(result) > best:
                best = rank(result)
                state.update(best_key=list(best), best_steps=model.num_timesteps)
                save('best.zip')
            if progress.ready_streak >= 2 and not stop:
                stop = 'ready_twice'; save('ready.zip')
            if not stop and state['phase'] == 'exploration_probe':
                if not improved:
                    stop = 'plateau_after_exploration_probe'
                else:
                    state['phase'] = 'expanded_exploration'; progress.stale = 0
            if not stop and model.num_timesteps-state['stage_start_steps'] >= 32768 and progress.stale >= 4:
                if state['exploration_used']:
                    stop = 'train_development_plateau'
                else:
                    model.exploration_settings = replace(model.exploration_settings, concentration_multiplier=81.)
                    env.exploration = model.exploration_settings; model.install_exploration()
                    state.update(phase='exploration_probe', exploration_used=True); progress.stale = 0
            print('steps',model.num_timesteps,{s:(r['retained_passed'],r['fast_passed']) for s,r in result.items()},
                  'stale',progress.stale,'phase',state['phase'],'stop',stop,flush=True)
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
        save('last.zip'); write_json(args.output/'summary.json',summary)
    summary.update(status='complete',stop_reason=stop or 'step_cap',trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started,predictor_unchanged=True,progress=progress.state())
    save('last.zip'); write_json(args.output/'summary.json',summary); model.get_env().close()


if __name__ == '__main__':
    main()
