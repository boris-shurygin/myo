"""Frozen-D diagnostic: fixed clock versus full affine time alignment."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_least_squares as experiment
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash
from myo.vertical_muscles import VerticalConfig, VerticalMuscles

native = experiment.native
DT, PRE, DURATION = native.DT, native.PRE_ROLL_S, native.DURATION_S
LAGS = tuple(np.arange(7) * DT)
TEMPOS = (1., 1.25, 1.5, 2.)
REWARD_ATOL = 1e-6
END_S = PRE + max(LAGS) + max(TEMPOS)*DURATION
PROTOCOL_PATH = Path('docs/acceleration-time-alignment-audit.md')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval_values(velocity, lag=0., tempo=1.):
    """All 25 reference intervals plus two preceding history intervals."""
    canonical = PRE + np.arange(-2, 26)*DT
    actual = PRE + lag + tempo*(canonical-PRE)
    return np.diff(velocity(actual))/(tempo*DT)


def histories(accelerations):
    starts = PRE + np.arange(25)*DT
    phase = (starts[:, None]+np.arange(-2, 1)*DT-PRE)/DURATION
    acceleration = np.lib.stride_tricks.sliding_window_view(accelerations, 3)
    return np.concatenate((acceleration/native.ACC_SCALE, phase,
        np.full_like(phase, 1/DURATION), np.ones_like(phase)), axis=-1).astype(np.float32)


def errors(accelerations, target):
    difference = accelerations-target
    discount = .99**np.arange(25)
    window = np.lib.stride_tricks.sliding_window_view((difference/native.ACC_SCALE)**2, 3).mean(-1)
    return dict(profile_mse=float(np.mean(difference[2:]**2)/np.mean(target[2:]**2)),
                window_mse=float(discount@window/discount.sum()))


def alignment(velocity, target):
    # One global alignment, all reference intervals, no reward-based selection.
    candidates = []
    for tempo in TEMPOS:
        for lag in LAGS:
            acceleration = interval_values(velocity, lag, tempo)
            candidates.append(dict(lag_s=float(lag), tempo=tempo, **errors(acceleration, target)))
    minimum = min(x['window_mse'] for x in candidates)
    selected = min((x for x in candidates if x['window_mse'] <= minimum+1e-10),
                   key=lambda x: (x['tempo'], x['lag_s']))
    return selected, candidates


@torch.no_grad()
def score(model, acceleration, target):
    h = torch.tensor(histories(acceleration))
    refs = torch.tensor(np.repeat(native.skills()[0].features()[None], len(h), axis=0))
    z = model.policy.mlp_extractor.encoder(refs)
    scores = model.discriminator(h, z).numpy().astype(float)
    rewards = (2*F.softplus(torch.tensor(scores, dtype=torch.float32)/20)).clamp(max=20).numpy().astype(float)
    return dict(**errors(acceleration, target), d_return=float((.99**np.arange(5, 30))@rewards),
                acceleration_m_s2=acceleration.tolist(), d_scores=scores.tolist(), rewards=rewards.tolist())


def physical_record(name, commands):
    physical = VerticalMuscles(VerticalConfig(variant=4))
    physical.reset()
    times, velocities, rows = [0.], [physical.velocity], []
    for command in commands:
        physical.step(command)
        times.append(physical.time)
        velocities.append(physical.velocity)
        rows.append(dict(time_s=physical.time, state=physical.state().tolist(), command=command.tolist()))
    return dict(name=name, family='physical', times_s=times, velocities_m_s=velocities, samples=rows,
                physical_contract=physical.contract())


def physical_panel(root):
    witness = native.witness()
    base, signal = witness['baseline'], witness['commands']-witness['baseline']
    count = round(END_S/DT)
    times = np.arange(count)*DT
    records = []
    for name, lag, tempo in [('exact', 0., 1.), *[(f'delay{ms}ms', ms/1000, 1.) for ms in (40, 80, 120)],
                             *[(f'command_stretch{k:g}', 0., k) for k in TEMPOS[1:]]]:
        source_time = PRE+(times-PRE-lag)/tempo
        index = np.floor(source_time/DT+1e-8).astype(int)
        valid = (index >= 0) & (index < len(signal))
        commands = np.tile(base, (count, 1))
        commands[valid] += signal[index[valid]]
        record = physical_record(name, commands)
        record.update(command_lag_s=lag, command_tempo=tempo)
        records.append(record)
    records.append(physical_record('equilibrium', np.tile(base, (count, 1))))
    paths = []
    for name, file_name in [('best_mean', 'selected_evaluation.json'), ('last_mean', 'last_evaluation.json')]:
        path = root/file_name
        saved = np.array(json.loads(path.read_text())['cases'][0]['samples'])
        commands = np.tile(base, (count, 1))
        commands[:len(saved)] = saved[:, 5:7]
        record = physical_record(name, commands)
        actual = np.array(record['velocities_m_s'][1:len(saved)+1])
        record['archived_velocity_replay_error'] = float(abs(actual-saved[:, 2]).max())
        assert record['archived_velocity_replay_error'] < 1e-9
        paths.append(path)
        records.append(record)
    reference = witness['velocities']
    assert np.max(abs(np.array(records[0]['velocities_m_s'][:len(reference)])-reference)) < 1e-12
    return records, paths


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(1)
    model, env, metadata = experiment.load(args.run/'last.zip')
    model.policy.set_training_mode(False)
    model.discriminator.eval()
    before = dict(policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator))
    source_paths = [Path(__file__), PROTOCOL_PATH, Path(native.__file__), Path(experiment.__file__)]
    for path in source_paths:
        shutil.copy2(path, args.output/path.name)
    resolved = dict(study='ACC-TIME-ALIGN-01', version='1.0', base_protocol='PPO-MUSCLE-1.0',
        lags_s=LAGS, tempos=TEMPOS, full_reference_coverage=True, simulated_end_s=END_S,
        checkpoint=str(args.run/'last.zip'), checkpoint_sha256=metadata['checkpoint_sha256'],
        source_sha256={str(p): sha256(p) for p in source_paths}, ppo_updates=0, discriminator_updates=0,
        reward_comparison_atol=REWARD_ATOL, alignment_error_tie_atol=1e-10)
    write_json(args.output/'protocol.json', resolved)
    witness = native.witness()
    reference_velocity = lambda t: np.interp(t, witness['times'], witness['velocities'])
    target = interval_values(reference_velocity)
    records, paths = physical_panel(args.run)
    results = []

    def grade(name, family, velocity, **context):
        fixed = score(model, interval_values(velocity), target)
        selected, candidates = alignment(velocity, target)
        adjusted = score(model, interval_values(velocity, selected['lag_s'], selected['tempo']), target)
        row = dict(name=name, family=family, fixed=fixed, aligned=adjusted,
                   selected_alignment=selected, candidates=candidates, **context)
        results.append(row)
        return row

    grade('exact', 'signal', reference_velocity)
    for ms in (40, 80, 120):
        grade(f'delay{ms}ms', 'signal', lambda t, lag=ms/1000: reference_velocity(t-lag))
    for tempo in TEMPOS[1:]:
        # Multiplying velocity by k preserves acceleration magnitude when stretching time.
        grade(f'acceleration_stretch{tempo:g}', 'signal',
              lambda t, k=tempo: k*reference_velocity(PRE+(t-PRE)/k))
    for tempo in (1.5, 2.):
        velocity = lambda t, k=tempo: reference_velocity(PRE+(t-PRE)/k)/k
        row = grade(f'kinematic_slow{tempo:g}', 'signal', velocity)
        row['known_kinematic_inverse'] = score(model, tempo**2*interval_values(velocity, 0., tempo), target)
    grade('zero', 'signal', lambda t: np.zeros_like(t))
    for record in records:
        velocity = lambda t, r=record: np.interp(t, r['times_s'], r['velocities_m_s'])
        # Every candidate has full recorded coverage, including preceding history.
        assert record['times_s'][-1] >= END_S-1e-8
        grade(record['name'], 'physical', velocity)

    zero = next(r for r in results if r['family']=='signal' and r['name']=='zero')
    for row in results:
        for mode in ('fixed', 'aligned'):
            row[mode]['windows_below_zero_reward'] = int(np.sum(np.array(row[mode]['rewards']) < np.array(zero[mode]['rewards'])-REWARD_ATOL))
            row[mode]['zero_wins_mse'] = bool(row[mode]['profile_mse'] > zero[mode]['profile_mse']+1e-10)
            row[mode]['zero_wins_d'] = bool(row[mode]['d_return'] < zero[mode]['d_return']-25*REWARD_ATOL)
    assert len(records)==10 and len(results)==20
    assert results[0]['fixed']['profile_mse'] < 1e-20
    assert zero['fixed']['profile_mse'] == 1.
    # Native runtime equivalence: same histories and rewards over its scored intervals.
    from scripts.audit_acceleration_final_ranking import collect, grade as native_grade
    native_record = collect(witness['commands'], 'exact', 'control')
    native_grade(model, [native_record])
    native_h = np.array(native_record['histories'])[5:]
    history_error = float(np.max(abs(native_h-histories(target))))
    reward_error = float(np.max(abs(np.array(native_record['rewards'])[5:]-results[0]['fixed']['rewards'])))
    assert history_error < 1e-6 and reward_error < 1e-6
    after = dict(policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator))
    assert before == after
    assert sha256(args.run/'last.zip') == metadata['checkpoint_sha256']
    assert all(sha256(Path(p))==digest for p,digest in resolved['source_sha256'].items())
    report = dict(**resolved, schema='myo.acceleration_time_alignment_diagnostic.v1', status='complete',
        stop_reason='diagnostic_complete', weights_before=before, weights_after=after,
        archive_sha256={str(p): sha256(p) for p in paths}, physical_intervals=10*round(END_S/DT),
        native_validation_intervals=len(witness['commands']), witness_generation_intervals=len(witness['commands']),
        reference_velocity_sha256=hashlib.sha256(witness['velocities'].tobytes()).hexdigest(),
        native_history_max_error=history_error, native_reward_max_error=reward_error,
        cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0), torch_threads=1,
        versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, mujoco=mujoco.__version__),
        elapsed_s=time.monotonic()-started, results=results)
    write_json(args.output/'summary.json', report)
    write_json(args.output/'physical_trajectories.json', records)
    fields = ['family','name','mode','profile_mse','window_mse','d_return','lag_s','tempo', 'zero_wins_mse','zero_wins_d']
    with (args.output/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            for mode in ('fixed','aligned'):
                setting = dict(lag_s=0., tempo=1.) if mode=='fixed' else row['selected_alignment']
                writer.writerow(dict(family=row['family'], name=row['name'], mode=mode,
                    **{k: row[mode][k] for k in fields[3:6]+fields[8:]},
                    **{k:setting[k] for k in ('lag_s','tempo')}))
    env.close()
    print(json.dumps({k:report[k] for k in ('status','physical_intervals','elapsed_s','native_history_max_error','native_reward_max_error')}, indent=2))
    for row in results:
        print(row['family'], row['name'],
              [(mode, round(row[mode]['profile_mse'], 5), round(row[mode]['d_return'], 5)) for mode in ('fixed','aligned')],
              row['selected_alignment']['lag_s'], row['selected_alignment']['tempo'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/acceleration_least_squares/ACC-LS01'))
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
