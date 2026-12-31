"""Assess saved lower executions against reference accelerations only.

No checkpoint selection, training or physical interventions. Position, absolute
velocity and reward columns are never used by the profile metrics.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def metrics(samples, *, end_s):
    a = np.asarray(samples, dtype=np.float64)
    t, actual, target = a[:, 0], a[:, 3], a[:, 4]
    scored = t >= .2-1e-8
    active = scored & (abs(target) >= .02)
    profile = scored & (t <= end_s+1e-8)
    tail = t > end_s+1e-8
    error = actual-target
    dt = np.diff(np.r_[0., t])

    def rms(values):
        return float(np.sqrt(np.mean(values**2))) if len(values) else None

    result = dict(samples=len(a), end_s=end_s, active_count=int(active.sum()),
        scored_rmse_m_s2=rms(error[scored]), active_rmse_m_s2=rms(error[active]),
        reference_active_rms_m_s2=rms(target[active]),
        profile_rmse_m_s2=rms(error[profile]), tail_rmse_m_s2=rms(error[tail]),
        profile_impulse_error_m_s=float(np.sum(error[profile]*dt[profile])),
        active_nrmse=None, active_projection_gain=None, waveform_gain=None,
        waveform_correlation=None, waveform_offset_m_s2=None,
        positive_actual_mean_m_s2=None, positive_reference_mean_m_s2=None,
        negative_actual_mean_m_s2=None, negative_reference_mean_m_s2=None)
    if active.any():
        result['active_nrmse'] = result['active_rmse_m_s2']/result['reference_active_rms_m_s2']
        result['active_projection_gain'] = float(actual[active]@target[active]/(target[active]@target[active]))
        result['active_mse_improvement_vs_zero'] = 1-result['active_nrmse']**2
    if profile.any():
        x, y = target[profile], actual[profile]
        var = float(np.var(x)); covariance = float(np.mean((x-x.mean())*(y-y.mean())))
        if var > 1e-16:
            gain = covariance/var
            result['waveform_gain'] = gain
            result['waveform_offset_m_s2'] = float(y.mean()-gain*x.mean())
            if np.std(y) > 1e-12:
                result['waveform_correlation'] = covariance/(float(np.std(x))*float(np.std(y)))
    for sign, mask in (('positive', scored & (target >= .02)),
                       ('negative', scored & (target <= -.02))):
        if mask.any():
            result[sign+'_actual_mean_m_s2'] = float(actual[mask].mean())
            result[sign+'_reference_mean_m_s2'] = float(target[mask].mean())
    return result


def assess(case):
    end = .2+1/case['context'][2] if 'context' in case else .7
    result = metrics(case['samples'], end_s=end)
    result.update(failed=case['failed'], historical_acceleration_pass=case.get('formal_pass', case.get('passed')))
    if case.get('active_nrmse') is not None:
        if abs(result['active_nrmse']-case['active_nrmse']) > 1e-8:
            raise AssertionError('Recomputed acceleration score differs from saved score')
    return result


def ensemble(cases):
    rows = np.asarray([c['samples'] for c in cases], dtype=np.float64)
    # All cases share one task/clock; do not silently align or retime executions.
    if not np.allclose(rows[:, :, 0], rows[0, :, 0], atol=1e-10, rtol=0):
        raise ValueError('Ensemble clocks differ')
    if not np.array_equal(rows[:, :, 4], np.broadcast_to(rows[0, :, 4], rows[:, :, 4].shape)):
        raise ValueError('Ensemble reference labels differ')
    mean = rows.mean(0); scores = [assess(c) for c in cases]
    active = (rows[0, :, 0] >= .2-1e-8)&(abs(rows[0, :, 4]) >= .02)
    error = rows[:, :, 3]-rows[:, :, 4]
    bias2 = float(np.mean(error[:, active].mean(0)**2))
    variance = float(np.var(error[:, active], axis=0).mean())
    mse = float(np.mean(error[:, active]**2))
    if abs(mse-bias2-variance) > 1e-12:
        raise AssertionError('Bias/variance decomposition failed')
    return dict(episodes=len(cases), failures=sum(c['failed'] for c in cases),
        historical_acceleration_passes=sum(s['historical_acceleration_pass'] for s in scores),
        mean_episode_active_nrmse=float(np.mean([s['active_nrmse'] for s in scores])),
        mean_response=metrics(mean, end_s=.7), active_bias_rmse_m_s2=float(np.sqrt(bias2)),
        active_noise_std_m_s2=float(np.sqrt(variance)), active_mse_bias_fraction=bias2/mse,
        note='Mean response averages sampled physical outcomes; it is not execution of mean excitation commands.')


def run(args):
    paths = dict(nine_best=args.nine/'selected_evaluation.json',
        nine_last=args.nine/'last_neutral_evaluation.json',
        single_initial=args.single/'initial_evaluation.json',
        single_selected=args.single/'selected_evaluation.json',
        native=args.single/'reward_holdout_final_seed801.json')
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    result = dict(schema='myo.acceleration_profile_audit.v1',
        inputs={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        metrics='Native interval labels; active |a_ref|>=.02, scored after .2s; waveform fit on profile including edges, excluding long tail.',
        nine={}, nine_neutral={}, nine_last_neutral={}, single={}, native={}, training=[])
    for split, panel in data['nine_best'].items():
        grouped = {}
        for case in panel['cases']:
            name = case['skill']['name']
            score = assess(case)
            grouped.setdefault(name, []).append(dict(context=case['context'], **score))
            if split == 'train' and abs(case['context'][0])+abs(case['context'][1]) < 1e-10:
                result['nine_neutral'][name] = score
        result['nine'][split] = grouped
    for case in data['nine_last']['cases']:
        result['nine_last_neutral'][case['skill']['name']] = assess(case)
    result['single']['initial_mean'] = assess(data['single_initial']['cases'][0])
    result['single']['final_mean'] = assess(data['single_selected']['mean']['cases'][0])
    result['single']['final_sampled16'] = ensemble(data['single_selected']['sampled']['cases'])
    for name, value in data['native']['candidates'].items():
        result['native'][name] = ensemble(value['cases'])
    for path in sorted((args.single/'audit').glob('evaluation_*.json')):
        value = json.loads(path.read_text())
        if 'samples' not in value['mean']['cases'][0]:
            continue
        result['inputs'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        result['training'].append(dict(fresh_steps=int(path.stem.split('_')[-1]),
                                       **assess(value['mean']['cases'][0])))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    with (args.output/'profiles.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['checkpoint','profile',*result['single']['final_mean']])
        writer.writeheader()
        for group in ('nine_neutral', 'nine_last_neutral', 'single'):
            for name, value in result[group].items():
                if 'episodes' not in value:
                    writer.writerow(dict(checkpoint=group, profile=name, **value))
    # Raw acceleration tables support direct inspection without q/v/reward.
    with (args.output/'accelerations.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['group','profile','time_s','reference_m_s2','actual_m_s2'])
        for case in data['nine_best']['train']['cases']:
            if abs(case['context'][0])+abs(case['context'][1]) < 1e-10:
                for row in case['samples']:
                    writer.writerow(['nine_best_neutral',case['skill']['name'],row[0],row[4],row[3]])
        for name, case in (('initial_mean', data['single_initial']['cases'][0]),
                           ('final_mean', data['single_selected']['mean']['cases'][0])):
            for row in case['samples']:
                writer.writerow(['single',name,row[0],row[4],row[3]])
        for name, value in data['native']['candidates'].items():
            rows = np.asarray([c['samples'] for c in value['cases']]); actual = rows[:,:,3].mean(0)
            for row, y in zip(rows[0], actual):
                writer.writerow(['sampled_ensemble_mean',name,row[0],row[4],y])
    print(json.dumps({k:v for k,v in result.items() if k in ('nine_neutral','single','native')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nine', type=Path, default=Path('runs/acceleration_reward_ready/full_seed0'))
    parser.add_argument('--single', type=Path, default=Path('runs/acceleration_single/full_seed0'))
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
