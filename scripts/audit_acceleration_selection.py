"""Replay historical checkpoint/stop decisions without position/velocity goals.

Read-only: preserves the old acceleration thresholds, budget and ranking RMSE
to isolate the effect of removing q/v requirements. No training or ZIP edits.
"""
import argparse
import hashlib
import json
from pathlib import Path


def replay(study, *, acceleration_only):
    field = 'formal_pass' if acceleration_only else 'practical_pass'
    keys = ('total_acceleration_rmse_m_s2',) if acceleration_only else (
        'total_acceleration_rmse_m_s2', 'position_rmse_m', 'velocity_rmse_m_s')
    protocol = study['protocol']
    initial = study['initial_metrics']

    def rank(case):
        return [int(case[field]), -int(case['failed']), -case['total_acceleration_rmse_m_s2']]

    records = {key: initial[key] for key in keys}
    best_key, best_steps, stale, confirmations, stop = rank(initial), 0, 0, 0, None
    trace = []
    for row in study['history']:
        case, fresh = row['metrics'], row['fresh_steps']
        improved = []
        for key in keys:
            if case[key] <= (1-protocol['progress_fraction'])*records[key]:
                records[key] = case[key]; improved.append(key)
        stale = 0 if improved else stale+1
        key = rank(case)
        if key > best_key:
            best_key, best_steps = key, fresh
        confirmations = confirmations+1 if case[field] else 0
        if fresh >= 16384 and confirmations >= 3:
            stop = 'success_three_times'
        elif fresh >= protocol['minimum_fresh_steps'] and stale >= protocol['patience']:
            stop = 'development_plateau'
        trace.append(dict(fresh_steps=fresh, improved=improved, stale=stale,
                          best_fresh_steps=best_steps, stop=stop))
        if stop is not None:
            break
    return dict(pass_field=field, progress_fields=list(keys), best_fresh_steps=best_steps,
        best_key=best_key, stop_fresh_steps=trace[-1]['fresh_steps'] if stop else None,
        stop_reason=stop, stale=stale, trace=trace)


def panel(cases):
    return dict(total=len(cases), acceleration_passed=sum(c['formal_pass'] for c in cases),
        legacy_practical_passed=sum(c['practical_pass'] for c in cases),
        mean_active_nrmse=sum(c['active_nrmse'] for c in cases)/len(cases),
        mean_total_acceleration_rmse_m_s2=sum(c['total_acceleration_rmse_m_s2'] for c in cases)/len(cases))


def run(args):
    study_path = args.study/'summary.json'
    study = json.loads(study_path.read_text())
    legacy = replay(study, acceleration_only=False)
    if legacy['best_fresh_steps'] != study['best_fresh_steps'] or legacy['stale'] != study['stale']:
        raise ValueError('Replay does not reproduce the historical single-skill runner')
    selected_path = args.study/'selected_evaluation.json'
    selected = json.loads(selected_path.read_text())
    native_path = args.study/'reward_holdout_final_seed801.json'
    native = json.loads(native_path.read_text())
    result = dict(schema='myo.acceleration_selection_audit.v1',
        inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (study_path, selected_path, native_path)},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Historical acceleration thresholds retained for a causal comparison, not validated as new acceptance thresholds.',
        legacy=legacy, acceleration_only=replay(study, acceleration_only=True),
        selected={name: panel(value['cases']) for name, value in selected.items()},
        native={name: panel(value['cases']) for name, value in native['candidates'].items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('legacy', 'acceleration_only')}, indent=2))
    for name in ('legacy', 'acceleration_only'):
        print(name, json.dumps({k:v for k,v in result[name].items() if k != 'trace'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
