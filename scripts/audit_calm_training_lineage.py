"""Read saved CALM logs/checkpoint data without loading or changing networks."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


RUNS = (
    'calm_quality/adaptive8192_seed0',
    'calm_quality/joint_recovery_long',
    'calm_quality/joint_continue',
    'calm_quality/joint_11k',
    'calm_quality/first_pass_pilot',
    'calm_quality/joint_32k',
    'calm_exploration/combined_8k',
    'calm_exploration/calibrated_gate_32k',
    'calm_curriculum/stage0_32k',
    'calm_curriculum/stage0_continue',
    'calm_value/normalized_32k',
    'calm_value_protocol/stage0',
    'calm_repertoire_ab/seven',
    'calm_repertoire_ab/nine',
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(path):
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read('data'))
    meta_path = Path(str(path) + '.metadata.json')
    meta = json.loads(meta_path.read_text())
    actual = digest(path)
    if actual != meta['checkpoint_sha256']:
        raise ValueError(f'Checkpoint digest mismatch: {path}')
    exploration = meta.get('exploration_training', {}).get('settings', {})
    return dict(sha256=actual, trained_steps=data['num_timesteps'],
                learning_rate=data['learning_rate'],
                concentration=exploration.get('concentration_multiplier', 1.),
                value_normalized=meta.get('value_training', {}).get('settings', {}).get('normalized', False),
                predictor_identity=meta['contract']['predictor_identity'])


def brief_evaluation(evaluation):
    return {split: {key: result[key] for key in
                   ('passed', 'total', 'common_passed', 'fast_passed',
                    'mean_position_rmse_mm', 'common_rmse_mm') if key in result}
            for split, result in evaluation.items() if isinstance(result, dict)}


def audit(directory):
    summary_path = directory / 'summary.json'
    data = json.loads(summary_path.read_text())
    rows = data.get('history', [])
    ppo = [row['ppo'] for row in rows if 'ppo' in row]
    drift = [row for row in ppo if 'encoder_code_drift_mean' in row]
    result = dict(path=str(directory), summary_sha256=digest(summary_path),
                  status=data['status'], initial_steps=data['initial_steps'],
                  trained_steps=data.get('trained_steps'), stop_reason=data.get('stop_reason'),
                  parent_sha256=data.get('parent_sha256'),
                  accepted_ppo_updates=sum(row.get('accepted_steps', 0) for row in ppo),
                  d_updates=sum(row.get('quality', {}).get('updates', 0) for row in rows),
                  bootstrap_updates=data.get('bootstrap', {}).get('updates', 0),
                  initial_evaluation=brief_evaluation(data.get('initial_validation', {})))
    # A live run can save ZIP and metadata between these reads. Its summary is
    # still useful as a timestamped partial result; inspect only immutable runs.
    if data['status'] == 'complete':
        result['initial_checkpoint'] = checkpoint(directory / 'initial.zip')
        result['last_checkpoint'] = checkpoint(directory / 'last.zip')
    evaluations = [dict(steps=row['steps'], evaluation=brief_evaluation(row['validation']))
                   for row in rows if 'validation' in row]
    result['evaluations'] = evaluations
    if drift:
        def average(key):
            return sum(row[key]['ranking_accuracy'] for row in drift) / len(drift)
        before, after = 'quality_before_ppo', 'quality_after_ppo_before_d'
        result['encoder_reward_drift'] = dict(
            rollouts=len(drift),
            mean_code_l2=sum(row['encoder_code_drift_mean'] for row in drift)/len(drift),
            mean_rank_before=average(before), mean_rank_after_before_d=average(after),
            rank_declines=sum(row[after]['ranking_accuracy'] < row[before]['ranking_accuracy'] for row in drift))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--output', type=Path, default=Path('runs/calm_protocol_audit/report.json'))
    args = parser.parse_args()
    reports = [audit(args.runs / name) for name in RUNS]
    result = dict(method='read-only summary and ZIP JSON; no unpickling, native steps or updates', runs=reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for report in reports:
        print(report['path'], report['initial_steps'], report['trained_steps'],
              report['stop_reason'], report.get('encoder_reward_drift', {}).get('mean_code_l2'))


if __name__ == '__main__':
    main()
