"""Aggregate the finite D-only ablation and its fresh native diagnostic."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    experiment = json.loads((args.experiment/'summary.json').read_text())
    native = json.loads((args.native/'summary.json').read_text())
    if experiment['status'] != 'complete' or native['status'] != 'complete':
        raise ValueError('Both experiments must be complete')
    if native['experiment_source_sha256'] != experiment['source_sha256']:
        raise ValueError('Native audit belongs to a different experiment')
    if native['parent_sha256'] != experiment['parent_sha256']:
        raise ValueError('Different fixed encoders')
    by_model = {r['name']: r for r in native['models']}
    rows = []
    for name in dict.fromkeys(r['name'] for r in experiment['trials']):
        trials = [r for r in experiment['trials'] if r['name'] == name]
        motions = [by_model[f'{name}_seed{r["seed"]}'] for r in trials]
        mean = statistics.mean
        peaks = [r['final']['mean_peak_error_mm'] for r in trials]
        rows.append(dict(trial=name, seeds=len(trials), peak_mean_mm=mean(peaks),
            peak_seed_min_mm=min(peaks), peak_seed_max_mm=max(peaks),
            worst_grid_peak_mm=max(r['final']['maximum_peak_error_mm'] for r in trials),
            one_vs_two_mm_rank=mean(r['final']['order'][0]['fraction'] for r in trials),
            reward_gap_one_mm=mean(r['final']['reward_margin_1mm_mean'] for r in trials),
            exact_reward=mean(r['final']['mean_exact_reward'] for r in trials),
            native_near_rank=mean(r['near_pairs']['smaller_error_above_larger'] for r in motions),
            native_all_rank=mean(r['all_pairs']['smaller_error_above_larger'] for r in motions),
            native_good_acceptance=mean(r['unmodified_motion_acceptance'] for r in motions)))
    args.output.mkdir(parents=True)
    (args.output/'summary.json').write_text(json.dumps(dict(
        parent=by_model['parent'], rows=rows, final_test_opened=False,
        note='Means over paired sampling seeds; no confidence intervals or independent full training runs'),
        indent=2)+'\n')
    with (args.output/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
