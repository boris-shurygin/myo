"""Read-only FB01 progress report; never loads checkpoints or executes policies.

Run repeatedly while training: python3 scripts/report_calm_full_batch.py
M is the arithmetic mean of per-skill position RMSE, as logged by evaluation.
Ever-pass is the union across deterministic evaluations, not simultaneous success.
Forgotten is ever-pass minus currently passed; lost compares adjacent evaluations.
Coverage counts completed episode attempts (including physical failures), not skills
learned. The already-active episode at a rollout boundary is excluded from that count.
These are descriptive statistics only; this script introduces no acceptance gates.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


VARIANTS = ('covered', 'control')
SPLITS = ('train', 'validation', 'test')


def read_json(path, warnings):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        warnings.append(f'{path}: incomplete JSON snapshot; skipped, rerun after writer finishes')
        return None


def read_jsonl(path, warnings):
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines)-1:
                raise ValueError(f'Malformed complete log record: {path}:{i+1}')
            warnings.append(f'{path}: incomplete last JSONL record ignored')
    return rows


def compact(panel):
    return {split: {key: value for key, value in item.items() if key != 'cases'}
            for split, item in panel.items()}


def numeric_summary(values):
    if not values:
        return dict(count=0, mean=None, std=None, median=None, min=None, max=None)
    values = np.asarray(values, dtype=float)
    return dict(count=len(values), mean=float(values.mean()), std=float(values.std()),
                median=float(np.median(values)), min=float(values.min()), max=float(values.max()))


def sampled(directory, name, warnings):
    path = directory/(name+'_sampled.jsonl')
    rows = read_jsonl(path, warnings)
    seeds = [row['seed'] for row in rows]
    if len(set(seeds)) != len(seeds):
        warnings.append(f'{path}: duplicate seeds; aggregates include all recorded rows')
    panels = {}
    for split in ('validation', 'test'):
        items = [row['panels'][split] for row in rows if split in row['panels']]
        panels[split] = dict(
            seed_count=len(items), passed=numeric_summary([row['passed'] for row in items]),
            mean_q_rmse_mm=numeric_summary([row['position_rmse_m']*1000 for row in items]),
            failures=numeric_summary([row['failures'] for row in items]),
            families={family: numeric_summary([row['families'][family]['passed'] for row in items])
                      for family in ('hold', 'move', 'brake')})
    return dict(source=path.name, seed_count=len(seeds), unique_seed_count=len(set(seeds)),
                seeds=seeds, expected_seed_count=16,
                complete=(len(seeds) == 16 and set(seeds) == set(range(801, 817))), panels=panels)


def retention_at(evaluations, step):
    matching = [row for row in evaluations if row['steps'] == step]
    if not matching:
        return None
    panels = {}
    for split, panel in matching[-1]['panels'].items():
        cases = panel['cases']
        ever = {i for row in evaluations if row['steps'] <= step and split in row['panels']
                for i, case in enumerate(row['panels'][split]['cases']) if case['passed']}
        current = {i for i, case in enumerate(cases) if case['passed']}
        missing_ids = sorted(ever-current)
        missing = [cases[i] for i in missing_ids]
        panels[split] = dict(
            ever_pass=len(ever), ever_pass_ids=sorted(ever), current_pass=len(current),
            current_pass_ids=sorted(current), previously_passed_now_failed=len(missing),
            previously_passed_now_failed_ids=missing_ids,
            compatibility=numeric_summary([case['compatibility'] for case in missing]),
            mean_q_rmse_mm=numeric_summary([case['position_rmse_m']*1000 for case in missing]),
            compatibility_below_50_percent=sum(case['compatibility'] < .5 for case in missing),
            compatibility_80_to_90_percent=sum(.8 <= case['compatibility'] < .9 for case in missing),
            compatibility_pass_but_coverage_fail=sum(
                not case['failed'] and case['compatibility'] >= .9 and
                case['skill']['family'] != 'hold' and case['coverage'] < .75 for case in missing))
    return dict(steps=step, panels=panels)


def evolution(variant, evaluations):
    rows, ever, previous, changes = [], {}, {}, {}
    for evaluation in evaluations:
        for split, panel in evaluation['panels'].items():
            current = {i for i, case in enumerate(panel['cases']) if case['passed']}
            past = previous.get(split, set())
            ever.setdefault(split, set()).update(current)
            row = dict(variant=variant, steps=evaluation['steps'], phase=evaluation['phase'],
                       split=split, mean_q_rmse_mm=panel['position_rmse_m']*1000,
                       passed=panel['passed'], total=panel['total'], failures=panel['failures'],
                       ever_pass=len(ever[split]), forgotten=len(ever[split]-current),
                       lost=len(past-current), gained=len(current-past))
            row.update({family+'_passed': item['passed'] for family, item in panel['families'].items()})
            rows.append(row)
            changes[split] = dict(last_lost_ids=sorted(past-current), last_gained_ids=sorted(current-past))
            previous[split] = current
    history = {split: dict(ever_pass_ids=sorted(union), current_pass_ids=sorted(previous[split]),
                           forgotten_ids=sorted(union-previous[split]), **changes[split])
               for split, union in ever.items()}
    return rows, history


def optimization(variant, updates):
    rows, accepted, rejected, rejection_blocks = [], 0, 0, 0
    for update in updates:
        coverage = update['coverage']
        counts = coverage['transition_counts']
        accepted += update['accepted_steps']
        rejected += len(update['rejected_kl'])
        rejection_blocks += bool(update['rejected_kl'])
        finite_rejections = [value for value in update['rejected_kl'] if value is not None]
        rows.append(dict(variant=variant, steps=update['steps'], phase=update['phase'],
                         learning_rate=update['learning_rate'], concentration=update['concentration'],
                         transitions=sum(counts), touched_skills=sum(n > 0 for n in counts),
                         completed_skills=coverage['completed_skills'],
                         full_coverage=coverage['full_coverage'],
                         min_transitions_per_skill=min(counts), max_transitions_per_skill=max(counts),
                         completed_attempts=sum(coverage['completed_counts']),
                         failed_completed_attempts=sum(coverage['failure_counts']),
                         accepted_updates=update['accepted_steps'], cumulative_accepted_updates=accepted,
                         rejected_updates=len(update['rejected_kl']), cumulative_rejected_updates=rejected,
                         cumulative_rejection_blocks=rejection_blocks,
                         max_accepted_kl=update['max_accepted_kl'],
                         max_rejected_kl=max(finite_rejections, default=None),
                         critic_explained_variance=update.get('critic_explained_variance'),
                         critic_post_explained_variance=update.get('critic_post_explained_variance')))
    return rows


def selection(directory, name, summary, evaluations, warnings):
    frozen = read_json(directory/(name+'_evaluation.json'), warnings)
    if frozen:
        return dict(source=name+'_evaluation.json', steps=frozen['steps'], panels=compact(frozen['panels']))
    step = summary.get({'best': 'best_steps', 'best_pass': 'best_pass_steps', 'last': 'trained_steps'}[name])
    candidates = [row for row in evaluations if row['steps'] == step]
    if name == 'last' and not candidates and evaluations:
        candidates = [evaluations[-1]]
    if not candidates:
        return None
    latest = candidates[-1]
    return dict(source='evaluations.jsonl', steps=latest['steps'], panels=compact(latest['panels']),
                requested_checkpoint_steps=step,
                exact_checkpoint_evaluation=(latest['steps'] == step))


def collect(directory, variant, warnings):
    if not directory.exists():
        return dict(variant=variant, status='not_started'), [], [], []
    summary = read_json(directory/'summary.json', warnings) or {}
    evaluations = read_jsonl(directory/'evaluations.jsonl', warnings)
    updates = read_jsonl(directory/'updates.jsonl', warnings)
    d_log = read_jsonl(directory/'discriminator.jsonl', warnings)
    progress, retention = evolution(variant, evaluations)
    update_rows = optimization(variant, updates)
    d_rows = [dict(variant=variant, steps=row['steps'], phase=row['phase'], updates=row['updates'],
                   total_d_updates=row['total_d_updates'], passed=row['passed'],
                   stop_reason=row['stop_reason'], score=row['after']['score'],
                   validation_ranking=row['after']['splits']['validation']['rank'],
                   validation_loss=row['after']['splits']['validation']['loss']) for row in d_log]
    fields = ('status', 'stop_reason', 'phase', 'trained_steps', 'elapsed_s', 'value_count',
              'learning_rate', 'concentration', 'best_steps', 'best_pass_steps', 'd_updates',
              'final_evaluation_complete', 'initial_policy_sha256', 'initial_discriminator_sha256',
              'ready_initial_policy_sha256', 'ready_initial_discriminator_sha256')
    result = {key: summary.get(key) for key in fields}
    result.update(variant=variant, directory=str(directory), retention=retention,
                  evaluation_records=len(evaluations), ppo_blocks=len(updates),
                  logged_ppo_steps=updates[-1]['steps'] if updates else 0,
                  evaluation_steps=evaluations[-1]['steps'] if evaluations else None,
                  accepted_updates=sum(row['accepted_updates'] for row in update_rows),
                  rejected_updates=sum(row['rejected_updates'] for row in update_rows),
                  rejection_blocks=sum(row['rejected_updates'] > 0 for row in update_rows),
                  max_accepted_kl=max((row['max_accepted_kl'] for row in update_rows), default=None),
                  max_rejected_kl=max((row['max_rejected_kl'] for row in update_rows
                                       if row['max_rejected_kl'] is not None), default=None),
                  discriminator_fit_calls=len(d_log),
                  logged_d_updates=sum(row['updates'] for row in d_log),
                  logged_total_d_updates=d_log[-1]['total_d_updates'] if d_log else 0,
                  full_coverage_blocks=sum(row['full_coverage'] for row in update_rows),
                  completed_skills_min=min((row['completed_skills'] for row in update_rows), default=None),
                  completed_skills_max=max((row['completed_skills'] for row in update_rows), default=None),
                  transition_counts_by_skill=np.sum([row['coverage']['transition_counts'] for row in updates],
                                                    axis=0).tolist() if updates else None,
                  selections={name: selection(directory, name, summary, evaluations, warnings)
                              for name in ('best', 'best_pass', 'last')})
    result['minimum_mean_q_rmse'] = {
        split: min((row for row in progress if row['split'] == split),
                   key=lambda row: row['mean_q_rmse_mm'], default=None) for split in SPLITS}
    result['sampled'] = {name: sampled(directory, name, warnings) for name in ('best', 'last')}
    result['selected_retention'] = {
        name: retention_at(evaluations, chosen['steps']) if chosen else None
        for name, chosen in result['selections'].items()}
    return result, progress, update_rows, d_rows


def write_csv(path, rows):
    stream = io.StringIO()
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    path.write_text(stream.getvalue())


def plot(output, progress, updates, discriminator):
    figure, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    colors = {'covered': '#1565c0', 'control': '#df7500'}
    for variant in VARIANTS:
        color = colors[variant]
        for split, style in (('train', ':'), ('validation', '-')):
            rows = [row for row in progress if row['variant'] == variant and row['split'] == split]
            if not rows:
                continue
            x = [row['steps'] for row in rows]
            label = variant+' '+split
            for ax, key in ((axes[0, 0], 'mean_q_rmse_mm'), (axes[0, 1], 'passed'),
                            (axes[1, 0], 'forgotten')):
                ax.plot(x, [row[key] for row in rows], style, color=color, marker='.', label=label)
            if split == 'validation':
                axes[0, 1].plot(x, [row['ever_pass'] for row in rows], '--', alpha=.6,
                                color=color, label=variant+' validation ever-pass')
        rows = [row for row in updates if row['variant'] == variant]
        if rows:
            x = [row['steps'] for row in rows]
            axes[1, 1].plot(x, [row['completed_skills'] for row in rows], '.-', color=color,
                            label=variant+' completed attempts')
            axes[1, 1].plot(x, [row['touched_skills'] for row in rows], ':', color=color,
                            alpha=.6, label=variant+' any transitions')
            axes[2, 0].plot(x, [row['cumulative_accepted_updates'] for row in rows], '-',
                            color=color, marker='.', label=variant+' accepted PPO updates')
        rows = [row for row in discriminator if row['variant'] == variant]
        if rows:
            axes[2, 1].step([row['steps'] for row in rows], [row['total_d_updates'] for row in rows],
                            where='post', color=color, marker='.', label=variant+' D updates')
    for ax, title, ylabel in zip(axes.flat,
            ('Mean per-skill position RMSE (M)', 'Simultaneous passes and historical union',
             'Previously passed, currently failing', 'References represented in each PPO block',
             'Accepted optimizer steps', 'Discriminator training'),
            ('mm', 'skills', 'skills', 'skills', 'updates', 'updates')):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, 'No completed log records yet', transform=ax.transAxes, ha='center')
    for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
        ax.set_ylim(-1, 51)
    for ax in axes[-1]:
        ax.set_xlabel('Physical transitions (evaluations at recorded steps)')
    figure.suptitle('CALM-FULL-BATCH-01: live descriptive report; acceptance unchanged')
    figure.tight_layout()
    figure.savefig(output/'progress.png', dpi=150)
    plt.close(figure)


def run(root, output):
    warnings, results, progress, updates, discriminator = [], {}, [], [], []
    for variant in VARIANTS:
        result, p_rows, u_rows, d_rows = collect(root/variant, variant, warnings)
        results[variant] = result
        progress.extend(p_rows); updates.extend(u_rows); discriminator.extend(d_rows)
    initial = {}
    for key in ('initial_policy_sha256', 'initial_discriminator_sha256',
                'ready_initial_policy_sha256', 'ready_initial_discriminator_sha256'):
        values = {variant: results[variant].get(key) for variant in VARIANTS}
        initial[key] = dict(values=values, match=len(set(values.values())) == 1
                            if all(values.values()) else None)
    points = [{row['steps'] for row in progress if row['variant'] == variant}
              for variant in VARIANTS]
    common = sorted(points[0] & points[1])
    report = dict(generated_at=datetime.now(timezone.utc).isoformat(), root=str(root),
                  notes=[
                      'M = arithmetic mean of per-skill position RMSE; CSV/plots use millimetres.',
                      'Best checkpoint uses failures then M; minimum_mean_q_rmse is descriptive and may have failures.',
                      'Ever-pass is a historical union, not one policy passing all those skills simultaneously.',
                      'Forgotten = ever-pass minus current passes; lost/gained compare adjacent evaluations.',
                      'Completed coverage includes failed attempts; the ongoing boundary episode is excluded.',
                      'Final test results appear only when already written by the training runner.',
                      'Missing/currently incomplete files are tolerated; no checkpoint is executed.',
                      'Log/summary snapshots may differ by one in-progress write; recorded step fields identify freshness.',
                      'Sampled statistics use available action seeds; std is population std (ddof=0), not training-seed uncertainty.',
                      'Selected retention uses evaluations no later than that checkpoint; compatibility statistics describe previously passed, currently failed skills only.',
                      'Compatibility bins are descriptive, not new acceptance criteria; coverage-only failure retains the existing 90%/0.75 thresholds.',
                  ], initial_hashes=initial, common_evaluation_steps=common, runs=results, warnings=warnings)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output/'report.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(output/'report.json')
    write_csv(output/'evaluations.csv', progress)
    write_csv(output/'common_evaluations.csv', [row for row in progress if row['steps'] in common])
    write_csv(output/'updates.csv', updates)
    write_csv(output/'discriminator.csv', discriminator)
    plot(output, progress, updates, discriminator)
    print(json.dumps(dict(output=str(output), initial_hash_match={k: v['match'] for k, v in initial.items()},
                          common_evaluation_steps=common,
                          runs={v: {k: results[v].get(k) for k in
                                    ('status', 'trained_steps', 'evaluation_steps', 'ppo_blocks',
                                     'accepted_updates', 'completed_skills_min', 'completed_skills_max')}
                                for v in VARIANTS}, warnings=warnings), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/calm_full_batch'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.root, args.output or args.root/'report')
