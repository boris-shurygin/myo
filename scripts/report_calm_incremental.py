"""Read CI01 logs and compare lifetime costs, retention and final evaluations.

No checkpoint/model imports, simulated transitions, selection on test or new gates.
Run repeatedly while training; incomplete last writes are reported and skipped.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import statistics


VARIANTS = ('incremental', 'control')
DEFAULT_FIRST_IDS = (2, 14, 22, 38, 39)
DEFAULT_SECOND_IDS = (7, 17, 26, 44, 45)


def read_json(path, warnings):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        warnings.append(f'{path}: incomplete JSON snapshot skipped')
        return None


def read_jsonl(path, warnings):
    if not path.exists():
        return []
    lines, rows = path.read_text().splitlines(), []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines)-1:
                raise ValueError(f'Malformed complete log record: {path}:{i+1}')
            warnings.append(f'{path}: incomplete final JSONL record skipped')
    return rows


def repertoire(root, warnings):
    definitions = {}
    for variant in VARIANTS:
        path = root/variant/'protocol.json'
        protocol = read_json(path, warnings)
        if protocol is not None:
            definitions[str(path)] = (tuple(protocol['first_ids']), tuple(protocol['second_ids']))
    if len(set(definitions.values())) > 1:
        raise ValueError('Run protocols specify different repertoires; a shared old5/new5 comparison is invalid')
    if definitions:
        first, second = next(iter(definitions.values()))
    else:
        first, second = DEFAULT_FIRST_IDS, DEFAULT_SECOND_IDS
        warnings.append('No readable protocol.json yet; repertoire uses CALM-INCREMENTAL-01 v1.1 defaults')
    if len(first) != 5 or len(second) != 5 or len(set(first+second)) != 10:
        raise ValueError('Expected two distinct five-skill groups in the incremental protocol')
    return {'old5': first, 'new5': second, 'all10': first+second}, list(definitions)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def write_csv(path, rows):
    stream = io.StringIO()
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)
    path.write_text(stream.getvalue())


def stats(values):
    return dict(count=len(values), mean=statistics.mean(values),
                std=statistics.pstdev(values), min=min(values), max=max(values)) if values else dict(count=0)


def global_id(case):
    return int(case['canonical_index'])


def summarize_cases(cases):
    return dict(total=len(cases), passed=sum(c['passed'] for c in cases),
                failures=sum(c['failed'] for c in cases),
                mean_q_rmse_mm=statistics.mean(c['position_rmse_m']*1000 for c in cases),
                mean_v_rmse_mm_s=statistics.mean(c['velocity_rmse_m_s']*1000 for c in cases),
                compatibility=statistics.mean(c['compatibility'] for c in cases),
                coverage=statistics.mean(c['coverage'] for c in cases))


def grouped(panel, groups):
    result = {}
    for split, data in panel.items():
        cases = {global_id(c): c for c in data['cases']}
        result[split] = {name: summarize_cases([cases[i] for i in ids])
                         for name, ids in groups.items() if set(ids).issubset(cases)}
        result[split]['all_active'] = summarize_cases(list(cases.values()))
    return result


def evolution(variant, evaluations, groups):
    progress, per_case, drift = [], [], []
    previous, ever, first_pass = {}, {}, {}
    for index, row in enumerate(evaluations):
        base = dict(variant=variant, evaluation_index=index, stage=row['stage'],
                    steps=row['steps'], stage_steps=row['stage_steps'], phase=row['phase'])
        for split, panel in row['panels'].items():
            available = {global_id(c) for c in panel['cases']}
            current = {global_id(c) for c in panel['cases'] if c['passed']}
            past, union = previous.get(split, set()), ever.setdefault(split, set())
            union.update(current)
            for case in panel['cases']:
                identifier = global_id(case)
                key = (split, identifier)
                if case['passed']:
                    first_pass.setdefault(key, row['steps'])
                per_case.append(dict(**base, split=split, global_id=identifier,
                    group='old5' if identifier in groups['old5'] else 'new5',
                    name=case['skill']['name'], family=case['skill']['family'],
                    passed=case['passed'], failed=case['failed'],
                    q_rmse_mm=case['position_rmse_m']*1000,
                    v_rmse_mm_s=case['velocity_rmse_m_s']*1000,
                    compatibility=case['compatibility'], coverage=case['coverage'],
                    gained=identifier in current-past, lost=identifier in past-current,
                    ever_pass=identifier in union, first_pass_steps=first_pass.get(key)))
            for group, metric in grouped({split: panel}, groups)[split].items():
                ids = available if group == 'all_active' else set(groups[group])
                progress.append(dict(**base, split=split, group=group, **metric,
                    gained=len((current-past)&ids), lost=len((past-current)&ids),
                    ever_pass=len(union&ids), forgotten=len((union-current)&ids)))
            previous[split] = current
        code = row.get('codes', {})
        for identifier, delta in zip(code.get('old_ids', []), code.get('old_code_l2_delta', [])):
            drift.append(dict(**base, global_id=identifier, l2_delta=delta,
                baseline_steps=code['baseline_steps'], baseline_kind=code['baseline_kind'],
                mean_l2_delta=code['old_code_l2_mean'], max_l2_delta=code['old_code_l2_max'],
                active_pairwise_min=code['active_pairwise_min'],
                active_pairwise_median=code['active_pairwise_median']))
    retention = {split: dict(ever_pass_ids=sorted(union), current_pass_ids=sorted(previous[split]),
                             forgotten_ids=sorted(union-previous[split])) for split, union in ever.items()}
    return progress, per_case, drift, retention


def sampled(directory, name, warnings, groups):
    path = directory/(name+'_sampled.jsonl')
    rows = read_jsonl(path, warnings)
    seeds = [r['seed'] for r in rows]
    if len(set(seeds)) != len(seeds):
        warnings.append(f'{path}: duplicate action seeds; aggregates include recorded rows')
    metrics = [grouped(r['panels'], groups) for r in rows]
    result = {}
    for split in ('validation', 'test'):
        result[split] = {}
        for group in (*groups, 'all_active'):
            items = [m[split][group] for m in metrics if group in m.get(split, {})]
            result[split][group] = {key: stats([i[key] for i in items])
                for key in ('passed', 'failures', 'mean_q_rmse_mm', 'mean_v_rmse_mm_s')}
    return dict(source=str(path), seed_count=len(seeds), seeds=seeds,
                complete=len(seeds) == 16 and set(seeds) == set(range(801, 817)), groups=result)


def selections(directory, summary, evaluations, warnings, groups):
    result = {}
    for stage, record in summary.get('stages', {}).items():
        result[stage] = {}
        for name in ('best', 'best_pass', 'last'):
            path = directory/stage/(name+'_evaluation.json')
            final = read_json(path, warnings)
            step = record.get({'best': 'best_steps', 'best_pass': 'best_pass_steps',
                               'last': 'end_steps'}[name])
            candidates = [r for r in evaluations if r['stage'] == stage and r['steps'] == step]
            selected = final or (candidates[-1] if candidates else None)
            if selected:
                result[stage][name] = dict(steps=selected['steps'], groups=grouped(selected['panels'], groups),
                    source=str(path) if final else 'evaluations.jsonl', final_evaluation=bool(final))
            else:
                result[stage][name] = None
        result[stage]['sampled'] = {name: sampled(directory/stage, name, warnings, groups)
                                    for name in ('best', 'last')}
    return result


def collect(directory, variant, warnings, groups):
    protocol = read_json(directory/'protocol.json', warnings) or {}
    summary = read_json(directory/'summary.json', warnings) or {}
    evaluations = read_jsonl(directory/'evaluations.jsonl', warnings)
    updates = read_jsonl(directory/'updates.jsonl', warnings)
    discriminator = read_jsonl(directory/'discriminator.jsonl', warnings)
    progress, cases, drift, retention = evolution(variant, evaluations, groups)
    update_rows, d_rows, d_trace, accepted, rejected = [], [], [], 0, 0
    for row in updates:
        accepted += row['accepted_steps']; rejected += len(row['rejected_kl'])
        coverage = row.get('coverage', {})
        update_rows.append(dict(variant=variant, stage=row['stage'], steps=row['steps'], phase=row['phase'],
            learning_rate=row['learning_rate'], concentration=row['concentration'],
            accepted_updates=row['accepted_steps'], cumulative_accepted_updates=accepted,
            rejected_updates=len(row['rejected_kl']), cumulative_rejected_updates=rejected,
            max_accepted_kl=row.get('max_accepted_kl'),
            critic_explained_variance=row.get('critic_explained_variance'),
            critic_post_explained_variance=row.get('critic_post_explained_variance'),
            completed_skills=coverage.get('completed_skills'),
            active_full_coverage=coverage.get('active_full_coverage')))
    for fit_index, row in enumerate(discriminator):
        dev = row['after']['splits']['validation']
        d_rows.append(dict(variant=variant, stage=row['stage'], steps=row['steps'], phase=row['phase'],
            updates=row['updates'], cumulative_d_updates=row['total_d_updates'],
            passed=row['passed'], stop_reason=row['stop_reason'], score=row['after']['score'],
            validation_rank=dev['rank'], validation_loss=dev['loss']))
        start = row['total_d_updates']-row['updates']
        records = [('before', 0, row['before'])]
        records.extend(('raw', r['updates'], r['quality']) for r in row.get('trace', []))
        records.append(('selected', row['updates'], row['after']))
        for event, consumed, quality in records:
            for split, metric in quality['splits'].items():
                d_trace.append(dict(variant=variant, fit_index=fit_index, stage=row['stage'],
                    steps=row['steps'], phase=row['phase'], event=event, split=split,
                    cumulative_d_updates=start+consumed, within_fit_updates=consumed,
                    selected_local_update=row['selected_updates'] if event == 'selected' else None,
                    fit_stop_reason=row['stop_reason'], score=quality['score'], passed=quality['passed'],
                    real_accuracy=metric['real'], wrong_accuracy=metric['wrong'], rank=metric['rank'],
                    minimum_family_rank=min(metric['family_ranking'].values()),
                    reward_margin=metric['margin'], loss=metric['loss']))
    fields = ('status', 'stop_reason', 'stage', 'active_ids', 'trained_steps', 'elapsed_s',
              'learning_rate', 'concentration', 'd_updates', 'value_count', 'stages',
              'final_evaluation_complete', 'initial_policy_sha256', 'initial_discriminator_sha256')
    result = {k: summary.get(k) for k in fields}
    result.update(directory=str(directory), variant=variant,
        protocol=protocol.get('protocol'),
        provenance=dict(resolved_directory=str(directory.resolve()), directory_is_symlink=directory.is_symlink(),
                        protocol_source=str(directory/'protocol.json')),
        status=summary.get('status', 'initializing' if directory.exists() else 'not_started'),
        logged_ppo_steps=updates[-1]['steps'] if updates else 0,
        evaluation_steps=evaluations[-1]['steps'] if evaluations else None,
        evaluation_records=len(evaluations), ppo_blocks=len(updates),
        motor_evidence_available=bool(evaluations),
        accepted_updates=accepted, rejected_updates=rejected,
        discriminator_fit_calls=len(discriminator),
        logged_d_updates=sum(r['updates'] for r in discriminator),
        logged_total_d_updates=discriminator[-1]['total_d_updates'] if discriminator else 0,
        retention=retention, selections=selections(directory, summary, evaluations, warnings, groups),
        events=summary.get('events', []),
        stage_a_retention_baseline=grouped(summary['stage_a_retention_baseline'], groups)
            if summary.get('stage_a_retention_baseline') else None)
    return result, progress, cases, drift, update_rows, d_rows, d_trace


def final_tables(root, runs, warnings, groups):
    aggregates, cases = [], []
    for variant, run in runs.items():
        for stage in run.get('stages') or {}:
            for name in ('best', 'best_pass', 'last'):
                directory = root/variant/stage
                final = read_json(directory/(name+'_evaluation.json'), warnings)
                records = []
                if final:
                    records.append((dict(mode='mean', seed=None, steps=final['steps']), final['panels']))
                for sampled_row in read_jsonl(directory/(name+'_sampled.jsonl'), warnings):
                    records.append((dict(mode='sampled', seed=sampled_row['seed'],
                        steps=final['steps'] if final else None), sampled_row['panels']))
                for descriptor, panels in records:
                    base = dict(variant=variant, stage=stage, checkpoint=name, **descriptor)
                    for split, split_groups in grouped(panels, groups).items():
                        for group, metric in split_groups.items():
                            aggregates.append(dict(**base, split=split, group=group, **metric))
                        for case in panels[split]['cases']:
                            identifier = global_id(case)
                            cases.append(dict(**base, split=split, global_id=identifier,
                                group='old5' if identifier in groups['old5'] else 'new5',
                                name=case['skill']['name'], passed=case['passed'], failed=case['failed'],
                                q_rmse_mm=case['position_rmse_m']*1000,
                                v_rmse_mm_s=case['velocity_rmse_m_s']*1000,
                                compatibility=case['compatibility'], coverage=case['coverage']))
    return aggregates, cases


def plot(output, runs, progress, cases, drift, updates, discriminator, discriminator_trace, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'incremental': '#1565c0', 'control': '#df7500'}
    figure, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    for row_index, group in enumerate(groups):
        for variant in VARIANTS:
            for split, style in (('train', ':'), ('validation', '-')):
                rows = [r for r in progress if r['variant'] == variant and r['split'] == split and r['group'] == group]
                for col, field in enumerate(('mean_q_rmse_mm', 'passed')):
                    axes[row_index, col].plot([r['steps'] for r in rows], [r[field] for r in rows],
                        style, marker='.', color=colors[variant], label=variant+' '+split)
        axes[row_index, 0].set_title(group+': mean per-case q RMSE'); axes[row_index, 0].set_ylabel('mm')
        axes[row_index, 1].set_title(group+': simultaneous passes')
        axes[row_index, 1].set_ylim(-.2, len(groups[group])+.3)
    decorate(figure, axes.flat, runs, colors)
    figure.suptitle('CALM-INCREMENTAL-01: no new5/all10 values before expansion')
    save_figure(figure, output/'progress', plt)

    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for variant in VARIANTS:
        color = colors[variant]
        rows = [r for r in progress if r['variant'] == variant and r['split'] == 'validation' and r['group'] == 'old5']
        axes[0, 0].plot([r['steps'] for r in rows], [r['forgotten'] for r in rows], '.-', color=color, label=variant)
        for stage in dict.fromkeys(r['stage'] for r in drift if r['variant'] == variant):
            rows = [r for r in drift if r['variant'] == variant and r['stage'] == stage and r['global_id'] == groups['old5'][0]]
            if rows:
                axes[0, 1].plot([r['steps'] for r in rows], [r['mean_l2_delta'] for r in rows], '.-',
                    color=color, label=variant+' '+stage+' vs '+rows[0]['baseline_kind'])
        for ax, source, field in ((axes[1, 0], updates, 'cumulative_accepted_updates'),
                                  (axes[1, 1], discriminator, 'cumulative_d_updates')):
            rows = [r for r in source if r['variant'] == variant]
            ax.step([r['steps'] for r in rows], [r[field] for r in rows], where='post', color=color, label=variant)
    for ax, title in zip(axes.flat, ('Old5 ever passed, now failing (dev)', 'Old5 mean code drift; baseline changes explicitly',
                                    'Accepted PPO optimizer updates', 'D optimizer updates')):
        ax.set_title(title)
    axes[0, 0].set_ylim(-.2, 5.3)
    decorate(figure, axes.flat, runs, colors)
    save_figure(figure, output/'diagnostics', plt)

    figure, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for ax, variant in zip(axes, VARIANTS):
        rows = [r for r in cases if r['variant'] == variant and r['split'] == 'validation']
        ax.scatter([r['steps'] for r in rows], [groups['all10'].index(r['global_id']) for r in rows],
                   c=['#2e7d32' if r['passed'] else '#c62828' for r in rows], s=18, marker='s')
        ax.set_yticks(range(10), [str(i) for i in groups['all10']]); ax.set_ylim(9.5, -.5)
        ax.set_ylabel('Global skill ID'); ax.set_title(variant+': dev pass green / fail red; blank = not evaluated')
    decorate(figure, axes, runs, colors)
    save_figure(figure, output/'retention', plt)

    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    fields = ('rank', 'reward_margin', 'score', 'loss')
    for variant in VARIANTS:
        rows = [r for r in discriminator_trace if r['variant'] == variant and r['split'] == 'validation']
        for fit_index in dict.fromkeys(r['fit_index'] for r in rows):
            current = [r for r in rows if r['fit_index'] == fit_index]
            raw = [r for r in current if r['event'] != 'selected']
            selected = next(r for r in current if r['event'] == 'selected')
            for ax, field in zip(axes.flat, fields):
                ax.plot([r['cumulative_d_updates'] for r in raw], [r[field] for r in raw],
                    '.-', color=colors[variant], markersize=3,
                    label=variant+' raw updates' if fit_index == 0 else None)
                ax.plot([raw[-1]['cumulative_d_updates'], selected['cumulative_d_updates']],
                    [raw[-1][field], selected[field]], '--', color=colors[variant], alpha=.5)
                ax.scatter([selected['cumulative_d_updates']], [selected[field]], marker='x', s=45,
                    color=colors[variant], label=variant+' selected after fit' if fit_index == 0 else None)
    axes[0, 0].set_ylim(-.02, 1.05); axes[0, 0].axhline(.9, color='gray', ls=':', label='QA rank 0.9')
    axes[0, 1].set_yscale('symlog', linthresh=1e-6)
    axes[0, 1].axhline(.2, color='gray', ls=':', label='QA margin 0.2')
    axes[1, 0].axhline(1., color='gray', ls=':', label='QA score 1')
    for ax, title in zip(axes.flat, ('D dev pair ranking', 'D dev reward margin (symlog)',
                                    'D minimum normalized QA score', 'D dev classification loss')):
        ax.set_title(title); ax.set_xlabel('Lifetime consumed D optimizer updates')
        ax.grid(alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7)
    figure.suptitle('D recovery: raw within-fit progress and selected checkpoints; no motor result implied')
    figure.tight_layout(rect=(0, 0, 1, .97))
    save_figure(figure, output/'discriminator_trace', plt)


def decorate(figure, axes, runs, colors):
    for ax in axes:
        ax.grid(alpha=.2); ax.set_xlabel('Lifetime physical transitions (no stage reset)')
        for variant, run in runs.items():
            for event in run['events']:
                if event['kind'] == 'phase':
                    ax.axvline(event['steps'], color=colors[variant], alpha=.16, linestyle=':')
                elif event['kind'] == 'expand_active_bank':
                    ax.axvline(event['steps'], color=colors[variant], alpha=.65, linestyle='--')
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7)
    figure.tight_layout(rect=(0, 0, 1, .97))


def save_figure(figure, path, plt):
    figure.savefig(path.with_suffix('.png'), dpi=150)
    figure.savefig(path.with_suffix('.svg'))
    plt.close(figure)


def run(root, output):
    warnings, runs = [], {}
    groups, protocol_sources = repertoire(root, warnings)
    common_control = read_json(root/'common_control.json', warnings)
    tables = {name: [] for name in ('evaluations', 'cases', 'code_drift', 'updates', 'discriminator', 'discriminator_trace')}
    for variant in VARIANTS:
        result, *rows = collect(root/variant, variant, warnings, groups)
        runs[variant] = result
        for name, data in zip(tables, rows):
            tables[name].extend(data)
    # Match the group as well as cumulative cost: stage-A five skills are never
    # compared to all ten under the same aggregate label.
    keys = [{(r['steps'], r['split'], r['group']) for r in tables['evaluations'] if r['variant'] == v}
            for v in VARIANTS]
    common = keys[0] & keys[1]
    hashes = {}
    for field in ('initial_policy_sha256', 'initial_discriminator_sha256'):
        values = {v: runs[v].get(field) for v in VARIANTS}
        hashes[field] = dict(values=values, match=len(set(values.values())) == 1 if all(values.values()) else None)
    final_rows, final_cases = final_tables(root, runs, warnings, groups)
    report = dict(generated_at=datetime.now(timezone.utc).isoformat(), root=str(root), runs=runs,
        common_control=common_control,
        repertoire=dict(groups=groups, protocol_sources=protocol_sources),
        initial_hashes=hashes, warnings=warnings,
        common_comparisons=[dict(steps=s, split=t, group=g) for s, t, g in sorted(common)],
        notes=[
            'All steps and optimizer costs are cumulative across stages; stage_steps is descriptive only.',
            'M is the mean of per-case q RMSE in mm; acceptance is copied from recorded passed, never recomputed.',
            'All10 is absent until all ten cases were evaluated; all_active has five cases in stage A.',
            'Ever-pass is a historical union, not simultaneous mastery. Lost/gained use adjacent evaluations.',
            'Code drift changes reference at expansion; absolute code drift does not prove a change of skill semantics.',
            'Final test is read only if already written by the runner after motor selection.',
            'Sampled statistics describe action seeds of one trained policy, not training-seed uncertainty.',
            'Phase boundaries are dotted and expansion dashed; boundary events are preserved in JSON.',
            'Partial files are skipped with warnings; summary and append-only logs may be one write apart.',
            'A new5/control comparison is unavailable before incremental expansion; no missing results are treated as zero.',
            'With no motor evaluation, retention and curriculum success are unmeasured, even if D reaches a plateau.',
            'D trace uses consumed lifetime optimizer updates; selected markers can roll back to an earlier local update.',
            'Run provenance records resolved directories and symlinks; common_control metadata describes reuse, not an independent training seed.',
        ])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'report.json', report)
    for name, rows in tables.items():
        write_csv(output/(name+'.csv'), rows)
    write_csv(output/'common_evaluations.csv', [r for r in tables['evaluations']
              if (r['steps'], r['split'], r['group']) in common])
    write_csv(output/'final_evaluations.csv', final_rows)
    write_csv(output/'final_cases.csv', final_cases)
    plot(output, runs, *tables.values(), groups)
    print(json.dumps(dict(output=str(output), runs={v: {k: r.get(k) for k in
        ('status', 'stage', 'trained_steps', 'logged_ppo_steps', 'evaluation_steps', 'logged_total_d_updates')}
        for v, r in runs.items()}, warnings=warnings), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/calm_incremental'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.root, args.output or args.root/'report')
