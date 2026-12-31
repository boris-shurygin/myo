"""Collect actual PPO budgets and motor results, separately from D gate scores."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = []
    for directory in args.runs:
        summary = json.loads((directory/'summary.json').read_text())
        if summary['status'] != 'complete':
            raise ValueError(f'Incomplete run: {directory}')
        val = summary['validation']
        trace = summary['history']
        holds = [r for c in summary['known_holds']['cases'] for r in c['responses']]
        drift = [r['ppo']['encoder_code_drift_mean'] for r in trace]
        row = dict(run=directory.name, mode=summary['mode'], lr=summary['initial_learning_rate'],
            initial_steps=summary['initial_steps'], trained_steps=summary['trained_steps'],
            new_transitions=summary['trained_steps']-summary['initial_steps'],
            stop=summary['stop_reason'],
            d_updates=summary['bootstrap']['updates']+sum(r['quality']['updates'] for r in trace),
            accepted_ppo_steps=sum(r['ppo']['accepted_steps'] for r in trace),
            code_drift_mean=statistics.mean(drift) if drift else None,
            phase_pass=val['passed'], phase_free_pass=val['phase_free_passed'],
            tasks=val['total'], rmse_mm=val['mean_rmse_mm'], compatibility=val['mean_compatibility'],
            known_holds_pass=sum(r['passed'] for r in holds), known_holds_total=len(holds),
            elapsed_s=summary['elapsed_s'])
        audit_path = directory/'posthoc_audit.json'
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            metadata = json.loads((directory/'last.zip.metadata.json').read_text())
            if audit['checkpoint_sha256'] != metadata['checkpoint_sha256'] or not audit['source_weights_unchanged']:
                raise ValueError('Posthoc audit checkpoint changed')
            row.update(replay_compatible=audit['compatible_fraction'],
                       replay_reward_below_1e_3=audit['reward_below_1e_3_fraction'],
                       reference_acceptance=audit['new_reference_panel']['acceptance'],
                       reference_ranking=audit['new_reference_panel']['ranking'],
                       mean_execution_pass=audit['mean_execution']['passed'],
                       mean_execution_phase_free=audit['mean_execution']['phase_free_passed'])
        rows.append(row)
    args.output.mkdir(parents=True)
    (args.output/'summary.json').write_text(json.dumps(dict(rows=rows, final_test_opened=False,
        note='Separate continuation segments retain their actual budgets; do not count them as independent seeds'), indent=2)+'\n')
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (args.output/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
