"""Wait for lower selection, then run both matched upper arms sequentially."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from myo.train_vertical_ppo import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lower-run', type=Path, default=Path('runs/calm_expanded/seed0'))
    parser.add_argument('--output', type=Path, default=Path('runs/calm_expanded/upper_study'))
    parser.add_argument('--resume-study', action='store_true')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=args.resume_study)
    state = dict(status='waiting_for_lower', arms=[])
    if args.resume_study:
        prior = json.loads((args.output/'summary.json').read_text())
        state['previous_attempts'] = prior.get('previous_attempts', [])+prior.get('arms', [])
    write_json(args.output/'summary.json', state)
    while True:
        path = args.lower_run/'summary.json'
        try:
            summary = json.loads(path.read_text()) if path.exists() else {}
        except json.JSONDecodeError:
            summary = {}  # writer is replacing the small progress document
        if summary.get('status') == 'complete':
            if str(summary.get('stop_reason', '')).startswith('discriminator_'):
                state.update(status='lower_not_ready', lower_stop=summary['stop_reason'])
                write_json(args.output/'summary.json', state)
                return
            if not (args.lower_run/'best.zip').exists():
                state.update(status='lower_not_available', lower_stop=summary.get('stop_reason'))
                write_json(args.output/'summary.json', state)
                return
            if summary.get('final_test_opened'):
                break
        time.sleep(10)
    state.update(status='running', lower_stop=summary['stop_reason'], lower_selected_steps=summary['selected_steps'])
    write_json(args.output/'summary.json', state)
    for name, path, old in (
        ('expanded50', args.lower_run/'best.zip', False),
        ('original9', Path('runs/calm_staged_normalized_extended/seed0/controller/best.zip'), True),
    ):
        target = args.output/name
        report_path = target/'summary.json'
        if args.resume_study and report_path.exists():
            completed = json.loads(report_path.read_text())
            if completed.get('status') != 'complete' or not completed.get('test_opened'):
                raise RuntimeError(f'Incomplete arm needs explicit checkpoint/report recovery: {target}')
            state['arms'].append(dict(name=name, returncode=0, status='complete',
                execution='existing_finalized_checkpoint', elapsed_s=completed['elapsed_s'],
                stop_reason=completed['stop_reason'], trained_steps=completed['trained_steps'],
                selected_steps=completed['selected_steps']))
            write_json(args.output/'summary.json', state)
            continue
        command = [sys.executable, str(Path(__file__).with_name('train_repertoire_upper.py')),
                   '--lower', str(path), '--output', str(target)]
        if old:
            command.append('--old')
        print('starting', name, flush=True)
        started = time.monotonic()
        with (args.output/f'{name}.log').open('w') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        row = dict(name=name, returncode=result.returncode, elapsed_s=time.monotonic()-started)
        if (target/'summary.json').exists():
            report = json.loads((target/'summary.json').read_text())
            row.update(status=report['status'], stop_reason=report.get('stop_reason'),
                       trained_steps=report.get('trained_steps'), selected_steps=report.get('selected_steps'))
        state['arms'].append(row); write_json(args.output/'summary.json', state)
        if result.returncode:
            state.update(status='upper_execution_failure', failed_arm=name)
            write_json(args.output/'summary.json', state)
            return
    state['status'] = 'complete'; write_json(args.output/'summary.json', state)


if __name__ == '__main__':
    main()
