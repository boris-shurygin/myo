"""Continue complete lower PPO across short, locally stalled D fits."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from myo.acceleration_fraction_recovery import RecoveryMonitor
from myo import acceleration_fraction_recovery as monitor_module


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve()
    runner = args.trainer.resolve() if args.trainer else script.with_name('train_acceleration_fraction.py')
    parent = args.resume.resolve()
    monitor = RecoveryMonitor(args.minimum_d_updates, args.patience)
    step = None
    state = dict(status='running', parent=str(parent), prior_d_updates=args.prior_d_updates,
        additional_d_updates=0, native_steps=None, active_segment=None, history=[],
        protocol=dict(trainer=str(runner), minimum_d_updates=args.minimum_d_updates, patience=args.patience,
            d_updates_per_fit=args.d_updates, bce_progress=.005, score_progress=.002,
            mean_score_progress=.0005),
        source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (script, runner, Path(monitor_module.__file__))},
        parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
        cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0))
    start = time.monotonic()
    sources = args.output/'sources'
    sources.mkdir()
    for path in (script, runner, Path(monitor_module.__file__)):
        (sources/path.name).write_bytes(path.read_bytes())

    def persist():
        state.update(elapsed_s=time.monotonic()-start, recovery=asdict(monitor))
        temporary = args.output/'progress.tmp'
        temporary.write_text(json.dumps(state, indent=2, allow_nan=False)+'\n')
        temporary.replace(args.output/'progress.json')

    def finish(reason):
        # Local runners keep their own best files. Select globally using only
        # their train/development key, including records from earlier segments.
        choices = []
        for item in state['history']:
            folder = Path(item['segment'])
            summary = json.loads((folder/'summary.json').read_text())
            if (folder/'best.zip').exists():
                choices.append((summary['best_key'], str(folder/'best.zip')))
        state.update(status='complete', stop_reason=reason)
        if choices:
            key, selected = max(choices, key=lambda choice: choice[0])
            state.update(status='evaluating', selected_checkpoint=selected, selected_key=key)
            persist()
            import torch
            from myo.train_vertical_ppo import write_json
            schema = json.loads(Path(selected+'.metadata.json').read_text())['contract']['schema']
            if schema == 'myo.acceleration_fraction.v1':
                from myo import vertical_acceleration_fraction as experiment
            elif schema == 'myo.acceleration_fraction_reward_ready.v1':
                from myo import vertical_acceleration_reward_ready as experiment
            else:
                raise ValueError('Unsupported final checkpoint schema')
            torch.set_num_threads(1)
            model, _, _ = experiment.load(selected)
            evaluation = {split: experiment.evaluate(model, split, True, samples=True)
                          for split in ('train', 'validation', 'test')}
            write_json(args.output/'selected_evaluation.json', evaluation)
            state['status'] = 'complete'
        persist()

    index = 0
    while True:
        segment = (args.output/f'segment_{index:03d}').resolve()
        state['active_segment'] = str(segment)
        persist()
        command = [sys.executable, str(runner), '--resume', str(parent),
                   '--output', str(segment), '--d-updates', str(args.d_updates)]
        print('START', index, 'parent', parent, flush=True)
        with (args.output/f'segment_{index:03d}.log').open('w') as output:
            child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            state['child_pid'] = child.pid
            persist()
            code = child.wait()
        if code:
            state.update(status='failed', stop_reason='native_runner_exit', returncode=code)
            persist()
            raise RuntimeError(f'Lower runner exited {code}; see {segment.name}.log')
        summary = json.loads((segment/'summary.json').read_text())
        fits = [json.loads(row) for row in (segment/'discriminator.jsonl').read_text().splitlines()]
        spent = sum(row['updates'] for row in fits)
        state['additional_d_updates'] += spent
        state['native_steps'] = summary['trained_steps']
        current = [fit for fit in fits if fit['steps'] == summary['trained_steps']]
        if step != summary['trained_steps']:
            step = summary['trained_steps']
            monitor = RecoveryMonitor(args.minimum_d_updates, args.patience)
        stopped = monitor.observe(current) if current else False
        row = dict(segment=str(segment), checkpoint=str(segment/'last.zip'),
            checkpoint_sha256=hashlib.sha256((segment/'last.zip').read_bytes()).hexdigest(),
            native_steps=step, d_updates=spent, native_stop_reason=summary['stop_reason'],
            recovery=asdict(monitor), quality=fits[-1]['quality'])
        state['history'].append(row)
        print('END', index, 'native', step, 'D', spent, 'recovery', monitor.updates,
              'stale', monitor.stale, summary['stop_reason'], flush=True)
        if summary['stop_reason'] != 'discriminator_development_plateau':
            finish(summary['stop_reason']); return
        if stopped:
            finish('extended_discriminator_plateau'); return
        parent = segment/'last.zip'
        persist()
        index += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prior-d-updates', type=int, required=True)
    parser.add_argument('--trainer', type=Path)
    parser.add_argument('--d-updates', type=int, default=65536)
    parser.add_argument('--minimum-d-updates', type=int, default=32768)
    parser.add_argument('--patience', type=int, default=6)
    run(parser.parse_args())
