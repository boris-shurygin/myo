"""Restore the historical cold-start preparation before normalized consolidation.

Existing source-pinned trainers own all learning and serialization. This driver
records their full lineage, bounded D recovery, and the handoff to staged PPO.
"""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from myo.calm_training_protocol import Progress
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_coverage import CoverageSettings, transfer_coverage
from myo.vertical_calm_exploration import ExplorationSettings, transfer_exploration
from myo.vertical_calm_gate import transfer_gate, save_gate, load_gate
from myo.vertical_calm_curriculum import transfer_curriculum, save_curriculum, load_curriculum
from myo.vertical_calm_value import transfer_value, ValueSettings
from train_vertical_calm_quality import load_quality, save_quality
import train_calm_staged as staged


def set_lr(model, limit):
    model.learning_rate = min(float(model.learning_rate), limit)
    model._setup_lr_schedule()
    for group in model.policy.optimizer.param_groups:
        group['lr'] = float(model.learning_rate)


def prepare_shape(source, target):
    model, env, _ = load_quality(source, resume=True)
    env = transfer_coverage(model, env, CoverageSettings(maximum_d_updates=8192))
    env = transfer_exploration(model, env, ExplorationSettings(True, 81.))
    env = transfer_gate(model, env); set_lr(model, 3e-5)
    save_gate(model, env, target); model.get_env().close()


def prepare_canonical(source, target):
    model, env, _ = load_gate(source, resume=True)
    model.exploration_settings = replace(model.exploration_settings, concentration_multiplier=729.)
    env.exploration = model.exploration_settings; model.install_exploration()
    env = transfer_curriculum(model, env, 0); set_lr(model, 1.5e-5)
    save_curriculum(model, env, target); model.get_env().close()


def prepare_normalized(source, target, seed, lineage):
    model, env, _ = load_curriculum(source, resume=True)
    env = transfer_value(model, env, ValueSettings(True)); set_lr(model, 7.5e-6)
    state = dict(protocol=staged.protocol(), seed=seed, phase='refine',
                 phase_start=model.num_timesteps, progress=Progress().state(), events=[],
                 d_recoveries=0, best_key=None, best_steps=None, best_skills=7,
                 stop_reason=None, cold_start_lineage=copy.deepcopy(lineage))
    staged.save(model, env, state, target); model.get_env().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    scripts = Path(__file__).parent
    manifest = dict(status='running', seed=args.seed, origin='fresh historical quality trainer',
                    driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    stages=[], final_test_opened=False)
    journal = args.output/'summary.json'

    def record(phase, checkpoint, summary=None):
        meta = json.loads(Path(str(checkpoint)+'.metadata.json').read_text())
        manifest['stages'].append(dict(phase=phase, checkpoint=str(checkpoint),
            sha256=meta['checkpoint_sha256'], trained_steps=meta['trained_steps'],
            stop_reason=summary.get('stop_reason') if summary else 'explicit_transfer'))
        manifest.update(phase=phase, trained_steps=meta['trained_steps'])
        write_json(journal, manifest)
        print(phase, meta['trained_steps'], summary.get('stop_reason') if summary else 'transfer', flush=True)

    def child(script, flags, output):
        log = Path(str(output)+'.log')
        manifest['active_child'] = dict(script=script, output=str(output), log=str(log))
        write_json(journal, manifest)
        with log.open('w') as stream:
            subprocess.run([sys.executable, str(scripts/script), *map(str, flags), '--output', str(output)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        summary = json.loads((output/'summary.json').read_text())
        checkpoint = output/'last.zip'
        record(script, checkpoint, summary)
        return checkpoint, summary

    def recover(source, phase, attempt, loader, writer):
        model, env, _ = loader(source, resume=True)
        if phase == 'warm':
            fitted = model.fit_discriminator()
        else:
            fitted = model.fit_discriminator(minimum_updates=32)
        target = args.output/f'{phase}_recovery_{attempt}.zip'
        writer(model, env, target); model.get_env().close()
        write_json(args.output/f'{phase}_recovery_{attempt}.json', fitted)
        record(phase+'_D_only', target, dict(stop_reason='quality_reached' if fitted['passed'] else 'quality_failure'))
        return target, fitted['passed']

    def failed(phase):
        manifest.update(status='complete', stop_reason=phase+'_quality_failure')
        write_json(journal, manifest)

    checkpoint = None; steps = 0; segment = 0; recoveries = 0
    while steps < 32768:
        flags = ['--seed', args.seed, '--steps', 32768-steps, '--max-d-updates', 8192,
                 '--plateau-checks', 256, '--consecutive-passes', 1]
        if checkpoint:
            flags += ['--resume', checkpoint]
        checkpoint, summary = child('train_vertical_calm_quality.py', flags, args.output/f'warm_{segment}')
        steps = summary['trained_steps']; segment += 1
        if summary['stop_reason'] != 'step_budget':
            if recoveries >= 3:
                failed('warm'); return
            recoveries += 1
            checkpoint, passed = recover(checkpoint, 'warm', recoveries, load_quality, save_quality)
            if not passed:
                failed('warm'); return

    target = args.output/'shape_initial.zip'; prepare_shape(checkpoint, target); record('shape_transfer', target)
    checkpoint = target; segment = 0; recoveries = 0
    while steps < 65536:
        model, env, _ = load_gate(checkpoint, resume=True); lr = float(model.learning_rate); model.get_env().close()
        flags = ['--resume', checkpoint, '--aligned-reset', '--concentration', 81,
                 '--calibrated-gate', '--learning-rate', lr, '--steps', 65536-steps]
        checkpoint, summary = child('train_vertical_calm_exploration.py', flags, args.output/f'shape_{segment}')
        steps = summary['trained_steps']; segment += 1
        if summary['stop_reason'] != 'step_budget':
            if recoveries >= 3:
                failed('shape'); return
            recoveries += 1
            checkpoint, passed = recover(checkpoint, 'shape', recoveries, load_gate, save_gate)
            if not passed:
                failed('shape'); return

    target = args.output/'canonical_initial.zip'; prepare_canonical(checkpoint, target); record('canonical_transfer', target)
    checkpoint = target; segment = 0; recoveries = 0; start = steps; progress = Progress()
    while True:
        flags = ['--resume', checkpoint, '--steps', 8192]
        checkpoint, summary = child('train_calm_curriculum.py', flags, args.output/f'canonical_{segment}')
        steps = summary['trained_steps']; segment += 1
        progress.observe(summary['initial_validation'], initial=True)
        for row in summary['history']:
            if 'validation' in row:
                progress.observe(row['validation'])
        manifest['canonical_progress'] = progress.state(); write_json(journal, manifest)
        if summary['stop_reason'] not in ('step_budget', 'stage_ready'):
            if recoveries >= 3:
                failed('canonical'); return
            recoveries += 1
            checkpoint, passed = recover(checkpoint, 'canonical', recoveries, load_curriculum, save_curriculum)
            if not passed:
                failed('canonical'); return
        elif summary['stop_reason'] == 'stage_ready' or progress.ready_streak >= 2:
            break
        elif steps-start >= 32768 and progress.stale >= 4:
            # The planned next strategy is normalized, lower-LR consolidation,
            # not a claim that the unnormalized repertoire has succeeded.
            manifest['canonical_exit'] = 'measured_plateau'; break

    target = args.output/'normalized_initial.zip'
    prepare_normalized(checkpoint, target, args.seed, manifest['stages']); record('normalized_transfer', target)
    checkpoint, summary = child('train_calm_staged.py', ['--resume', target], args.output/'normalized')
    manifest.update(status='complete', stop_reason=summary['stop_reason'], trained_steps=summary['trained_steps'])
    write_json(journal, manifest)


if __name__ == '__main__':
    main()
