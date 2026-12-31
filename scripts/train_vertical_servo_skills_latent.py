"""Controlled latent-size variant: same skill-servo study, code dimension2 (SS-ASE2)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch
import mujoco

from myo.vertical_servo_skills import (ROOT, CONFIG as BASE_CONFIG, SCHEDULE, ServoDataset, SkillTrainer,
    load_servo, replay_gate, evaluate, evaluation_panel, parameter_hash, sha256)


CONFIG = replace(BASE_CONFIG, latent_dim=2)


def make_trainer(dataset, model):
    trainer = SkillTrainer(dataset, model, CONFIG)
    if asdict(trainer.config) != asdict(CONFIG) or trainer.network.encoder.out_features != CONFIG.latent_dim:
        raise ValueError('Resolved config differs from the actual skill network')
    return trainer

def write(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def append(path, data):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(data, allow_nan=False)+'\n')


def compact(result):
    return {k:v for k,v in result.items() if k != 'codes' and not k.startswith('traces_')}


def observe(monitor, steps, result):
    rank = [result['failures'], result['metric']]
    anchor = monitor['anchor_rank']
    progress = rank[0]<anchor[0] or (rank[0]==anchor[0] and rank[1]<=.98*anchor[1])
    if progress:
        monitor['anchor_rank'] = rank
    monitor['stale'] = 0 if progress else monitor['stale']+1
    monitor['success_count'] = monitor['success_count']+1 if result['success'] else 0
    if monitor['success_count'] >= 2:
        return 'success'
    phase, elapsed = monitor['phase'], steps-monitor['phase_start']
    following = None
    if phase in ('discovery', 'consolidation') and elapsed >= 32768:
        following = {'discovery':'consolidation', 'consolidation':'acquisition'}[phase]
    elif phase == 'probe' and elapsed >= 8192:
        if not progress:
            return 'motor_plateau'
        following = 'post_probe'
    elif elapsed >= 32768 and monitor['stale'] >= 4:
        following = {'acquisition':'refinement', 'refinement':'probe'}.get(phase)
        if following is None:
            return 'motor_plateau'
    if following:
        monitor['phase'], monitor['phase_start'], monitor['stale'] = following, steps, 0
        monitor['events'].append(dict(steps=steps, phase=following))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/servo_skills/ase2')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--gate-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset, (model, _) = ServoDataset(), load_servo()
    if args.gate_only:
        result = replay_gate(dataset, model)
        write(args.output/'replay_gate.json', result)
        print(json.dumps({k:v for k,v in result.items() if k!='cases'}), flush=True)
        return
    gate = json.loads((args.output/'replay_gate.json').read_text())
    if (not gate['exact_bridge_replay'] or gate['lower_policy_sha256'] != parameter_hash(model.policy)
            or gate['dataset_sha256'] != dataset.sha
            or gate['bridge_source_sha256'] != sha256(ROOT/'src/myo/vertical_servo_skills.py')):
        raise ValueError('Pass bridge replay before skill PPO')
    protocol_file = ROOT/'docs/servo-skills-ase-latent-protocol.md'
    identity = sha256(protocol_file)
    trainer = make_trainer(dataset, model)
    panel = evaluation_panel(dataset)
    if args.resume:
        resolved = json.loads((args.output/'protocol.json').read_text())
        if identity != resolved['protocol_sha256'] or sha256(__file__) != resolved['runner_sha256']:
            raise ValueError('Study source/protocol changed on resume')
        monitor = trainer.load(args.resume, identity)
        for name in ('updates', 'evaluations'):
            journal = args.output/f'{name}.jsonl'
            if journal.exists() and json.loads(journal.read_text().splitlines()[-1])['steps']>trainer.steps:
                raise ValueError('Journal ahead of resume checkpoint')
    else:
        if (args.output/'protocol.json').exists():
            raise FileExistsError('Use --resume; do not overwrite a study')
        resolved = dict(study='SKILL-SERVO-ASE-01', version='1.2', config=asdict(CONFIG),
            schedule=SCHEDULE, contract=trainer.contract(), protocol_sha256=identity,
            runner_sha256=sha256(__file__), evaluation_threshold=panel['threshold'],
            evaluation_interval=8192, minimum_phase_steps=32768, probe_steps=8192,
            patience=4, significant_fraction=.02, motor_budget=None,
            python=platform.python_version(), versions=dict(torch=torch.__version__,
                numpy=np.__version__, mujoco=mujoco.__version__),
            cpu_affinity=sorted(os.sched_getaffinity(0)), threads=torch.get_num_threads(),
            started_utc=datetime.now(timezone.utc).isoformat())
        write(args.output/'protocol.json', resolved)
        (args.output/'protocol.snapshot.md').write_bytes(protocol_file.read_bytes())
        sources = args.output/'sources'; sources.mkdir()
        for name in resolved['contract']['sources']:
            shutil.copyfile(ROOT/'src/myo'/name, sources/name)
        shutil.copyfile(__file__, sources/Path(__file__).name)
        initial = evaluate(trainer, panel)
        append(args.output/'evaluations.jsonl', initial)
        monitor = dict(best_rank=[initial['failures'], initial['metric']], best_steps=0,
            anchor_rank=[initial['failures'], initial['metric']], stale=0, success_count=0,
            phase='discovery', phase_start=0, events=[], elapsed_s=0.)
        trainer.save(args.output/'best.pt', identity, monitor)
        trainer.save(args.output/'last.pt', identity, monitor)
        write(args.output/'best_validation.json', initial)
        print('INITIAL '+json.dumps(compact(initial)), flush=True)
    started, prior_elapsed, stop = time.monotonic(), monitor['elapsed_s'], None
    try:
        while stop is None:
            begin = time.monotonic(); batch = trainer.collect(); collected = time.monotonic()-begin
            begin = time.monotonic(); metrics = trainer.update(batch)
            metrics.update(collect_seconds=collected, update_seconds=time.monotonic()-begin,
                           phase=monitor['phase'], lower_decisions=4*trainer.steps)
            append(args.output/'updates.jsonl', metrics)
            print(json.dumps(metrics), flush=True)
            if trainer.steps%8192:
                continue
            result = evaluate(trainer, panel)
            result['phase'] = monitor['phase']
            append(args.output/'evaluations.jsonl', result)
            stop = observe(monitor, trainer.steps, result)
            trainer.set_phase(monitor['phase'])
            monitor['elapsed_s'] = prior_elapsed+time.monotonic()-started
            rank = [result['failures'], result['metric']]
            if rank < monitor['best_rank']:
                monitor['best_rank'], monitor['best_steps'] = rank, trainer.steps
                trainer.save(args.output/'best.pt', identity, monitor)
                write(args.output/'best_validation.json', result)
            trainer.save(args.output/'last.pt', identity, monitor)
            write(args.output/'last_validation.json', result)
            print('EVALUATION '+json.dumps(compact(result)), flush=True)
    except KeyboardInterrupt:
        stop = 'interrupted'
    except FloatingPointError as error:
        stop = 'numerical_failure'
        write(args.output/'failure.json', dict(steps=trainer.steps, error=str(error)))
    monitor['elapsed_s'] = prior_elapsed+time.monotonic()-started
    if parameter_hash(model.policy) != trainer.lower_hash:
        raise RuntimeError('Frozen lower was changed')
    trainer.save(args.output/'last.pt', identity, monitor)
    summary = dict(stop_reason=stop, steps=trainer.steps, lower_decisions=4*trainer.steps,
        optimizer_updates=trainer.updates, monitor=monitor,
        lower_unchanged=True, final_evaluation_complete=False)
    write(args.output/'summary.json', summary)
    if stop in ('success', 'motor_plateau'):
        test = evaluation_panel(dataset, 'test')
        for name in ('best', 'last'):
            trainer.load(args.output/f'{name}.pt', identity)
            result = dict(validation=evaluate(trainer,panel), test=evaluate(trainer,test),
                sampled_validation=[evaluate(trainer,panel,sampled_seed=s) for s in range(801,817)],
                sampled_test=[evaluate(trainer,test,sampled_seed=s) for s in range(801,817)])
            write(args.output/f'{name}_evaluation.json', result)
        summary['final_evaluation_complete'] = True
        write(args.output/'summary.json', summary)
    print(json.dumps(summary), flush=True)
    trainer.world.close()


if __name__ == '__main__':
    main()
