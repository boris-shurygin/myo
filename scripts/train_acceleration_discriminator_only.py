"""Run the fixed-budget D-only checks from ACC-D-LS-02; never run PPO."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import torch

from myo import acceleration_discriminator_training as experiment
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash
from scripts import audit_acceleration_final_ranking as audit


def evaluate(trainer, panel):
    model = trainer.model
    audit.grade(model, panel['trajectories']+panel['branches'])
    result = audit.summarize(panel['trajectories'])
    branches = audit.grade_branches(panel['branches'], panel['pairs'])
    controls = {r['name']: {k: r[k] for k in ('normalized_profile_mse', 'discounted_return')}
                for r in panel['trajectories'] if r['family'] == 'control'}
    return dict(additional_d_updates=trainer.updates, monitor=trainer.measure(),
                synthetic_qa=model.quality(), ranking=result,
                local_pairs_correct=sum(p['matched_order_correct'] for p in branches),
                local_pairs_total=len(branches), local_pairs=branches, controls=controls,
                policy_sha256=parameter_hash(model.policy),
                discriminator_sha256=parameter_hash(model.discriminator))


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    if args.resume:
        trainer, _ = experiment.load(args.resume)
        if trainer.updates >= experiment.PROTOCOL['additional_updates']:
            raise ValueError('This diagnostic run is already complete')
    else:
        model, _, metadata = experiment.parent.load(args.parent, resume=True)
        trainer = experiment.DiscriminatorTraining(model, args.parent, metadata)
    raw = json.loads(args.panel.read_text())
    report = dict(study=experiment.PROTOCOL, parent=trainer.parent_path,
        parent_sha256=trainer.parent_metadata['checkpoint_sha256'],
        parent_motor_steps=trainer.motor_steps, parent_discriminator_updates=trainer.model.study['total_d_updates'],
        source_sha256=experiment.sources(), physical_panel=str(args.panel),
        physical_panel_sha256=experiment.sha256(args.panel),
        cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0), threads=1,
        status='running', history=[], ppo_updates=0)
    if args.resume:
        prior = json.loads((args.resume.parent/'summary.json').read_text())
        assert prior['parent_sha256'] == report['parent_sha256']
        assert prior['physical_panel_sha256'] == report['physical_panel_sha256']
        report['history'] = [h for h in prior['history'] if h['additional_d_updates'] <= trainer.updates]
        report['resume_parent'] = str(args.resume)
        started -= prior['elapsed_s']
    for path in (Path(__file__), Path(experiment.__file__),
                 Path('docs/acceleration-discriminator-training-protocol.md')):
        shutil.copy2(path, args.output/path.name)
    write_json(args.output/'protocol.json', report)
    pair_source = json.loads((args.panel.parent/'summary.json').read_text())['branches']
    panel = dict(trajectories=raw['trajectories'], branches=raw['branches'],
                 pairs=[{k: p[k] for k in ('time_ms', 'muscle', 'minus', 'plus')} for p in pair_source])

    def persist():
        trainer.verify_frozen()
        report.update(elapsed_s=time.monotonic()-started,
                      additional_d_updates=trainer.updates, replay_sha256=trainer.replay_hash,
                      policy_sha256=trainer.policy_hash)
        write_json(args.output/'summary.json', report)

    def snapshot():
        row = evaluate(trainer, panel)
        report['history'].append(row)
        write_json(args.output/f'evaluation_{trainer.updates:07d}.json', row)
        trainer.save(args.output/f'd_{trainer.updates:07d}.pt')
        persist()
        print('EVAL', Path(trainer.parent_path).stem, trainer.updates,
              'J', round(row['monitor']['objective'], 6),
              'profile rank', round(row['ranking']['all']['profile']['all']['fraction'], 4),
              'near rank', round(row['ranking']['all']['phase_pooled']['near']['fraction'], 4),
              'mean near', round(row['ranking']['mean']['phase_pooled']['near']['fraction'], 4),
              'QA', row['synthetic_qa']['passed'], flush=True)

    if not report['history']:
        snapshot()
    while trainer.updates < experiment.PROTOCOL['additional_updates']:
        train = trainer.step()
        if trainer.updates % 1024 == 0:
            with (args.output/'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(update=trainer.updates, train=train,
                                            monitor=trainer.measure()))+'\n')
            print('D', Path(trainer.parent_path).stem, trainer.updates, flush=True)
        if trainer.updates in experiment.PROTOCOL['slices']:
            snapshot()
    report.update(status='complete', stop_reason='diagnostic_budget_complete',
                  weights_frozen_verified=True,
                  parent_checkpoint_unchanged=experiment.sha256(trainer.parent_path)==report['parent_sha256'])
    persist()
    trainer.model.get_env().close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path('runs/acceleration_least_squares/ACC-LS01/ready.zip'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--panel', type=Path,
        default=Path('runs/acceleration_least_squares/final_ranking_v1_checked/trajectories.json'))
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
