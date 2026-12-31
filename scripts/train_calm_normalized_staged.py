"""Historical phase coverage with value normalization from the first rollout."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import time

import torch

from myo.body_predictor import load_predictor
from myo.calm_training_protocol import Progress
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_quality import RewardQualityFailure
from myo import vertical_calm_preparation_value as preparation
from train_calm_historical_staged import set_lr
import train_calm_staged as staged


def protocol():
    return dict(schema='myo.calm_normalized_staged.v1',
                value_normalized_from_first_rollout=True,
                preparation_steps_per_phase=32768, max_recovery_incidents=3,
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__),Path(__file__).with_name('train_calm_historical_staged.py'))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); started = time.monotonic()
    if args.resume:
        model, env, _ = preparation.load(args.resume, resume=True)
        if model.preparation_protocol != protocol():
            raise ValueError('Preparation runner/source mismatch')
    else:
        predictor, _, identity = load_predictor(args.predictor)
        model, env = preparation.fresh(predictor, identity, seed=args.seed)
        model.preparation_protocol = protocol(); model.preparation_recoveries = 0
        model.preparation_phase_start = 0
    history = []
    summary = dict(status='running', protocol=protocol(), initial_steps=model.num_timesteps,
                   phase=model.preparation_phase, history=history, events=[], final_test_opened=False)

    def persist(name='last.zip'):
        preparation.save(model, env, args.output/name)
        summary.update(trained_steps=model.num_timesteps, phase=model.preparation_phase,
                       value_count=int(model.policy.value_net.count), elapsed_s=time.monotonic()-started)
        write_json(args.output/'summary.json', summary)

    def recover(failed):
        if model.preparation_recoveries >= 3:
            return failed
        model.preparation_recoveries += 1
        preparation.save(model, env, args.output/f'd_failure_{model.num_timesteps}.zip')
        fitted = model.fit_discriminator()
        summary['events'].append(dict(kind='D_only_recovery', steps=model.num_timesteps,
                                      phase=model.preparation_phase, failed=failed, result=fitted))
        model.last_quality = fitted
        return fitted

    summary.update(trained_steps=model.num_timesteps,value_count=int(model.policy.value_net.count))
    write_json(args.output/'summary.json',summary)
    existing = preparation.quality(model) if args.resume else None
    bootstrap = (dict(passed=True,updates=0,after=existing,stop_reason='saved_quality')
                 if existing is not None and existing['passed'] else model.fit_discriminator())
    if not bootstrap['passed']:
        bootstrap = recover(bootstrap)
    model.last_quality = bootstrap; summary['bootstrap'] = bootstrap
    persist('initial.zip')
    stop = None if bootstrap['passed'] else 'bootstrap_quality_failure'
    while stop is None:
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            if not recover(model.last_quality)['passed']:
                stop = 'discriminator_quality_failure'
        if int(model.policy.value_net.count) != model.num_timesteps:
            raise RuntimeError('Train-return statistics lost across preparation phases')
        row = dict(steps=model.num_timesteps, phase=model.preparation_phase,
                   learning_rate=float(model.learning_rate), value_count=int(model.policy.value_net.count),
                   ppo=model.last_audit, quality=model.last_quality)
        history.append(row)
        if model.num_timesteps % 8192 == 0 or stop:
            print('steps',model.num_timesteps,model.preparation_phase,'value_count',row['value_count'],
                  'D',model.last_quality['passed'],'stop',stop,flush=True)
        persist()
        if not stop and model.num_timesteps-model.preparation_phase_start >= 32768:
            if model.preparation_phase == 'warm':
                persist('warm_end.zip')
                env = preparation.shape(model, env); set_lr(model,3e-5)
                model.preparation_phase_start = model.num_timesteps; model.preparation_recoveries = 0
                bootstrap = model.fit_discriminator(minimum_updates=512)
                if not bootstrap['passed']:
                    bootstrap = recover(bootstrap)
                model.last_quality = bootstrap
                summary['events'].append(dict(kind='shape_transfer', steps=model.num_timesteps, bootstrap=bootstrap))
                persist('shape_initial.zip')
                if not bootstrap['passed']:
                    stop = 'shape_quality_failure'
            else:
                persist('shape_end.zip')
                env = preparation.canonical(model, env)
                env = staged.apply_phase(model, env, 'acquire')
                state = dict(protocol=staged.protocol(), seed=model.seed, phase='acquire',
                             phase_start=model.num_timesteps, progress=Progress().state(), events=[],
                             d_recoveries=0,best_key=None,best_steps=None,best_skills=7,stop_reason=None,
                             normalized_preparation=dict(protocol=protocol(), transitions=model.num_timesteps,
                                                         value_count=int(model.policy.value_net.count)))
                target = args.output/'canonical_initial.zip'; staged.save(model,env,state,target)
                model.get_env().close()
                summary.update(status='controller_running', phase='canonical', checkpoint=str(target))
                write_json(args.output/'summary.json',summary)
                with (args.output/'controller.log').open('w') as stream:
                    subprocess.run([sys.executable,str(Path(__file__).with_name('train_calm_staged.py')),
                                    '--resume',str(target),'--output',str(args.output/'controller')],
                                   stdout=stream,stderr=subprocess.STDOUT,check=True)
                import json
                final = json.loads((args.output/'controller/summary.json').read_text())
                summary.update(status='complete',stop_reason=final['stop_reason'],trained_steps=final['trained_steps'])
                write_json(args.output/'summary.json',summary)
                return
    summary.update(status='complete',stop_reason=stop)
    persist(); model.get_env().close()


if __name__ == '__main__':
    main()
