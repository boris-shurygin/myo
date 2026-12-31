"""Continue finite short skills with aggregate plateau and the planned smaller LR."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_acceleration_short_finite as experiment
from myo.acceleration_fraction_recovery import RecoveryMonitor
from myo.train_vertical_ppo import write_json
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.vertical_motion_ppo import parameter_hash


SCHEMA = 'myo.acceleration_short_refine.v1'


class Capture(BaseCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model,self.model.study)

    def _on_step(self):
        info=self.locals['infos'][0]
        if info['reward_scored']:
            self.model.pending_h.append(info['amp_history'].copy())
            self.model.pending_r.append(info['amp_reference'].copy())
        return True


def key(panel):
    return [-panel['failures'],-panel['normalized_profile_mse']]


def observe(study, panels):
    improved = False
    for split, panel in panels.items():
        value = panel['normalized_profile_mse']
        old = study['records'].get(split)
        if old is None or panel['failures'] < old['failures'] or (
                panel['failures'] == old['failures'] and value <= .98*old['mse']):
            study['records'][split] = dict(failures=panel['failures'], mse=value)
            improved = True
    study['stale'] = 0 if improved else study['stale']+1
    return improved


def plateau(study, fresh):
    return fresh >= study['protocol']['minimum_fresh_steps'] and study['stale'] >= study['protocol']['patience']


def optimizer_state_hash(optimizer):
    digest = hashlib.sha256()
    for index, state in optimizer.state_dict()['state'].items():
        digest.update(str(index).encode())
        for name, value in sorted(state.items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes() if torch.is_tensor(value) else repr(value).encode())
    return digest.hexdigest()


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); started = time.monotonic()
    runner_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    protocol = dict(schema=SCHEMA, runner_sha256=runner_sha, learning_rate=7.5e-6,
        lr_backoff_source_sha256=hashlib.sha256(Path(backoff_rejected_rollout.__code__.co_filename).read_bytes()).hexdigest(),
        minimum_fresh_steps=args.minimum_fresh_steps, patience=args.patience,
        evaluate_every=8192, maximum_total_steps=args.maximum_steps, d_updates=args.d_updates,
        plateau='2% cumulative aggregate train OR dev normalized profile MSE improvement, not individual cases',
        selection='dev failures, then aggregate normalized profile MSE; global and trained candidates separate')
    model, env, meta = experiment.load(args.resume or args.parent, resume=True)
    if args.resume:
        study = model.study
        if study.get('protocol') != protocol or study.get('schema') != SCHEMA:
            raise ValueError('Refinement runner/protocol mismatch')
        recovery = RecoveryMonitor(**study['d_recovery']); started -= study['elapsed_s']
        prior = Path(study['best_checkpoint']); trained = Path(study['best_trained_checkpoint'])
    else:
        previous = copy.deepcopy(model.study)
        before = dict(policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator),
            rmsprop=optimizer_state_hash(model.policy.optimizer), adam=optimizer_state_hash(model.disc_optimizer))
        state, phase, time_s = env.physical.state().copy(), env.phase, env.physical.time
        old_lr = float(model.learning_rate)
        model.learning_rate = protocol['learning_rate']; model._setup_lr_schedule()
        for group in model.policy.optimizer.param_groups:
            group['lr'] = protocol['learning_rate']
        after = dict(policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator),
            rmsprop=optimizer_state_hash(model.policy.optimizer), adam=optimizer_state_hash(model.disc_optimizer))
        assert before == after, 'Refinement initialization reset learned state'
        np.testing.assert_array_equal(state, env.physical.state())
        assert phase == env.phase and time_s == env.physical.time
        prior = Path(previous['best_checkpoint'])
        study = dict(schema=SCHEMA, status='running', phase='refine', protocol=protocol,
            entry_steps=model.num_timesteps, history=[], records={}, stale=0, confirmations=0,
            stop_reason=None, elapsed_s=0., total_d_updates=previous['total_d_updates'], fresh_d_updates=0,
            cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS,0),
            torch_threads=1, test_opened=False, best_key=previous['best_key'], best_steps=previous['best_steps'],
            best_trained_key=None, best_trained_steps=model.num_timesteps,
            parent=dict(path=str(args.parent), sha256=meta['checkpoint_sha256'], steps=model.num_timesteps,
                old_phase=previous['phase'], old_phase_start=previous['phase_start'],
                old_lr=old_lr, new_lr=protocol['learning_rate'], invariant_hashes=before,
                reason='individual-case records masked aggregate stagnation and blocked planned refinement'))
        model.study = study; recovery = RecoveryMonitor(minimum_updates=131072)
        trained = None
    for path, target in ((prior,args.output/'best.zip'), (trained,args.output/'best_trained.zip')):
        if path is not None:
            shutil.copy2(path,target); shutil.copy2(Path(str(path)+'.metadata.json'),Path(str(target)+'.metadata.json'))
    study['best_checkpoint'] = str((args.output/'best.zip').resolve())
    study['best_trained_checkpoint'] = str((args.output/'best_trained.zip').resolve())
    source_dir=args.output/'sources'; source_dir.mkdir()
    hashes=experiment.contract(env,model.predictor_identity)['source_hashes'].copy()
    hashes[Path(__file__).name]=runner_sha
    hashes[Path(backoff_rejected_rollout.__code__.co_filename).name]=protocol['lr_backoff_source_sha256']
    for name in hashes:
        source=Path(experiment.__file__).parent/name
        if not source.exists(): source=Path(__file__).parent/name
        shutil.copy2(source,source_dir/name)
    write_json(source_dir/'manifest.json',hashes)
    write_json(args.output/'protocol.json',dict(protocol=protocol,parent=study.get('parent')))

    def persist(name='last.zip'):
        study.update(trained_steps=model.num_timesteps, fresh_steps=model.num_timesteps-study['entry_steps'],
                     elapsed_s=time.monotonic()-started,d_recovery=asdict(recovery))
        target=args.output/name; experiment.save(model,env,target)
        metadata_path=Path(str(target)+'.metadata.json'); metadata=json.loads(metadata_path.read_text())
        metadata['training_continuation']=dict(schema=SCHEMA,runner_sha256=runner_sha,protocol=protocol)
        write_json(metadata_path,metadata); write_json(args.output/'summary.json',study)

    if not args.resume:
        panels={split:experiment.evaluate(model,split,True) for split in ('train','validation')}
        observe(study,panels); study['best_trained_key']=key(panels['validation'])
        write_json(args.output/'entry_evaluation.json',panels)
        persist('best_trained.zip')
    persist('start.zip'); persist()
    while study['stop_reason'] is None:
        fit=model.fit_discriminator(maximum_updates=args.d_updates)
        study['total_d_updates']+=fit['updates']; study['fresh_d_updates']+=fit['updates']
        with (args.output/'discriminator.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps,**fit))+'\n')
        if not fit['quality']['passed']:
            if recovery.observe([fit]): study['stop_reason']='extended_discriminator_plateau'
            elif recovery.updates>=262144: study['stop_reason']='explicit_discriminator_recovery_budget'
            persist(); continue
        recovery=RecoveryMonitor(minimum_updates=131072)
        model.bind(env); model.learn(model.n_steps,reset_num_timesteps=False,callback=Capture())
        with (args.output/'updates.jsonl').open('a') as file:
            file.write(json.dumps(dict(steps=model.num_timesteps,**model.last_audit))+'\n')
        fresh=model.num_timesteps-study['entry_steps']
        if fresh%8192==0:
            panels={split:experiment.evaluate(model,split,True) for split in ('train','validation')}
            neutral=experiment.evaluate(model,'train',False,samples=True)
            observe(study,panels)
            row=dict(steps=model.num_timesteps,fresh_steps=fresh,panels=panels,neutral=neutral,stale=study['stale'])
            study['history'].append(row); write_json(args.output/f'evaluation_{model.num_timesteps:07d}.json',row)
            candidate=key(panels['validation'])
            if candidate>study['best_key']:
                study.update(best_key=candidate,best_steps=model.num_timesteps); persist('best.zip')
            if candidate>study['best_trained_key']:
                study.update(best_trained_key=candidate,best_trained_steps=model.num_timesteps); persist('best_trained.zip')
            ready=all(p['passed']==p['total'] and not p['failures'] for p in panels.values())
            study['confirmations']=study['confirmations']+1 if ready else 0
            print('EVAL',model.num_timesteps,'refine',
                {s:[p['passed'],p['total'],round(p['normalized_profile_mse'],4)] for s,p in panels.items()},
                'stale',study['stale'],flush=True)
            if study['confirmations']>=3: study['stop_reason']='all_train_development_three_times'
            elif plateau(study,fresh): study['stop_reason']='aggregate_acceleration_development_plateau'
        if args.maximum_steps and model.num_timesteps>=args.maximum_steps:
            study['stop_reason']='explicit_total_motor_budget'
        persist()
    study['status']='evaluating'; persist()
    for name,filename in (('selected','best.zip'),('trained','best_trained.zip'),('last','last.zip')):
        candidate,_,_=experiment.load(args.output/filename)
        panel={split:experiment.evaluate(candidate,split,True,samples=True)
               for split in ('train','validation','test')}
        write_json(args.output/f'{name}_evaluation.json',panel)
        write_json(args.output/f'{name}_sampled_evaluation.json',experiment.evaluate(candidate,'validation',True,
            samples=True,deterministic=False,seeds=(701,702,703,704)))
    study.update(status='complete',test_opened=True); persist()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--parent',type=Path); g.add_argument('--resume',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--minimum-fresh-steps',type=int,default=131072)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--maximum-steps',type=int,default=1048576)
    p.add_argument('--d-updates',type=int,default=16384)
    run(p.parse_args())
