"""Matched fresh7 versus fresh9 repertoire acquisition; fixed wide exploration."""
import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from evaluate_calm_lower_clips import evaluate_clips
from train_calm_tempo_joint import fresh
from myo.body_predictor import load_predictor
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_curriculum import configure_curriculum, curriculum_bank
from myo.vertical_calm_exploration import ExplorationSettings
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_tempo import tempo_bank, load_tempo, save_tempo
from myo.vertical_calm_value import ValueEnv, ValuePPO, load_value, save_value
from myo.vertical_motion_ppo import parameter_hash


@dataclass(frozen=True)
class Settings:
    skills: int
    seed: int = 0
    learning_rate: float = 3e-5
    concentration: float = 1.
    budget: int = 131072


def initialize(predictor, identity, settings):
    model, env = fresh(predictor, identity, seed=settings.seed, learning_rate=settings.learning_rate)
    if settings.skills == 7:
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        previous = env
        env = ValueEnv(model.coverage_settings, model.exploration_settings, 0, model.value_settings)
        env.restore(previous.snapshot()); env.done = True
        model.__class__ = ValuePPO
        configure_curriculum(model, 0)
        model.set_env(env, force_reset=True); model.bind(env); previous.close()
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    elif settings.skills != 9:
        raise ValueError('Only the matched7/9 arms are defined')
    model.exploration_settings = ExplorationSettings(True, settings.concentration)
    env.exploration = model.exploration_settings; model.install_exploration()
    assert model.num_timesteps == 0 and not model.policy.optimizer.state and not model.disc_optimizer.state
    model.repertoire_comparison = dict(settings=asdict(settings),
        initial_policy_sha256=parameter_hash(model.policy), initial_discriminator_sha256=parameter_hash(model.discriminator),
        initial_encoder_sha256=parameter_hash(model.policy.mlp_extractor.encoder),
        initial_predictor_sha256=parameter_hash(model.policy.mlp_extractor.predictor),
        initial_torch_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        initial_value_count=float(model.policy.value_net.count),
        initial_discriminator_mean=model.disc_mean.tolist(), initial_discriminator_std=model.disc_std.tolist())
    return model, env


def evaluate(model, skills):
    bank = curriculum_bank if skills == 7 else tempo_bank
    result = {}
    for split in ('train', 'validation'):
        r, traces = evaluate_clips(model, split, bank=bank(0, split))
        common = r['cases'][:7]
        r['common_passed'] = sum(c['phase_free_passed'] for c in common)
        r['common_rmse_mm'] = float(np.mean([c['position_rmse_mm'] for c in common]))
        r['fast_passed'] = sum(c['phase_free_passed'] for c in r['cases'][7:])
        for i, c in enumerate(r['cases']):
            if c['moving_clip']:
                a = traces[f'{split}_True_{i}_0']; task = c['task']
                sign = np.sign(task['end_m']-task['start_m'])
                c['peak_directional_speed_mm_s'] = float(np.max(sign*a[:, 2])*1000)
                mask = sign*(a[:, 1]-task['start_m']) >= .9*abs(task['end_m']-task['start_m'])
                c['first90_s'] = float(a[mask, 0][0]) if mask.any() else None
        result[split] = r
    return result


def source_contract():
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('train_calm_repertoire_ab.py', 'train_calm_tempo_joint.py', 'evaluate_calm_lower_clips.py')}


def rank(result):
    return (min(r['passed']/r['total'] for r in result.values()),
            sum(r['passed'] for r in result.values()), -result['validation']['common_rmse_mm'])


def save(model, env, path):
    writer = save_value if model.repertoire_comparison['settings']['skills'] == 7 else save_tempo
    writer(model, env, path)
    p = Path(str(path)+'.metadata.json'); meta = json.loads(p.read_text())
    meta['repertoire_comparison'] = copy.deepcopy(model.repertoire_comparison)
    p.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load(path, *, resume=False):
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    comparison = meta['repertoire_comparison']
    if comparison['sources'] != source_contract():
        raise ValueError('Matched repertoire runner source mismatch')
    loader = load_value if comparison['settings']['skills'] == 7 else load_tempo
    model, env, meta = loader(path, resume=resume)
    if model.repertoire_comparison != comparison:
        raise ValueError('Matched repertoire identity mismatch')
    return model, env, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skills', type=int, choices=(7, 9), required=True)
    p.add_argument('--budget', type=int, default=131072)
    p.add_argument('--predictor', type=Path, default=Path('runs/body_predictor/best.pt'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.budget <= 0 or args.budget % 8192:
        p.error('Budget must contain complete8192-transition blocks')
    args.output.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
    settings = Settings(args.skills, budget=args.budget); started = time.monotonic()
    if args.resume:
        model, env, parent = load(args.resume, resume=True)
        if model.repertoire_comparison['settings'] != asdict(settings):
            raise ValueError('Resume must preserve matched settings')
    else:
        predictor, _, identity = load_predictor(args.predictor)
        model, env = initialize(predictor, identity, settings)
        model.repertoire_comparison.update(sources=source_contract(), best_key=None, best_steps=None)
    comparison = model.repertoire_comparison
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    bootstrap = model.fit_discriminator(minimum_updates=model.coverage_settings.bootstrap_updates)
    initial = evaluate(model, settings.skills)
    summary = dict(status='running', settings=asdict(settings), initial_steps=model.num_timesteps,
        initialization=copy.deepcopy(comparison), bootstrap=bootstrap, initial_validation=initial, history=[],
        budget_rule='fixed equal native budgets; no early skill/policy-plateau stopping; D/numerical failure stops separately',
        value_normalized=model.value_settings.normalized, final_test_opened=False)
    if comparison['best_key'] is None and bootstrap['passed']:
        comparison.update(best_key=list(rank(initial)), best_steps=model.num_timesteps)
        save(model, env, args.output/'best.zip')
    elif args.resume and comparison['best_key'] is not None:
        source = args.resume if comparison['best_steps'] == model.num_timesteps else args.resume.parent/'best.zip'
        for suffix in ('', '.metadata.json'):
            shutil.copyfile(str(source)+suffix, str(args.output/'best.zip')+suffix)
    save(model, env, args.output/'initial.zip')
    stop = None if bootstrap['passed'] else 'bootstrap_quality_failure'
    print('bootstrap', bootstrap['passed'], 'initial', {s:r['passed'] for s,r in initial.items()}, flush=True)
    write_json(args.output/'summary.json', summary)
    while stop is None and model.num_timesteps < settings.budget:
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            stop = 'discriminator_quality_failure'
        assert fixed == parameter_hash(model.policy.mlp_extractor.predictor)
        row = dict(steps=model.num_timesteps, ppo=model.last_audit, quality=model.last_quality,
                   learning_rate=float(model.learning_rate))
        if model.num_timesteps % 8192 == 0 or stop:
            result = evaluate(model, settings.skills); row['validation'] = result
            if not stop and (comparison['best_key'] is None or rank(result) > tuple(comparison['best_key'])):
                comparison.update(best_key=list(rank(result)), best_steps=model.num_timesteps)
                save(model, env, args.output/'best.zip')
            print('steps', model.num_timesteps,
                  {s:(r['common_passed'], r['fast_passed'], round(r['common_rmse_mm'], 2)) for s,r in result.items()},
                  'stop', stop, flush=True)
        summary['history'].append(row)
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
        save(model, env, args.output/'last.zip'); write_json(args.output/'summary.json', summary)
    summary.update(status='complete', stop_reason=stop or 'matched_budget', trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started, predictor_unchanged=True,
                   best_steps=comparison['best_steps'], lr_backoffs=model.progress.get('lr_backoffs', []))
    save(model, env, args.output/'last.zip'); write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    main()
