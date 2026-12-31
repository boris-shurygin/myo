"""ACC-LOWER-BASELINE-01: pinned optimization over the unchanged native task."""
import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_acceleration_native_single as native
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

SCHEMA = 'myo.acceleration_protocol_baseline.v1'
PHASES = {
    'discovery': (3e-4, 1.),
    'consolidation': (3e-5, 81.),
    'acquisition': (1.5e-5, 729.),
    'refinement': (7.5e-6, 729.),
    'probe': (7.5e-6, 81.),
    'post_probe': (7.5e-6, 81.),
}
PROTOCOL = dict(
    base='PPO-MUSCLE-1.0', study='ACC-LOWER-BASELINE-01', version='1.0', seed=0,
    reward_kind='discriminator', phases=PHASES, motor_budget=1048576,
    discriminator_budget=1048576, evaluation_interval=8192, minimum_phase_steps=32768,
    probe_steps=8192, patience=4, significant_fraction=.02, success_confirmations=2,
    rollout=1024, batch_size=128, epochs=10, gamma=.99, gae_lambda=.95,
    clip=.2, entropy=.001, value_coefficient=.5, max_grad_norm=.5, kl_limit=.03,
    optimizer=dict(name='RMSprop', alpha=.99, eps=1e-5, momentum=0., weight_decay=0.),
    normalized_advantage=True, normalized_value=True,
    kl_backoff=dict(factor=.5, floor=1e-7, trigger='whole rollout rejected'),
    discriminator_fit_budget=32768, recovery_budget=131072,
    recovery_minimum=32768, recovery_patience=6,
    recovery_progress=dict(score=.002, mean_score=.0005, relative_bce=.005),
    goal='one native witness, fixed q=v=0 and rate2/s, no explicit acceleration previews',
    success='profile and active NRMSE<=.3; waveform gain .75..1.25; no failures',
    selection='physical failures then normalized profile MSE; earliest tie',
    progress='cumulative aggregate 2% MSE record; preserved across phases and resume',
    sampled_seeds=list(range(801,817)), action_sampling='independent Beta per muscle and step',
)


@dataclass
class Monitor:
    phase: str = 'discovery'
    phase_start: int = 0
    stale: int = 0
    confirmations: int = 0
    anchor: float = float('inf')

    def observe(self, steps, panel):
        mse = panel['mean_profile_mse']
        improved = mse <= self.anchor*(1-PROTOCOL['significant_fraction'])
        if improved:
            self.anchor = mse
        self.stale = 0 if improved else self.stale+1
        passed = not panel['failures'] and panel['successes'] == panel['total']
        self.confirmations = self.confirmations+1 if passed else 0
        if self.confirmations >= PROTOCOL['success_confirmations']:
            return 'success'
        elapsed = steps-self.phase_start
        following = None
        if self.phase in ('discovery', 'consolidation') and elapsed >= PROTOCOL['minimum_phase_steps']:
            following = {'discovery':'consolidation', 'consolidation':'acquisition'}[self.phase]
        elif self.phase == 'probe' and elapsed >= PROTOCOL['probe_steps']:
            if not improved:
                return 'motor_plateau'
            following = 'post_probe'
        elif elapsed >= PROTOCOL['minimum_phase_steps'] and self.stale >= PROTOCOL['patience']:
            following = {'acquisition':'refinement', 'refinement':'probe'}.get(self.phase)
            if following is None:
                return 'motor_plateau'
        if following:
            self.phase, self.phase_start, self.stale = following, steps, 0
        return None


def configure_phase(model, phase):
    rate, concentration = PHASES[phase]
    actual = min(float(model.learning_rate), rate)
    model.learning_rate = actual
    model._setup_lr_schedule()
    for group in model.policy.optimizer.param_groups:
        group['lr'] = actual
    model.concentration = concentration
    model.install_exploration()


def finish_pending_phase(model):
    study = model.study
    following = study.get('pending_phase')
    if following is None:
        return False
    configure_phase(model, following)
    study.setdefault('events', []).append(dict(kind='phase', steps=model.num_timesteps,
        new=following, actual_lr=float(model.learning_rate), concentration=model.concentration))
    study['pending_phase'] = None
    return True


def make_model(env, predictor, identity, *, n_steps=1024, n_epochs=10):
    model = native.make_model(env, predictor, identity, seed=0, n_steps=n_steps, n_epochs=n_epochs)
    model.learning_rate = PHASES['discovery'][0]
    configure_phase(model, 'discovery')
    model.initialization.update(multiplier=1., learning_rate=3e-4,
                                protocol=PROTOCOL['base'], study=PROTOCOL['study'])
    return model


def verify_training_configuration(model):
    actual = dict(rollout=model.n_steps, batch_size=model.batch_size, epochs=model.n_epochs,
        gamma=model.gamma, gae_lambda=model.gae_lambda, entropy=model.ent_coef,
        value_coefficient=model.vf_coef, max_grad_norm=model.max_grad_norm,
        kl_limit=model.target_kl, normalized_advantage=model.normalize_advantage)
    for key, value in actual.items():
        if value != PROTOCOL[key]:
            raise ValueError(f'Actual trainer differs from pinned protocol: {key}')
    if model.policy.optimizer.__class__ is not torch.optim.RMSprop:
        raise ValueError('Pinned optimizer is RMSprop')
    for group in model.policy.optimizer.param_groups:
        for key in ('alpha', 'eps', 'momentum', 'weight_decay'):
            if group[key] != PROTOCOL['optimizer'][key]:
                raise ValueError(f'Pinned RMSprop setting differs: {key}')
    if float(model.clip_range(1.)) != PROTOCOL['clip']:
        raise ValueError('Pinned PPO clip differs')
    return actual


def contract(env, identity):
    result = native.contract(env, identity)
    result.update(schema=SCHEMA, training_protocol=copy.deepcopy(PROTOCOL),
                  runtime='unchanged native-single task, architecture, reward, discriminator and labels')
    for path in (Path(__file__), Path(__file__).parents[2]/'scripts/train_acceleration_protocol.py'):
        result['source_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(
        environment=env.snapshot(), python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(vec.envs[0].rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options),
        pending_h=copy.deepcopy(model.pending_h), pending_r=copy.deepcopy(model.pending_r))
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    metadata = dict(contract=model.acceleration_contract, initialization=model.initialization,
        trained_steps=model.num_timesteps, checkpoint_sha256=hashlib.sha256(temporary.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator))
    sidecar = Path(str(path)+'.metadata.json')
    temp_sidecar = Path(str(temporary)+'.metadata.json')
    write_json(temp_sidecar, metadata)
    os.replace(temporary, path)
    os.replace(temp_sidecar, sidecar)


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = native.AccelerationEnv('discriminator')
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Acceleration baseline checkpoint contract mismatch')
    model = native.NativePPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
        or parameter_hash(model.discriminator) != meta['discriminator_sha256']
        or json.loads(json.dumps(model.acceleration_contract)) != expected
        or model.initialization != meta['initialization']):
        raise ValueError('Acceleration baseline checkpoint identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    model.bind(env)
    model.pending_h, model.pending_r = saved['pending_h'], saved['pending_r']
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
