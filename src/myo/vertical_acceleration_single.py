"""One motor task, preserving the nine-reference D and the original PPO math."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_acceleration_reward_ready as parent
from . import vertical_acceleration_fraction as base
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash


TASK_NAME = 'train_transfer_fast_1'


def task():
    return next(s for s in base.skills() if s.name == TASK_NAME)


class SingleSkillEnv(base.AccelerationEnv):
    def __init__(self):
        super().__init__(split='train', broad=False)

    def reset(self, *, seed=None, options=None):
        fixed = dict(skill=asdict(task()), context=(0., 0., 1/task().duration_s))
        if options is not None and options != fixed:
            raise ValueError('Single-skill experiment has one fixed neutral task')
        return super().reset(seed=seed, options=fixed)

    def step(self, action):
        obs, reward, failed, truncated, info = super().step(action)
        info.update(physical_q_m=self.physical.position, physical_v_m_s=self.physical.velocity,
                    physical_time_s=self.physical.time)
        return obs, reward, failed, truncated, info

    def snapshot(self):
        return dict(super().snapshot(), single_task=TASK_NAME)

    def restore(self, saved):
        if saved.get('single_task') != TASK_NAME or saved['skill'] != asdict(task()):
            raise ValueError('Single-skill snapshot task mismatch')
        super().restore(saved)


def contract(env, identity):
    result = parent.contract(env, identity)
    result.update(schema='myo.acceleration_single_skill.v1',
        motor_task_sampler=dict(task=asdict(task()), position_m=0., velocity_m_s=0.,
            phase_rate_s_inv=1/task().duration_s, pre_roll_s=.2,
            discriminator_bank='unchanged nine profiles', encoder_uniformity='unchanged nine profiles',
            scope='only PPO episode task/context sampling changed; original observation/action/reward/physics'),
        environment_split='train')
    for path in (Path(__file__), Path(__file__).with_name('acceleration_fraction_recovery.py'),
                 Path(__file__).parents[2]/'scripts/train_acceleration_single.py'):
        result['source_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save(model, env, path):
    path = Path(path); vec = model.get_env(); wrapper = vec.envs[0]
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'), dict(contract=model.acceleration_contract,
        initialization=model.initialization, trained_steps=model.num_timesteps,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)))


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract'].get('schema') != 'myo.acceleration_single_skill.v1':
        raise ValueError('Single-skill checkpoint requires explicit migration')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SingleSkillEnv()
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Single-skill checkpoint contract mismatch')
    model = parent.RewardReadyPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected
            or model.initialization != meta['initialization']):
        raise ValueError('Single-skill checkpoint identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


def migrate(path):
    model, _, meta = parent.load(path, resume=True)
    env = SingleSkillEnv()
    model.set_env(env, force_reset=True)
    model._last_obs = model.get_env().reset()
    model._last_episode_starts = np.ones((1,), dtype=bool)
    model.bind(env)
    model.single_parent = dict(path=str(path), sha256=meta['checkpoint_sha256'], steps=model.num_timesteps,
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator),
        change='new episode at neutral start; single PPO task; weights, optimizers, value, D bank and exploration retained')
    return model, env


def reference(times):
    s = task(); tau = np.maximum(0., np.asarray(times)-.2); x = np.minimum(1., tau/s.duration_s)
    return s.magnitude*(10*x**3-15*x**4+6*x**5), s.velocity_primitive(tau)


def metrics(rows, failed=False):
    a = np.asarray(rows, dtype=np.float64)
    t, q, v, actual, target = a[:, :5].T
    qr, vr = reference(t)
    scored = t >= .2-1e-9; active = scored & (abs(target) >= .02)
    end = int(np.argmin(abs(t-(.2+task().duration_s))))
    error = actual-target
    nrmse = float(np.sqrt(np.mean(error[active]**2)/np.mean(target[active]**2))) if active.any() else 1e6
    fraction = float(np.mean(abs(error[scored]) <= .05)) if scored.any() else 0.
    result = dict(failed=bool(failed), formal_pass=bool(not failed and fraction >= .9 and nrmse <= .75),
        fraction=fraction, active_nrmse=nrmse,
        total_acceleration_rmse_m_s2=float(np.sqrt(np.mean(error**2))),
        acceleration_rmse_m_s2=float(np.sqrt(np.mean(error[scored]**2))) if scored.any() else 1e6,
        position_rmse_m=float(np.sqrt(np.mean((q-qr)**2))), velocity_rmse_m_s=float(np.sqrt(np.mean((v-vr)**2))),
        end_q_m=float(q[end]), end_v_m_s=float(v[end]), final_q_m=float(q[-1]), final_v_m_s=float(v[-1]),
        end_q_error_m=float(q[end]-qr[end]), end_v_error_m_s=float(v[end]-vr[end]),
        final_q_error_m=float(q[-1]-qr[-1]), final_v_error_m_s=float(v[-1]-vr[-1]))
    for name, mask in (('pre', t < .2-1e-9), ('accelerate', (t >= .2-1e-9)&(t <= .45+1e-9)),
                       ('brake', (t > .45+1e-9)&(t <= .7+1e-9)), ('tail', t > .7+1e-9)):
        result[name+'_acceleration_rmse_m_s2'] = float(np.sqrt(np.mean(error[mask]**2))) if mask.any() else None
    result['practical_pass'] = bool(not failed and nrmse <= .5 and
        max(abs(result[k]) for k in ('end_q_error_m', 'final_q_error_m')) <= .005 and
        max(abs(result[k]) for k in ('end_v_error_m_s', 'final_v_error_m_s')) <= .0075)
    return result


def evaluate(model, *, deterministic=True, seeds=(0,)):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training; bound = model.get_env().envs[0].unwrapped
    env = SingleSkillEnv(); model.bind(env); cases = []
    try:
        for seed in seeds:
            torch.manual_seed(seed); obs, _ = env.reset(); rows = []
            while not env.done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, failed, _, info = env.step(action)
                rows.append([info['physical_time_s'], info['physical_q_m'], info['physical_v_m_s'],
                    info['acceleration_m_s2'], info['target_acceleration_m_s2'], *action, reward])
            result = metrics(rows, failed)
            result.update(seed=seed, reward_return=float(np.sum(np.asarray(rows)[:, -1])), samples=rows)
            cases.append(result)
    finally:
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        model.policy.set_training_mode(mode); model.bind(bound)
    return dict(deterministic=deterministic, cases=cases)
