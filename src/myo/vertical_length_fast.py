"""Fresh 5ms PPO, with the original 20ms task and reward boundaries preserved."""
from __future__ import annotations

import copy
import json
import os
import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from . import vertical_length_ppo as baseline
from . import vertical_length_size as small
from .vertical_length_frequency import FrequencyEnv
from .vertical_acceleration_protocol import configure_phase
from .vertical_acceleration_window import PreciseBuffer
from .vertical_direct_acceleration import DirectPPO
from .vertical_motion_ppo import parameter_hash

ROOT, sha256 = small.ROOT, small.sha256
load_dataset = small.load_dataset
DT, RATIO, EPISODE_STEPS = .005, 4, 480
SCHEMA = 'myo.vertical_length_fast.v1'
PROTOCOL = copy.deepcopy(small.PROTOCOL)
PROTOCOL.update(study='MUSCLE-LENGTH-FAST-PPO-01', version='1.0',
    intervention='fresh 5ms PPO; goals/reward/metrics20ms, sensors20ms, history80ms',
    rollout=4096, batch_size=512, gamma=.99**.25, gae_lambda=.95**.25,
    evaluation_interval=32768, minimum_phase_steps=131072, probe_steps=32768,
    episode_steps=480, control_period_s=DT, goal_period_s=.02, reward_period_s=.02,
    command_history_steps=16, command_history_bins=4, motor_budget=None)


class FastEnv(FrequencyEnv):
    """One action advances 5ms; never calls another controller internally."""
    def __init__(self, dataset, split='train'):
        super().__init__(dataset, None, DT, split)
        self.micro_step = 0

    def observation(self, target_length=None, target_velocity=None):
        obs = baseline.LengthEnv.observation(self, target_length, target_velocity)
        obs[-1] = (EPISODE_STEPS-self.micro_step)/EPISODE_STEPS
        return obs

    def reset(self, *, seed=None, options=None):
        self.micro_step = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the finished fast length task')
        started = self.physical.time
        failed = False
        try:
            self.physical.step(action)
        except RuntimeError as error:
            if 'left the benchmark workspace' not in str(error):
                raise
            failed = True
        self.points.append(self._point(self.physical))
        # At time zero, the unobserved past is flat and explicitly spans20ms.
        elapsed = .02 if self.start_frame == 0 and self.micro_step < RATIO else self.points[-1][0]-self.points[0][0]
        self.fiber_velocity = (self.points[-1][1]-self.points[0][1])/elapsed
        self.tendon_velocity = (self.points[-1][2]-self.points[0][2])/elapsed
        self.raw_history = np.vstack((self.raw_history[1:], np.asarray(action)))
        self.history = self.raw_history.reshape(4, RATIO, 2).mean(axis=1)
        self.micro_step += 1
        boundary = self.micro_step % RATIO == 0
        if boundary:
            self.frame += 1
        target = self.clip['samples'][self.frame]
        fiber = self.physical.fiber_lengths()
        cost = float(baseline.tracking_cost(fiber, self.fiber_velocity, target[1:3], target[3:5]))
        reward = 1-min(cost, baseline.MAX_COST) if boundary else 0.
        if failed:
            # Include the next not-yet-scored macro boundary if failure is between boundaries.
            reward -= baseline.MAX_COST*(self.end_frame-self.frame)
        self.done = bool(failed or self.micro_step == EPISODE_STEPS)
        info = dict(physical_failure=failed, physical_episode_id=self.episode,
            time_s=self.physical.time, interval_dt_s=self.physical.time-started,
            cost=cost, reward_boundary=boundary, fiber_length_m=fiber.copy(),
            fiber_velocity_m_s=self.fiber_velocity.copy(), target_length_m=target[1:3].copy(),
            target_velocity_m_s=target[3:5].copy(), q_m=self.physical.position,
            v_m_s=self.physical.velocity, activation=self.physical.activation.copy(),
            tendon_force_N=self.physical.forces())
        return self.observation(), float(reward), self.done, False, info

    def snapshot(self):
        state = super().snapshot()
        state.update(micro_step=self.micro_step, raw_history=self.raw_history.copy(),
                     points=copy.deepcopy(self.points))
        return state

    def restore(self, saved):
        super().restore(saved)
        self.micro_step = saved['micro_step']
        self.raw_history = saved['raw_history'].copy()
        self.points = copy.deepcopy(saved['points'])


def make_model(dataset, *, n_steps=4096, n_epochs=10):
    model, original = small.make_model(dataset, n_steps=n_steps, n_epochs=n_epochs)
    env = FastEnv(dataset)
    model.set_env(env)
    model.gamma, model.gae_lambda = PROTOCOL['gamma'], PROTOCOL['gae_lambda']
    model.batch_size = min(PROTOCOL['batch_size'], n_steps)
    model.rollout_buffer = PreciseBuffer(n_steps, model.observation_space, model.action_space,
        device=model.device, gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=1)
    obs, _ = env.reset(seed=0)
    model._last_obs = obs[None]
    model._last_episode_starts = np.ones(1, dtype=bool)
    model.get_env().envs[0].needs_reset = False
    original.close()
    model.initialization.update(control_period_s=DT, fresh_weights='exact ML-S1 fresh seed0')
    return model, env


def evaluate(model, dataset, split='validation', *, deterministic=True, seeds=(0,), samples=True):
    # Use the same FastEnv as training; record metrics only at original boundaries.
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    rows = []
    env = FastEnv(dataset, split)
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for index, clip in enumerate(env.bundle['records'][split]):
                for start in (0, 120):
                    obs, _ = env.reset(seed=seed, options=dict(clip_index=index, start_frame=start))
                    lengths, velocities, costs, trace = [], [], [], []
                    while not env.done:
                        action, _ = model.predict(obs, deterministic=deterministic)
                        obs, _, _, _, info = env.step(action)
                        if not info['reward_boundary'] and not env.done:
                            continue
                        lengths.append(info['fiber_length_m']-info['target_length_m'])
                        velocities.append(info['fiber_velocity_m_s']-info['target_velocity_m_s'])
                        costs.append(info['cost'] if info['reward_boundary'] else baseline.MAX_COST)
                        if samples:
                            trace.append([info['time_s'], *info['fiber_length_m'], *info['fiber_velocity_m_s'],
                                *info['target_length_m'], *info['target_velocity_m_s'], *action,
                                *info['activation'], *info['tendon_force_N'], info['q_m'], info['v_m_s']])
                    lr = np.sqrt(np.mean(np.asarray(lengths)**2, axis=0))
                    vr = np.sqrt(np.mean(np.asarray(velocities)**2, axis=0))
                    metric = (sum(costs)+baseline.MAX_COST*(120-len(costs)))/120
                    rows.append(dict(name=clip['name'], family=clip['family'], start_frame=start, seed=seed,
                        failed=info['physical_failure'], passed=bool(not info['physical_failure'] and max(lr)<=.002 and max(vr)<=.02),
                        mse=float(metric), physical_steps=env.micro_step, control_decisions=env.micro_step,
                        length_rmse_m=lr.tolist(), velocity_rmse_m_s=vr.tolist(), samples=trace))
    finally:
        env.close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    return dict(split=split, deterministic=deterministic, seeds=list(seeds),
        successes=sum(c['passed'] for c in rows), total=len(rows), failures=sum(c['failed'] for c in rows),
        mean_profile_mse=float(np.mean([c['mse'] for c in rows])),
        length_rmse_mm=1000*float(np.mean([c['length_rmse_m'] for c in rows])),
        velocity_rmse_mm_s=1000*float(np.mean([c['velocity_rmse_m_s'] for c in rows])), cases=rows)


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


def verify_training_configuration(model):
    for key, actual in dict(rollout=model.n_steps, batch_size=model.batch_size, epochs=model.n_epochs,
            gamma=model.gamma, gae_lambda=model.gae_lambda, entropy=model.ent_coef,
            value_coefficient=model.vf_coef, max_grad_norm=model.max_grad_norm,
            kl_limit=model.target_kl, normalized_advantage=model.normalize_advantage).items():
        if actual != PROTOCOL[key]:
            raise ValueError(f'Fast PPO differs from protocol: {key}')
    if model.policy.optimizer.__class__ is not torch.optim.RMSprop:
        raise ValueError('Fast PPO requires RMSprop')
    for group in model.policy.optimizer.param_groups:
        for key in ('alpha', 'eps', 'momentum', 'weight_decay'):
            if group[key] != PROTOCOL['optimizer'][key]:
                raise ValueError(f'Fast RMSprop differs: {key}')
    if float(model.clip_range(1.)) != PROTOCOL['clip']:
        raise ValueError('Fast PPO clip differs')


def contract(dataset):
    result = copy.deepcopy(small.contract(dataset))
    result.update(schema=SCHEMA, protocol=PROTOCOL, physics=small.VerticalMuscles(replace(small.VerticalConfig(variant=4), frame_skip=5)).contract(),
        action_mapping='Beta samples held5ms BEFORE40ms transport and activation',
        observation_timing='goals20ms; sliding velocities20ms refreshed5ms; history four20ms averages; critic clock5ms')
    result['tracking']['reward'] = 'zero between20ms boundaries; original reward at20ms boundaries; remaining-boundary failure penalty'
    for path in (Path(__file__), ROOT/'src/myo/vertical_length_frequency.py',
                 ROOT/'scripts/train_vertical_length_fast.py', ROOT/'docs/muscle-length-fast-ppo-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return result


def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.length_contract = contract(env.dataset)
    model.dataset_path = env.dataset
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name("."+path.stem+".writing.zip")
    model.save(temporary)
    metadata = dict(contract=model.length_contract, dataset_path=env.dataset,
        trained_steps=model.num_timesteps, checkpoint_sha256=sha256(temporary), policy_sha256=parameter_hash(model.policy))
    sidecar = Path(str(temporary)+".metadata.json")
    sidecar.write_text(json.dumps(metadata, indent=2)+"\n")
    os.replace(temporary, path); os.replace(sidecar, Path(str(path)+".metadata.json"))


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+".metadata.json").read_text())
    expected = json.loads(json.dumps(contract(meta["dataset_path"])))
    if meta["contract"] != expected or sha256(path) != meta["checkpoint_sha256"]:
        raise ValueError("Fast muscle-length checkpoint contract mismatch")
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = FastEnv(meta["dataset_path"])
    model = DirectPPO.load(path, env=env, device="cpu", force_reset=False)
    if model.length_contract != expected or model.num_timesteps != meta["trained_steps"] or parameter_hash(model.policy) != meta["policy_sha256"]:
        raise ValueError("Fast muscle-length checkpoint identity mismatch")
    saved = model.runtime_checkpoint
    env.restore(saved["environment"])
    vec = model.get_env()
    vec._seeds, vec._options = saved["seeds"], saved["options"]
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved["monitor_rewards"]
    model.install_exploration()
    rng = (saved["python_rng"], saved["numpy_rng"], saved["torch_rng"]) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
