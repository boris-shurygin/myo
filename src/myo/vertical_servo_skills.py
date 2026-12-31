"""ASE skill policy over a frozen, causal 5ms learned muscle servo.

Only the middle policy is new. No future reference enters either motor policy.
The original source-pinned muscle experiment is intentionally left unchanged.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import vertical_length_fast_continue as lower
from .vertical_length_fast import FastEnv, RATIO
from . import vertical_length_ppo as length_baseline
from .vertical_ase import (ASEConfig, ASENetwork, MotionDataset, mlp, sphere,
                           excitation, sha256, evaluation_panel)
from .vertical_ase_reference import ReferenceTrainer, ReferenceMoments, ReferenceRing
from .vertical_motion_ppo import parameter_hash

ROOT = Path(__file__).resolve().parents[2]
LOWER_PATH = ROOT/'runs/muscle_length_fast/continued5/last.zip'
LOWER_SHA = '9b64c4d7b6d0bb5a5d90ca7182b56b6dc7556386578aef9c16a965c16e2ed49f'
DATA_PATH = ROOT/'runs/muscle_length_ppo/dataset.pt'
DATA_SHA = 'a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395'
TARGET_CENTER = np.array([.48, .48, 0., 0.])
TARGET_SCALE = np.array([.05, .05, .03, .03])
STATE_NAMES = ['q/.05', 'v/.1', 'fiber0:(m-.48)/.1', 'fiber1:(m-.48)/.1',
    'fiber_velocity0/.1', 'fiber_velocity1/.1', 'tendon0:(m-.12)/.02', 'tendon1:(m-.12)/.02',
    'force0/80', 'force1/80', 'activation0', 'activation1'] + [
    f'issued_target/oldest_first/{i}/{channel}' for i in range(3)
    for channel in ('fiber0', 'fiber1', 'velocity0', 'velocity1')]
CONFIG = ASEConfig(num_envs=8, horizon=128, units=(128, 128), style_units=(64, 64),
    latent_dim=8, history_frames=16, replay_capacity=32768, demo_capacity=32768,
    learning_rate=3e-4, log_std=-1.5)
SCHEDULE = {'discovery': (3e-4, -1.5), 'consolidation': (3e-5, -2.9),
    'acquisition': (1.5e-5, -2.9), 'refinement': (7.5e-6, -2.9),
    'probe': (7.5e-6, -1.5), 'post_probe': (7.5e-6, -1.5)}


class ServoDataset(MotionDataset):
    """Use recorded physical q/v from the exact native servo training bank."""
    def __init__(self, path=DATA_PATH, frames=16, *, expected_sha=DATA_SHA):
        self.path, self.sha, self.frames = str(Path(path).resolve()), sha256(path), frames
        if self.sha != expected_sha:
            raise ValueError('Unregistered servo reference bank')
        self.native = lower.previous.load_dataset(path)
        self.bundle = dict(physical_contract=self.native['physics'])
        self.records = {split: [dict(name=c['name'], family=c['family'], version=c.get('version', 0),
            pairs=np.asarray(c['samples'][:, 5:7], dtype=np.float32), snapshots=c['snapshots'])
            for c in clips] for split, clips in self.native['records'].items()}


def load_servo(path=LOWER_PATH):
    if sha256(path) != LOWER_SHA:
        raise ValueError('Select the registered continued5 last servo')
    model, env, metadata = lower.load(path)
    model.policy.set_training_mode(False)
    model.policy.requires_grad_(False)
    env.close()
    return model, metadata


class SharedFastEnv(FastEnv):
    """The same lower runtime, sharing the immutable recorded bank between worlds."""
    def __init__(self, dataset):
        length_baseline.gym.Env.__init__(self)
        self.dataset, self.bundle, self.split = dataset.path, dataset.native, 'train'
        self.physical = length_baseline.VerticalMuscles(replace(length_baseline.VerticalConfig(variant=4), frame_skip=5))
        self.action_space = length_baseline.spaces.Box(0., 1., (2,), dtype=np.float64)
        self.observation_space = length_baseline.spaces.Box(-np.inf, np.inf, (length_baseline.OBS_SIZE,), dtype=np.float32)
        self.remaining, self.episode, self.done = [], -1, True
        self.period_s, self.repeats, self.model = .005, 4, None
        self.fine_trace, self.micro_step = [], 0


class Servo:
    """Retain the lower observation contract, but remove its reference task clock."""
    def __init__(self, dataset):
        self.env = SharedFastEnv(dataset)

    @property
    def physical(self):
        return self.env.physical

    def reset_native(self, index, frame):
        self.env.reset(seed=0, options=dict(clip_index=index, start_frame=frame))

    def reset_position(self, q):
        self.reset_native(0, 0)
        e = self.env
        e.physical.reset(float(q))
        e.history = np.tile(e.physical.excitation, (4, 1))
        e.raw_history = np.repeat(e.history, RATIO, axis=0)
        e.fiber_velocity, e.tendon_velocity = np.zeros(2), np.zeros(2)
        e.points = deque([e._point(e.physical) for _ in range(5)], maxlen=5)

    def observation(self, target):
        obs = self.env.observation(target[:2], target[2:])
        obs[-1] = 0.  # Actor ignores this critic-only clock. No reference phase.
        return obs

    def advance(self, command):
        e = self.env
        try:
            e.physical.step(command)
        except RuntimeError as error:
            if 'left the benchmark workspace' not in str(error):
                raise
            return True
        e.points.append(e._point(e.physical))
        elapsed = .02 if e.start_frame == 0 and e.micro_step < RATIO else e.points[-1][0]-e.points[0][0]
        e.fiber_velocity = (e.points[-1][1]-e.points[0][1])/elapsed
        e.tendon_velocity = (e.points[-1][2]-e.points[0][2])/elapsed
        e.raw_history = np.vstack((e.raw_history[1:], np.asarray(command)))
        e.history = e.raw_history.reshape(4, RATIO, 2).mean(axis=1)
        e.micro_step += 1
        return abs(e.physical.position) > .25


class ServoWorld:
    def __init__(self, dataset, config, model):
        self.dataset, self.config, self.model = dataset, config, model
        self.servos = [Servo(dataset) for _ in range(config.num_envs)]
        self.plants = [s.physical for s in self.servos]
        self.history = np.zeros((config.num_envs, config.history_frames, 2), dtype=np.float32)
        self.targets = np.zeros((config.num_envs, 3, 4))
        self.age = np.zeros(config.num_envs, dtype=np.int64)

    def reset_one(self, index, rng, *, q=None):
        s = self.servos[index]
        if q is None and rng.random() < .5:
            clip = int(rng.integers(len(self.dataset.records['train'])))
            frame = int(rng.integers(self.config.history_frames-1, 181))
            s.reset_native(clip, frame)
            self.history[index] = self.dataset.records['train'][clip]['pairs'][frame-np.arange(self.config.history_frames)]
        else:
            s.reset_position(0. if q is None else q)
            self.history[index] = [s.physical.position, s.physical.velocity]
        current = np.r_[s.physical.fiber_lengths(), s.env.fiber_velocity]
        self.targets[index] = (current-TARGET_CENTER)/TARGET_SCALE
        self.age[index] = 0

    def state(self):
        rows = []
        for s, tasks in zip(self.servos, self.targets):
            p, e = s.physical, s.env
            rows.append(np.r_[p.position/.05, p.velocity/.1,
                (p.fiber_lengths()-.48)/.1, e.fiber_velocity/.1,
                (p.path_lengths()-p.fiber_lengths()-.12)/.02,
                p.forces()/80, p.activation, tasks.ravel()])
        return torch.as_tensor(np.asarray(rows), dtype=torch.float32)

    @torch.no_grad()
    def step_targets(self, targets):
        """One 20ms middle action; four closed-feedback 5ms muscle commands."""
        targets = np.asarray(targets)
        terminal = np.zeros(self.config.num_envs, dtype=bool)
        for _ in range(4):
            obs = np.stack([s.observation(t) for s, t in zip(self.servos, targets)])
            commands, _ = self.model.predict(obs, deterministic=True)
            for i, (s, u) in enumerate(zip(self.servos, commands)):
                if not terminal[i]:
                    terminal[i] = s.advance(u)
        self.targets[:, :-1] = self.targets[:, 1:].copy()
        self.targets[:, -1] = (targets-TARGET_CENTER)/TARGET_SCALE
        self.history[:, 1:] = self.history[:, :-1].copy()
        self.history[:, 0] = [[p.position, p.velocity] for p in self.plants]
        self.age += 1
        return self.state(), torch.as_tensor(terminal), torch.as_tensor(terminal | (self.age >= self.config.episode_steps))

    def step(self, unit_actions):
        return self.step_targets(TARGET_CENTER+(2*np.asarray(unit_actions)-1)*TARGET_SCALE)

    def snapshot(self):
        return dict(servos=[s.env.snapshot() for s in self.servos], history=self.history.copy(),
                    targets=self.targets.copy(), age=self.age.copy())

    def restore(self, saved):
        for s, state in zip(self.servos, saved['servos']):
            s.env.restore(state)
        self.history, self.targets, self.age = (saved[k].copy() for k in ('history', 'targets', 'age'))

    def close(self):
        for s in self.servos:
            s.env.close()


class SkillNetwork(ASENetwork):
    def __init__(self, config):
        # Build once: no discarded large network and no inherited action width2.
        nn.Module.__init__(self)
        self.style = nn.Sequential(mlp(config.latent_dim, config.style_units),
            nn.Linear(config.style_units[-1], config.latent_dim), nn.Tanh())
        self.actor = mlp(len(STATE_NAMES)+config.latent_dim, config.units)
        self.critic = mlp(len(STATE_NAMES)+config.latent_dim, config.units)
        self.mean = nn.Linear(config.units[-1], 4)
        self.value = nn.Linear(config.units[-1], 1)
        self.motion = mlp(2*config.history_frames, config.units)
        self.discriminator = nn.Linear(config.units[-1], 1)
        self.encoder = nn.Linear(config.units[-1], config.latent_dim)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        for layer in (self.discriminator, self.encoder):
            nn.init.uniform_(layer.weight, -.1, .1)


class SkillTrainer(ReferenceTrainer):
    def __init__(self, dataset, model, config=CONFIG):
        if dataset.frames != config.history_frames:
            raise ValueError('Skill reward window differs from the reference window')
        self.dataset, self.config = dataset, config
        self.initial_config = config
        torch.manual_seed(config.seed)
        self.generator = torch.Generator().manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.network = SkillNetwork(config)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate, eps=1e-8)
        self.observation_moments, self.motion_moments, self.value_moments = (
            ReferenceMoments(len(STATE_NAMES)), ReferenceMoments(2*config.history_frames), ReferenceMoments(1))
        self.replay = ReferenceRing(config.replay_capacity, 2*config.history_frames, self.generator)
        self.demo = ReferenceRing(config.demo_capacity, 2*config.history_frames, self.generator)
        self.demo.add(dataset.windows('train', config.demo_capacity, self.rng))
        self.world = ServoWorld(dataset, config, model)
        for i in range(config.num_envs):
            self.world.reset_one(i, self.rng)
        self.codes = sphere(config.num_envs, config.latent_dim, self.generator)
        self.remaining = torch.randint(config.latent_min, config.latent_max, (config.num_envs,), generator=self.generator)
        self.random_probabilities = 1-torch.exp(10*(torch.linspace(0, 1, config.num_envs)-1))
        self.random_probabilities[0], self.random_probabilities[-1] = 1., 0.
        self.steps = self.updates = 0
        self.lower_hash = parameter_hash(model.policy)

    def set_phase(self, phase):
        lr, log_std = SCHEDULE[phase]
        self.config = replace(self.config, learning_rate=lr, log_std=log_std)
        for group in self.optimizer.param_groups:
            group['lr'] = lr

    def contract(self):
        names = ('vertical_servo_skills.py', 'vertical_ase.py', 'vertical_ase_reference.py',
                 'vertical_length_fast.py', 'vertical_length_frequency.py')
        return dict(schema='myo.vertical_servo_skills.v1', config=asdict(self.initial_config),
            sources={n: sha256(Path(__file__).parent/n) for n in names},
            dataset_sha256=self.dataset.sha, physical_contract=self.world.plants[0].contract(),
            lower_checkpoint_sha256=LOWER_SHA, lower_policy_sha256=self.lower_hash,
            lower_contract=lower.contract(self.dataset.path),
            actor_input=STATE_NAMES+[f'latent/{i}' for i in range(self.initial_config.latent_dim)],
            motion_input=[f'past/{i}/{c}' for i in range(self.initial_config.history_frames) for c in ('q_m', 'v_m_s')],
            action_mapping=dict(center=TARGET_CENTER.tolist(), scale=TARGET_SCALE.tolist(),
                formula='target=center+scale*clip(raw_gaussian,-1,1); log_prob on raw Gaussian'),
            skill_dt_s=.02, servo_dt_s=.005, lower_sampling='deterministic Beta mean', schedule=SCHEDULE)

    def load(self, path, protocol_identity):
        monitor = super().load(path, protocol_identity)
        self.set_phase(monitor['phase'])
        return monitor


@torch.no_grad()
def evaluate(trainer, panel, *, sampled_seed=None, codes_count=16):
    """Independent physical repertoire check; no D reward in checkpoint ranking."""
    c, net = trainer.config, trainer.network
    outer = torch.get_rng_state()
    codes = sphere(codes_count, c.latent_dim, torch.Generator().manual_seed(6001))
    noise = torch.Generator().manual_seed(801 if sampled_seed is None else sampled_seed)
    wc = replace(c, num_envs=3*codes_count)
    w = ServoWorld(trainer.dataset, wc, trainer.world.model)
    starts = np.repeat([-.018, 0., .018], codes_count)
    for i, q in enumerate(starts):
        w.reset_one(i, np.random.default_rng(6000), q=q)
    z = codes.repeat(3, 1)
    alive = np.ones(wc.num_envs, dtype=bool)
    windows, traces, target_trace, excitation_trace, activation_trace = [], [], [], [], []
    try:
        for step in range(50):
            mean = net.action_mean(trainer.observation_moments.normalize(w.state()), z)
            action = mean if sampled_seed is None else mean+torch.randn(mean.shape, generator=noise)*np.exp(c.log_std)
            _, failed, _ = w.step(excitation(action).numpy())
            alive &= ~failed.numpy()
            traces.append(w.history[:, 0].copy())
            target_trace.append((TARGET_CENTER+(2*excitation(action).numpy()-1)*TARGET_SCALE).copy())
            excitation_trace.append(np.stack([p.excitation for p in w.plants]))
            activation_trace.append(np.stack([p.activation for p in w.plants]))
            if step >= c.history_frames-1 and alive.any():
                windows.append(torch.as_tensor(w.history[alive].reshape(alive.sum(), -1).copy()))
        if windows:
            generated = torch.cat(windows)
            dist = torch.cdist(generated/panel['scale'], panel['reference']/panel['scale'])/np.sqrt(2*c.history_frames)
            f, b = dist.min(1).values, dist.min(0).values
            metric, precision, coverage = float(.5*(f.mean()+b.mean())), float((f<=panel['threshold']).float().mean()), float((b<=panel['threshold']).float().mean())
        else:
            metric, precision, coverage = 1e6, 0., 0.
        displacement = np.array([p.position-q for p, q in zip(w.plants, starts)])
        center = displacement[codes_count:2*codes_count]
        ok = alive[codes_count:2*codes_count]
        directions = dict(up=bool(np.any((center>=.005)&ok)), down=bool(np.any((center<=-.005)&ok)), hold=bool(np.any((abs(center)<=.003)&ok)))
        return dict(steps=trainer.steps, split=panel['split'], sampled_seed=sampled_seed,
            metric=metric, precision=precision, coverage=coverage, threshold=panel['threshold'],
            failures=int((~alive).sum()), cases=wc.num_envs, directions=directions,
            success=bool(alive.all() and precision>=.8 and coverage>=.8 and all(directions.values())),
            displacements_m=displacement.tolist(), center_displacement_std_m=float(center.std()),
            codes=codes.tolist(), traces_qv=np.stack(traces, axis=1).tolist(), starts_m=starts.tolist(),
            traces_targets=np.stack(target_trace, axis=1).tolist(),
            traces_excitation=np.stack(excitation_trace, axis=1).tolist(),
            traces_activation=np.stack(activation_trace, axis=1).tolist())
    finally:
        w.close()
        torch.set_rng_state(outer)


def replay_gate(dataset, model):
    """Exact bridge replay against the archived lower's original 5ms environment."""
    rows = []
    for split in ('train', 'validation'):
        for index, clip in enumerate(dataset.native['records'][split]):
            # ServoWorld native resets are train-only; gate also verifies dev resets.
            for start in (0, 120):
                e = FastEnv(dataset.path, split)
                e.reset(seed=0, options=dict(clip_index=index, start_frame=start))
                servo = Servo(dataset)
                servo.env.split = split
                servo.env.reset(seed=0, options=dict(clip_index=index, start_frame=start))
                q_errors, v_errors = [], []
                for micro in range(480):
                    target = clip['samples'][start+micro//4, 1:5]
                    a, _ = model.predict(e.observation(), deterministic=True)
                    b, _ = model.predict(servo.observation(target), deterministic=True)
                    np.testing.assert_array_equal(a, b)
                    _, _, _, _, info = e.step(a)
                    if servo.advance(b):
                        raise RuntimeError('Physical failure in native replay gate')
                    np.testing.assert_array_equal(e.physical.data.qpos, servo.physical.data.qpos)
                    np.testing.assert_array_equal(e.fiber_velocity, servo.env.fiber_velocity)
                    if micro%4 == 3:
                        label = clip['samples'][start+(micro+1)//4]
                        q_errors.append(servo.physical.position-label[5])
                        v_errors.append(servo.physical.velocity-label[6])
                rows.append(dict(split=split, name=clip['name'], start=start, exact=True,
                    q_rmse_mm=1000*float(np.sqrt(np.mean(np.square(q_errors)))),
                    v_rmse_mm_s=1000*float(np.sqrt(np.mean(np.square(v_errors))))))
                e.close(); servo.env.close()
    return dict(cases=rows, exact_bridge_replay=True, lower_policy_sha256=parameter_hash(model.policy),
                dataset_sha256=dataset.sha, bridge_source_sha256=sha256(__file__))
