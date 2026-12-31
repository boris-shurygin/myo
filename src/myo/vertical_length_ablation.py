"""PPO length-servo with isolated physical ablations; ML01 remains immutable."""
from __future__ import annotations

import copy
from dataclasses import asdict
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn

from .policy_beta import BetaExcitationPolicy
from .vertical_acceleration_protocol import PHASES, PROTOCOL as BASE_PROTOCOL
from .vertical_acceleration_window import PreciseBeta, PreciseBuffer, precise_linear, precise_mlp
from .vertical_calm_value import ValueHead, ValueSettings
from .vertical_direct_acceleration import DirectPPO
from .vertical_motion_ppo import parameter_hash
from .vertical_length_physics import AblationConfig as VerticalConfig, AblationPlant as VerticalMuscles, CONDITIONS


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "myo.vertical_length_ablation.v1"
DT, HISTORY, ACTOR_SIZE, OBS_SIZE, EPISODE_STEPS = .02, 4, 30, 31, 120
LENGTH_SCALE, VELOCITY_SCALE, MAX_COST = .005, .05, 25.
FAMILIES = ("hold", "smooth_transfer", "sine", "asymmetric")
PROTOCOL = copy.deepcopy(BASE_PROTOCOL)
PROTOCOL.update(study="MUSCLE-LENGTH-ABLATION-01", version="1.0", motor_budget=None,
                discriminator_budget=0, reward_kind="fiber_length_velocity",
                predictor=None, discriminator=None,
                goal="current target fiber lengths and backward-20ms velocities",
                success="all 8 dev cases: each fiber RMSE<=.002m and velocity RMSE<=.02m/s; twice",
                selection="physical failures, then mean unbounded normalized length/velocity cost",
                episode_steps=EPISODE_STEPS, command_history_steps=HISTORY)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_motion(family, version, time):
    """Kinematic guide for recording; never used by the learned executor."""
    start = (-.018, 0., .018, -.009, .009)[version]
    amplitude = (.018, .024, .030, .021, .027)[version]
    period = (2.4, 2.8, 3.2, 2.6, 3.0)[version]
    if family == "hold":
        return start, 0.
    phase = (time % period) / period
    rate = 1. / period
    if family in ("sine", "asymmetric"):
        phase = time / period
        if family == "sine":
            q = start + amplitude * .5 * (1 - np.cos(2 * np.pi * phase))
            v = amplitude * np.pi * np.sin(2 * np.pi * phase) * rate
            return q, v
        # A smooth fast-up / slow-down cycle, with no velocity jump at reversal.
        boundary = .35
        segment = phase % 1.
        if segment < boundary:
            s, direction, rate = segment / boundary, 1., rate / boundary
        else:
            s, direction, rate = (segment - boundary) / (1 - boundary), -1., rate / (1 - boundary)
    else:
        direction = 1. if int(time / period) % 2 == 0 else -1.
        s = min(phase / .65, 1.)
        rate = rate / .65 if phase < .65 else 0.
    smooth = s*s*s*(10 + s*(-15 + 6*s))
    derivative = 30*s*s*(1-s)*(1-s)
    fraction = smooth if direction > 0 else 1 - smooth
    return start + amplitude*fraction, direction*amplitude*derivative*rate


def record_dataset(path, condition="full40"):
    """Native trajectories provide compatible two-fiber goals, not action labels."""
    records = {split: [] for split in ("train", "validation", "test")}
    for split, versions in (("train", range(3)), ("validation", (3,)), ("test", (4,))):
        for family in FAMILIES:
            for version in versions:
                plant = VerticalMuscles(CONDITIONS[condition])
                q, _ = reference_motion(family, version, 0.)
                plant.reset(q)
                samples, snapshots, commands, history_frames = [], [], [], []
                history = np.tile(plant.excitation, (HISTORY, 1))
                fiber_velocity = np.zeros(2)
                for step in range(301):
                    samples.append(np.r_[plant.time, plant.fiber_lengths(), fiber_velocity,
                                         plant.position, plant.velocity])
                    snapshots.append(plant.snapshot())
                    history_frames.append(history.copy())
                    if step == 300:
                        break
                    q, v = reference_motion(family, version, plant.time + .065)
                    acceleration = 65*(q - plant.position - .065*plant.velocity) + 13*(v - plant.velocity)
                    common = (4., 8., 12., 6., 10.)[version] + 1.5*(1-np.cos(2*np.pi*plant.time/1.7))
                    command = plant.command_for_force(plant.config.mass_kg*(9.81 + acceleration), common)
                    previous = plant.fiber_lengths().copy()
                    plant.step(command)
                    fiber_velocity = (plant.fiber_lengths() - previous) / DT
                    commands.append(command.copy())
                    history = np.vstack((history[1:], command))
                records[split].append(dict(name=f"{split}_{family}_{version}", family=family,
                    version=version, samples=np.asarray(samples), snapshots=snapshots,
                    commands=np.asarray(commands), histories=np.asarray(history_frames)))
    bundle = dict(schema=SCHEMA, physics=VerticalMuscles(CONDITIONS[condition]).contract(),
                  condition=condition, config=asdict(CONDITIONS[condition]),
                  records=records, recording_source_sha256=sha256(__file__))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Preserve prior datasets; choose another path")
    torch.save(bundle, path)
    return bundle


@lru_cache(maxsize=4)
def load_dataset(path):
    bundle = torch.load(path, weights_only=False, map_location="cpu")
    if bundle["schema"] != SCHEMA or bundle["physics"] != VerticalMuscles(VerticalConfig(**bundle["config"])).contract():
        raise ValueError("Length-servo dataset physics mismatch")
    return bundle


def tracking_cost(length, velocity, target_length, target_velocity):
    return .5 * np.mean(((np.asarray(length)-target_length)/LENGTH_SCALE)**2) + .5 * np.mean(
        ((np.asarray(velocity)-target_velocity)/VELOCITY_SCALE)**2)


class LengthEnv(gym.Env):
    """Reference time belongs to the task wrapper; the policy sees only current goals."""
    def __init__(self, dataset, split="train"):
        super().__init__()
        self.dataset = str(Path(dataset).resolve())
        self.bundle = load_dataset(self.dataset)
        self.split = split
        self.physical = VerticalMuscles(VerticalConfig(**self.bundle["config"]))
        self.action_space = spaces.Box(0., 1., (2,), dtype=np.float64)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)
        self.remaining, self.episode = [], -1
        self.done = True

    def observation(self, target_length=None, target_velocity=None):
        # External upper levels can supply these same two vectors, without a clip.
        if target_length is None:
            target = self.clip["samples"][self.frame]
            target_length, target_velocity = target[1:3], target[3:5]
        p = self.physical
        fiber, path = p.fiber_lengths(), p.path_lengths()
        tendon = path-fiber
        values = np.r_[
            (np.asarray(target_length)-.48)/.1, np.asarray(target_velocity)/.1,
            (path-.6)/.1, np.array([-p.velocity, p.velocity])/.5,
            (fiber-.48)/.1, self.fiber_velocity/.5,
            (tendon-.12)/.01, self.tendon_velocity/.5, p.forces()/80.,
            (p.activation-.5)/.5, (p.delivered-.5)/.5, (self.history.ravel()-.5)/.5,
            (self.end_frame-self.frame)/EPISODE_STEPS]
        return values.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        clips = self.bundle["records"][self.split]
        if seed is not None:
            self.remaining = []
        if options is None:
            if not self.remaining:
                self.remaining = self.np_random.permutation(len(clips)).tolist()
            index = self.remaining.pop()
            start = int(self.np_random.integers(0, 181))
        else:
            index, start = options["clip_index"], options.get("start_frame", 0)
        self.clip_index, self.clip = index, clips[index]
        self.frame, self.start_frame, self.end_frame = start, start, start+EPISODE_STEPS
        self.physical.restore(self.clip["snapshots"][start])
        self.history = self.clip["histories"][start].copy()
        self.fiber_velocity = self.clip["samples"][start, 3:5].copy()
        if start:
            # MT-path length change is exactly +/- load displacement.
            delta_q = self.clip["samples"][start, 5]-self.clip["samples"][start-1, 5]
            self.tendon_velocity = np.array([-delta_q, delta_q])/DT-self.fiber_velocity
        else:
            self.tendon_velocity = np.zeros(2)
        self.done = False
        self.episode += 1
        return self.observation(), {}

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the finished length task")
        old_fiber = self.physical.fiber_lengths().copy()
        old_tendon = self.physical.path_lengths()-old_fiber
        started = self.physical.time
        failed = False
        try:
            self.physical.step(action)
        except RuntimeError as error:
            if "left the benchmark workspace" not in str(error):
                raise
            failed = True
        elapsed = self.physical.time-started
        fiber = self.physical.fiber_lengths()
        self.fiber_velocity = (fiber-old_fiber)/elapsed
        self.tendon_velocity = (self.physical.path_lengths()-fiber-old_tendon)/elapsed
        self.history = np.vstack((self.history[1:], np.asarray(action)))
        self.frame += 1
        target = self.clip["samples"][self.frame]
        cost = float(tracking_cost(fiber, self.fiber_velocity, target[1:3], target[3:5]))
        remaining = self.end_frame-self.frame
        reward = 1-min(cost, MAX_COST)-MAX_COST*remaining*failed
        self.done = bool(failed or remaining == 0)
        info = dict(physical_failure=failed, physical_episode_id=self.episode,
                    time_s=self.physical.time, interval_dt_s=elapsed,
                    cost=cost, fiber_length_m=fiber.copy(), fiber_velocity_m_s=self.fiber_velocity.copy(),
                    target_length_m=target[1:3].copy(), target_velocity_m_s=target[3:5].copy(),
                    q_m=self.physical.position, v_m_s=self.physical.velocity,
                    activation=self.physical.activation.copy(), tendon_force_N=self.physical.forces())
        # Finite reference window: end is a true task terminal, not a rollout timeout.
        return self.observation(), float(reward), self.done, False, info

    def snapshot(self):
        return dict(physical=self.physical.snapshot(), split=self.split,
                    clip_index=self.clip_index, frame=self.frame, start_frame=self.start_frame,
                    end_frame=self.end_frame, history=self.history.copy(),
                    fiber_velocity=self.fiber_velocity.copy(), tendon_velocity=self.tendon_velocity.copy(),
                    remaining=self.remaining.copy(), episode=self.episode, done=self.done,
                    rng=copy.deepcopy(self.np_random.bit_generator.state))

    def restore(self, saved):
        self.physical.restore(saved["physical"])
        for key in ("split", "clip_index", "frame", "start_frame", "end_frame", "history",
                    "fiber_velocity", "tendon_velocity", "remaining", "episode", "done"):
            setattr(self, key, copy.deepcopy(saved[key]))
        self.clip = self.bundle["records"][self.split][self.clip_index]
        self.np_random.bit_generator.state = saved["rng"]


class LengthExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Identity()  # Inherited exact-KL instrumentation expects this name.
        self.policy_net = precise_mlp(ACTOR_SIZE, (128,)*4)
        self.value_net = precise_mlp(OBS_SIZE, (128,)*4)
        self.latent_dim_pi = self.latent_dim_vf = 128

    def forward_actor(self, observations):
        return self.policy_net(observations[:, :ACTOR_SIZE])

    def forward_critic(self, observations):
        return self.value_net(observations)

    def forward(self, observations):
        return self.forward_actor(observations), self.forward_critic(observations)


class LengthPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != OBS_SIZE:
            raise ValueError("Muscle-length observation contract mismatch")
        self.mlp_extractor = LengthExtractor().to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = precise_linear(self.action_net)
        self.value_net = ValueHead(precise_linear(self.value_net), ValueSettings(normalized=True))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
        self.action_dist = PreciseBeta()


def make_model(dataset, *, n_steps=1024, n_epochs=10):
    env = LengthEnv(dataset)
    model = DirectPPO(LengthPolicy, env, device="cpu", seed=0, learning_rate=3e-4,
        n_steps=n_steps, batch_size=min(128, n_steps), n_epochs=n_epochs, gamma=.99, gae_lambda=.95,
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        rollout_buffer_class=PreciseBuffer, policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    p = VerticalMuscles(VerticalConfig(variant=4)); p.reset()
    with torch.no_grad():
        mean = p.activation.copy()
        bias = np.log(np.expm1(np.r_[10*mean, 10*(1-mean)]-.05))
        model.policy.action_net.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    model.initialization = dict(seed=0, fresh=True, mean=mean.tolist(), base_concentration=10.,
                                actor_parameters=sum(p.numel() for p in model.policy.mlp_extractor.policy_net.parameters()),
                                critic_parameters=sum(p.numel() for p in model.policy.mlp_extractor.value_net.parameters()))
    obs, _ = env.reset(seed=0)
    model._last_obs = obs[None]
    model._last_episode_starts = np.ones(1, dtype=bool)
    model.get_env().envs[0].needs_reset = False
    return model, env


def evaluate(model, dataset, split="validation", *, deterministic=True, seeds=(0,), samples=True):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    rows = []
    try:
        env = LengthEnv(dataset, split)
        for seed in seeds:
            torch.manual_seed(seed)
            for index, clip in enumerate(env.bundle["records"][split]):
                for start in (0, 120):
                    obs, _ = env.reset(seed=seed, options=dict(clip_index=index, start_frame=start))
                    lengths, velocities, costs, trace = [], [], [], []
                    while not env.done:
                        action, _ = model.predict(obs, deterministic=deterministic)
                        obs, _, _, _, info = env.step(action)
                        lengths.append(info["fiber_length_m"]-info["target_length_m"])
                        velocities.append(info["fiber_velocity_m_s"]-info["target_velocity_m_s"])
                        costs.append(info["cost"])
                        if samples:
                            trace.append([info["time_s"], *info["fiber_length_m"], *info["fiber_velocity_m_s"],
                                *info["target_length_m"], *info["target_velocity_m_s"], *action,
                                *info["activation"], *info["tendon_force_N"], info["q_m"], info["v_m_s"]])
                    lr = np.sqrt(np.mean(np.asarray(lengths)**2, axis=0))
                    vr = np.sqrt(np.mean(np.asarray(velocities)**2, axis=0))
                    metric = (sum(costs)+MAX_COST*(EPISODE_STEPS-len(costs)))/EPISODE_STEPS
                    passed = bool(not info["physical_failure"] and max(lr)<=.002 and max(vr)<=.02)
                    rows.append(dict(name=clip["name"], family=clip["family"], start_frame=start, seed=seed,
                        failed=info["physical_failure"], passed=passed, mse=float(metric),
                        physical_steps=len(costs), length_rmse_m=lr.tolist(), velocity_rmse_m_s=vr.tolist(), samples=trace))
    finally:
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    return dict(split=split, deterministic=deterministic, seeds=list(seeds),
                successes=sum(c["passed"] for c in rows), total=len(rows),
                failures=sum(c["failed"] for c in rows), mean_profile_mse=float(np.mean([c["mse"] for c in rows])),
                length_rmse_mm=1000*float(np.mean([c["length_rmse_m"] for c in rows])),
                velocity_rmse_mm_s=1000*float(np.mean([c["velocity_rmse_m_s"] for c in rows])), cases=rows)


def contract(dataset):
    paths = [Path(__file__), ROOT/"scripts/train_vertical_length_ablation.py", ROOT/"docs/muscle-length-ablation-protocol.md"]
    paths += [Path(__file__).with_name(f"{name}.py") for name in (
        "vertical_length_physics", "vertical_muscles", "muscle", "delay", "fatigue", "policy_beta", "vertical_acceleration_window",
        "vertical_direct_acceleration", "vertical_motion_ppo", "vertical_calm_value", "vertical_acceleration_protocol")]
    return dict(schema=SCHEMA, protocol=PROTOCOL, physics=load_dataset(str(Path(dataset).resolve()))["physics"],
        dataset_sha256=sha256(dataset), predictor_identity=None,
        observation_names=[f"{quantity}/{side}" for quantity in (
            "target_fiber_length:(m-.48)/.1", "target_fiber_velocity:(m/s)/.1",
            "path_length:(m-.6)/.1", "path_velocity:(m/s)/.5", "fiber_length:(m-.48)/.1",
            "fiber_velocity:(m/s)/.5", "tendon_length:(m-.12)/.01", "tendon_velocity:(m/s)/.5",
            "tendon_force:N/80", "activation:(x-.5)/.5", "delivered_excitation:(x-.5)/.5")
            for side in ("upper", "lower")] + [f"issued/{age}/{side}:(x-.5)/.5"
            for age in range(HISTORY, 0, -1) for side in ("upper", "lower")] + ["remaining_fraction:critic_only"],
        actor_observation_indices=list(range(ACTOR_SIZE)), critic_observation_indices=list(range(OBS_SIZE)),
        architecture="independent actor/critic 4x128 SiLU; no encoder, predictor, D or analytic PD",
        tracking=dict(length_scale_m=LENGTH_SCALE, velocity_scale_m_s=VELOCITY_SCALE,
            length_weight=.5, velocity_weight=.5, reward="1-min(cost,25)-25*remaining*physical_failure",
            maximum_reward_cost=MAX_COST, acceptance_length_rmse_m=.002, acceptance_velocity_rmse_m_s=.02),
        observation_timing="Current boundary; path velocity instantaneous; fiber/tendon velocities backward20ms; history oldest first",
        action_names=["upper_excitation", "lower_excitation"],
        action_mapping="Beta samples in [0,1] held for20ms BEFORE40ms transport and activation",
        versions={"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__),
                  "stable_baselines3": version("stable-baselines3"), "gymnasium": version("gymnasium")},
        sources={str(p.relative_to(ROOT)): sha256(p) for p in paths})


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
    temp_sidecar = Path(str(temporary)+".metadata.json")
    temp_sidecar.write_text(json.dumps(metadata, indent=2)+"\n")
    os.replace(temporary, path); os.replace(temp_sidecar, Path(str(path)+".metadata.json"))


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+".metadata.json").read_text())
    expected = json.loads(json.dumps(contract(meta["dataset_path"])))
    if meta["contract"] != expected or sha256(path) != meta["checkpoint_sha256"]:
        raise ValueError("Muscle-length ablation checkpoint contract mismatch")
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = LengthEnv(meta["dataset_path"])
    model = DirectPPO.load(path, env=env, device="cpu", force_reset=False)
    if model.length_contract != expected or model.num_timesteps != meta["trained_steps"] or parameter_hash(model.policy) != meta["policy_sha256"]:
        raise ValueError("Muscle-length ablation checkpoint identity mismatch")
    saved = model.runtime_checkpoint
    env.restore(saved["environment"])
    vec = model.get_env()
    vec._seeds, vec._options = saved["seeds"], saved["options"]
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved["monitor_rewards"]
    model.install_exploration()
    rng = (saved["python_rng"], saved["numpy_rng"], saved["torch_rng"]) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
