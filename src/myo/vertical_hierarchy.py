"""Task-level code selection over an immutable learned muscle executor."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from torch.distributions import kl_divergence
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance

from .policy_beta import BetaExcitationPolicy
from .shared_vertical import mlp
from .vertical_motion import Motion, VerticalMotionEnv, motions
from .vertical_motion_ppo import MotionPolicy, load_motion, beta64, parameter_hash


@dataclass(frozen=True)
class Task:
    name: str
    family: str
    start_m: float
    end_m: float
    duration_s: float = 3.
    onset_s: float = .4
    repeat: bool = False

    def reference(self, time):
        if self.family == "step":
            q = self.start_m if time < self.onset_s else self.end_m
            return q, 0.
        if self.family == "sine":
            t = max(0., time-self.onset_s)
            center = (self.start_m+self.end_m)/2
            amplitude = (self.end_m-self.start_m)/2
            w = 2*np.pi/self.duration_s
            return center-amplitude*np.cos(w*t), amplitude*w*np.sin(w*t)
        phase_time = time
        if self.repeat and time >= self.onset_s:
            phase_time = self.onset_s+(time-self.onset_s) % self.duration_s
        m = Motion(self.name, self.start_m, self.end_m, self.family,
                   self.duration_s, self.onset_s)
        q, v = m.reference(phase_time)
        return float(q), float(v)


def tasks(split="train", stage=0):
    if split not in ("train", "validation", "test") or stage not in (0, 1, 2):
        raise ValueError("Unknown hierarchical task split/stage")
    width = {"train": .016, "validation": .012, "test": .014}[split]
    inner = {"train": .008, "validation": .005, "test": .006}[split]
    result = [Task(f"{split}_hold_{q:g}", "hold", q, q)
              for q in (-width, -inner, inner, width)]
    result += [Task(f"{split}_step_{a:g}_{b:g}", "step", a, b)
               for a, b in ((0., width), (0., -width), (-width, width), (width, -width))]
    if stage >= 1:
        width = {"train": .03, "validation": .025, "test": .028}[split]
        result += [Task(f"{split}_wide_hold_{q:g}","hold",q,q) for q in (-width,width)]
        result += [Task(f"{split}_wide_step_{a:g}_{b:g}","step",a,b)
                   for a,b in ((0.,width),(0.,-width),(-width,width),(width,-width))]
        result += [Task(f"{split}_reach_{sign}", "reach", 0., sign*width, 2.) for sign in (-1, 1)]
        for family in ("oscillate", "fast_up", "slow_up", "sine"):
            result.append(Task(f"{split}_{family}", family, -width, width,
                               {"train": 4.8, "validation": 5.2, "test": 5.6}[split], repeat=True))
    if stage >= 2:
        outer = {"train": .04, "validation": .035, "test": .038}[split]
        for sign in (-1, 1):
            result.append(Task(f"{split}_outer_hold_{sign}", "hold", sign*outer, sign*outer))
            result.append(Task(f"{split}_outer_step_{sign}", "step", -sign*outer, sign*outer))
        for family in ("sine", "fast_up", "slow_up"):
            result.append(Task(f"{split}_outer_{family}", family, -outer, outer, 6.4, repeat=True))
    return tuple(result)


def executor_bundle(path, components=None):
    """A fixed chart fitted to TRAIN reference codes, not action teacher labels."""
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model, env, metadata = load_motion(path)
    windows = []
    for motion in motions("train", 2):
        env.motion = motion
        # Only evaluate desired reference windows, never simulate future outcomes.
        for time in np.arange(201)*.02:
            qv = np.stack(motion.reference(time+np.arange(21)*.02), axis=-1)
            windows.append(((qv-env.reference_mean)/env.reference_std).ravel())
    with torch.no_grad():
        codes = model.policy.mlp_extractor.encoder(torch.tensor(np.array(windows), dtype=torch.float32)).numpy()
    center = codes.mean(0)
    _, singular, basis_t = np.linalg.svd(codes-center, full_matrices=False)
    if np.sum(singular**2) <= 1e-12:
        raise ValueError("Executor has collapsed reference codes")
    explained = np.cumsum(singular**2)/np.sum(singular**2)
    size = components or max(2, int(np.searchsorted(explained, .995)+1))
    size = min(8, size)
    basis = basis_t[:size].T
    projected = (codes-center)@basis
    scales = np.maximum(np.max(abs(projected), axis=0), .05)
    bundle = {"parent_contract": metadata["contract"], "parent_sha256": metadata["checkpoint_sha256"],
              "weights": copy.deepcopy(model.policy.state_dict()),
              "chart": {"center": center.tolist(), "basis": basis.tolist(), "scales": scales.tolist(),
                        "components": size, "explained_variance": float(explained[size-1]),
                        "fit": "train reference windows only; PCA .995 variance; max train coordinate envelope",
                        "mapping": "z=clip(center+basis@(scales*(2*action-1)),-1,1)"}}
    model.get_env().close()
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return bundle


class Executor:
    def __init__(self, bundle):
        rng = torch.get_rng_state()
        self.policy = MotionPolicy(spaces.Box(-np.inf, np.inf, (54,), dtype=np.float32),
                                   spaces.Box(0., 1., (2,), dtype=np.float32), lambda _: 0.)
        self.policy.load_state_dict(bundle["weights"])
        self.policy.requires_grad_(False).eval()
        torch.set_rng_state(rng)
        self.bundle = bundle
        self.center = np.array(bundle["chart"]["center"])
        self.basis = np.array(bundle["chart"].get("basis",[]))
        self.scales = np.array(bundle["chart"]["scales"])

    def code(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.scales.shape or not np.isfinite(action).all() or np.any((action<0)|(action>1)):
            raise ValueError("Finite bounded code-chart coordinates required")
        if self.bundle['chart'].get('kind')=='hold_curve':
            knots=np.asarray(self.bundle['chart']['knots'])
            axis=np.asarray(self.bundle['chart']['knot_coordinates'])
            return np.array([np.interp(action[0],axis,knots[:,i]) for i in range(8)])
        return np.clip(self.center+self.basis@(self.scales*(2*action-1)), -1., 1.)

    @torch.no_grad()
    def excitation(self, state, code):
        x = torch.as_tensor(np.asarray(state, dtype=np.float32)[None])
        z = torch.as_tensor(np.asarray(code, dtype=np.float32)[None])
        ex = self.policy.mlp_extractor
        latent = ex.policy_net(torch.cat((ex.actor_private(torch.cat((x, z), -1)), ex.predictor(x[:, :8])), -1))
        return self.policy._get_action_dist_from_latent(latent).mode().numpy()[0]


class HierarchyEnv(VerticalMotionEnv):
    def __init__(self, bundle, stage=0, split="train", episode_seconds=6., upper_repeat=1):
        super().__init__(0, split)
        if bundle["parent_contract"]["environment"]["physical"] != self.physical.contract():
            raise ValueError("Executor physics/timing mismatch")
        self.executor = Executor(bundle)
        self.stage = stage
        self.episode_seconds = episode_seconds
        if upper_repeat not in (1,2,3,4,5):raise ValueError('Upper period must be20..100ms in native control intervals')
        self.upper_repeat=upper_repeat
        self.motion = tasks(split, stage)[0]
        self.action_space = spaces.Box(0., 1., (bundle["chart"]["components"],), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (14,), dtype=np.float32)
        self.last_code = self.executor.center.copy()

    def observation(self):
        q, v = self.motion.reference(self.physical.time)
        return np.r_[self.state_observation(), q/.1, v/.5].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.case_index = 0
        available = tasks(self.split, self.stage)
        self.motion = Task(**options["task"]) if options and "task" in options else available[self.case_index % len(available)]
        self.case_index += 1
        self.physical.reset(self.motion.start_m)
        self.previous = self.physical.excitation.copy()
        self.last_code = self.executor.center.copy()
        self.done = False
        return self.observation(), {}

    def step(self, action, *, pulse_N=None):
        code = self.executor.code(action)
        reward=0.;samples=[]
        for i in range(self.upper_repeat):
            if pulse_N is not None:
                self.physical.data.xfrc_applied[1,2]=pulse_N if 2.-1e-9<=self.physical.time<2.1-1e-9 else 0.
            excitation = self.executor.excitation(self.state_observation(), code)
            obs, r, failed, _, info = super().step(excitation)
            reward+=.99**i*r
            truncated = not failed and self.physical.time+1e-9 >= self.episode_seconds
            self.done = failed or truncated
            samples.append([self.physical.time,self.physical.position,self.physical.velocity,
                            info['q_ref'],info['v_ref'],*excitation,*self.physical.activation,
                            *self.physical.forces(),*code])
            if self.done:break
        self.last_code = code.copy()
        info.update(code=code.tolist(), excitation=excitation.tolist(),lower_samples=samples)
        return obs, reward, failed, truncated, info

    def snapshot(self):
        saved = super().snapshot()
        saved["last_code"] = self.last_code.copy()
        return saved

    def restore(self, saved):
        physical = {**saved, "motion": asdict(Motion("temporary", 0., 0.))}
        super().restore(physical)
        self.motion = Task(**saved["motion"])
        self.last_code = saved["last_code"].copy()

    def contract(self):
        return {"schema": "myo.vertical_hierarchy.v2", "physical": self.physical.contract(),
                "inputs": "normalized state12,current desired q/.1,current desired v/.5; no preview or phase",
                "lower_inputs": "state12, reconstructed code8; no task or reference window",
                "action_mapping": self.executor.bundle["chart"],
                "executor_parent": self.executor.bundle["parent_contract"],
                "executor_sha256": self.executor.bundle["parent_sha256"],
                "episode_seconds": self.episode_seconds,"upper_repeat":self.upper_repeat,
                "upper_dt_s":self.upper_repeat*.02,"reward_aggregation":"sum(.99**i * native reward_i)",
                "reward": super().contract()["reward"],
                "tasks": {split: [asdict(t) for t in tasks(split, 2)] for split in ("train", "validation", "test")},
                "state_adapter_sha256": hashlib.sha256(Path(__file__).with_name("vertical_motion.py").read_bytes()).hexdigest(),
                "executor_runtime_sha256": hashlib.sha256(Path(__file__).with_name("vertical_motion_ppo.py").read_bytes()).hexdigest(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


class HighExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(14, (128,)*4)
        self.value_net = mlp(14, (128,)*4)
        self.latent_dim_pi = self.latent_dim_vf = 128

    def forward_actor(self, x):
        return self.encoder(x)

    def forward_critic(self, x):
        return self.value_net(x)

    def forward(self, x):
        return self.forward_actor(x), self.forward_critic(x)


class HighPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = HighExtractor().to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # The chart center is a learned typical code. Explore symmetrically around it.
        with torch.no_grad():
            self.action_net.bias.fill_(float(np.log(np.expm1(3.-.05))))


class HighPPO(PPO):
    def __init__(self, *args, **kwargs):
        self.accepted_steps = self.rejected_steps = 0
        self.last_audit = {}
        super().__init__(*args, **kwargs)

    def train(self):
        from .vertical_motion_ppo import MotionPPO
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        observations = torch.as_tensor(self.rollout_buffer.observations.reshape(-1, 14), device=self.device)
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(observations).distribution)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        accepted_kl, rejected, losses = [], [], []
        proceed = True
        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage)>1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor_loss = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip,1+clip)).mean()
                value_loss = (values.flatten()-batch.returns).square().mean()
                loss = actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted, divergence, _, _ = MotionPPO.guarded_step(self, loss, observations, old)
                if not accepted:
                    rejected.append(divergence if np.isfinite(divergence) else None)
                    proceed = False
                    break
                accepted_kl.append(divergence)
                losses.append(float(loss.detach()))
            self._n_updates += 1
            if not proceed:
                break
        with torch.no_grad():
            d = self.policy.get_distribution(observations).distribution
        ev = float(explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()))
        self.last_audit = {"accepted_steps": self.accepted_steps-before, "rejected_kl": rejected,
            "max_accepted_kl": max(accepted_kl, default=0.), "loss": float(np.mean(losses)) if losses else None,
            "coordinate_mean": d.mean.mean(0).tolist(), "coordinate_std": d.stddev.mean(0).tolist(),
            "critic_explained_variance": ev if np.isfinite(ev) else None}
        self.logger.record("train/exact_kl", self.last_audit["max_accepted_kl"])


def make_high(env, *, seed=0, learning_rate=3e-4, n_steps=None, batch_size=128, n_epochs=10):
    n_steps=n_steps or (256 if env.upper_repeat>1 else 1024)
    model = HighPPO(HighPolicy, env, seed=seed, device="cpu", learning_rate=learning_rate,
        n_steps=n_steps, batch_size=batch_size, n_epochs=n_epochs,
        gamma=.99**env.upper_repeat, gae_lambda=.95**env.upper_repeat,
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        policy_kwargs={"optimizer_class": torch.optim.RMSprop, "optimizer_kwargs": {"alpha": .99, "eps": 1e-5}})
    model.executor_bundle = env.executor.bundle
    model.progress = {"history": [], "stale": 0, "confirmations": 0}
    return model


def save_high(model, env, path):
    path = Path(path)
    wrapper = model.get_env().envs[0]
    model.runtime_checkpoint = {"environment": env.snapshot(), "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "monitor_rewards": copy.deepcopy(getattr(wrapper, "rewards", []))}
    model.hierarchy_contract = env.contract()
    model.save(path)
    metadata = {"contract": env.contract(), "stage": env.stage, "trained_steps": model.num_timesteps,
        "lower_weights_sha256": parameter_hash(env.executor.policy),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    Path(str(path)+".metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')


def load_high(path, *, resume=False):
    path = Path(path)
    metadata = json.loads(Path(str(path)+".metadata.json").read_text())
    if metadata['contract'].get('schema')!='myo.vertical_hierarchy.v2':
        raise ValueError('Hierarchy v2 required; historical v1 experiment needs its archived source')
    if metadata["checkpoint_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Hierarchy checkpoint hash mismatch")
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = HighPPO.load(path, device="cpu", force_reset=False)
    env = HierarchyEnv(model.executor_bundle, metadata["stage"],
                       episode_seconds=metadata["contract"]["episode_seconds"],
                       upper_repeat=metadata['contract']['upper_repeat'])
    if (env.contract() != metadata["contract"] or model.hierarchy_contract != env.contract()
            or parameter_hash(env.executor.policy) != metadata["lower_weights_sha256"]
            or model.num_timesteps != metadata["trained_steps"]):
        raise ValueError("Hierarchy contract or executor identity mismatch")
    model.set_env(env, force_reset=False)
    saved = model.runtime_checkpoint
    env.restore(saved["environment"])
    wrapper = model.get_env().envs[0]
    wrapper.needs_reset = env.done
    wrapper.rewards = saved["monitor_rewards"]
    rng = (saved["python_rng"],saved["numpy_rng"],saved["torch_rng"]) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, metadata


def evaluate_high(model, stage=0, split="validation", samples=False, seconds=6., task_list=None, pulse_N=0.):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training
    cases = []
    try:
        repeat=model.get_env().envs[0].unwrapped.upper_repeat
        env = HierarchyEnv(model.executor_bundle, stage, split, seconds,upper_repeat=repeat)
        for task in task_list or tasks(split, stage):
            obs, _ = env.reset(options={"task": asdict(task)})
            rows = []
            for _ in range(round(seconds/.02)):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, done, info = env.step(action,pulse_N=pulse_N)
                rows.extend(info['lower_samples'])
                if failed or done:
                    break
            a = np.array(rows);error=a[:,1]-a[:,3];ve=a[:,2]-a[:,4]
            # Step commands have an explicit one-second acquisition interval.
            valid = a[:,0] >= (task.onset_s+1. if task.family=="step" else .4)
            good = (abs(error)<=.005)&(abs(ve)<=.03)
            c={"task":asdict(task),"failed":bool(failed),"position_rmse_m":float(np.sqrt(np.mean(error**2))),
               "scored_rmse_m":float(np.sqrt(np.mean(error[valid]**2))) if valid.any() else .3,
               "velocity_rmse_m_s":float(np.sqrt(np.mean(ve**2))),
               "in_tolerance":float(good[valid].mean()) if valid.any() else 0.,
               "passed":bool(not failed and valid.any() and good[valid].mean()>=.9),
               "max_error_m":float(abs(error).max())}
            if samples:c["samples"]=a.tolist()
            cases.append(c)
        env.close()
    finally:
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
        model.policy.set_training_mode(mode)
    return {"passed":sum(c["passed"] for c in cases),"total":len(cases),"failures":sum(c["failed"] for c in cases),
            "position_rmse_m":float(np.mean([c["position_rmse_m"] for c in cases])),
            "scored_rmse_m":float(np.mean([c["scored_rmse_m"] for c in cases])),"cases":cases}
