"""Causal reference-window tasks on the unchanged series-elastic vertical rig."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .vertical_muscles import VerticalConfig, VerticalMuscles
from .vertical_precision import PRECISION_REWARD, position_reward


@dataclass(frozen=True)
class Motion:
    name: str
    start_m: float
    end_m: float
    family: str = "reach"
    duration_s: float = 2.
    onset_s: float = .4
    stage: int = 0

    def reference(self, time):
        """C2 quintic segments, followed by a genuinely stationary endpoint."""
        t = np.asarray(time, dtype=float)
        if self.family == "hold":
            return np.full_like(t, self.start_m), np.zeros_like(t)
        if self.family == "reach":
            phase = np.clip((t-self.onset_s)/self.duration_s, 0., 1.)
            delta = self.end_m-self.start_m
            q = self.start_m+delta*(10*phase**3-15*phase**4+6*phase**5)
            v = delta/self.duration_s*30*phase**2*(1-phase)**2
            return q, v
        # A smooth out-and-back cycle; differing half durations give asymmetry.
        first = self.duration_s*(.3 if self.family == "fast_up" else
                                 .7 if self.family == "slow_up" else .5)
        left = Motion("left", self.start_m, self.end_m, duration_s=first,
                      onset_s=self.onset_s)
        right = Motion("right", self.end_m, self.start_m,
                       duration_s=self.duration_s-first, onset_s=self.onset_s+first)
        q1, v1 = left.reference(t)
        q2, v2 = right.reference(t)
        return np.where(t < right.onset_s, q1, q2), np.where(t < right.onset_s, v1, v2)


def motions(split="train", stage=0):
    """Whole trajectories with disjoint parameter combinations, no sample split."""
    if split not in ("train", "validation", "test") or stage not in (0, 1, 2):
        raise ValueError("Unknown trajectory split or curriculum stage")
    amplitude = {"train": .016, "validation": .012, "test": .014}[split]
    duration = {"train": 2., "validation": 2.2, "test": 1.8}[split]
    center = {"train": 0., "validation": .004, "test": -.003}[split]
    result = [Motion(f"{split}_hold_{q:g}", q, q, "hold")
              for q in (-amplitude, center, amplitude)]
    for start, end in ((0., amplitude), (0., -amplitude),
                       (-amplitude, 0.), (amplitude, 0.)):
        result.append(Motion(f"{split}_reach_{start:g}_{end:g}", start, end,
                             duration_s=duration))
    if stage >= 1:
        width = {"train": .045, "validation": .035, "test": .04}[split]
        for start, end in ((0., width), (0., -width), (-width, width), (width, -width)):
            result.append(Motion(f"{split}_wide_{start:g}_{end:g}", start, end,
                                 duration_s=2.4, stage=1))
    if stage >= 2:
        for family in ("oscillate", "fast_up", "slow_up"):
            for sign in (-1, 1):
                result.append(Motion(f"{split}_{family}_{sign}", 0., sign*amplitude,
                                     family, duration_s=2.8, stage=2))
    return tuple(result)


TIMES = np.arange(21)*.02
EPISODE_SECONDS = 4.
REWARD = {**PRECISION_REWARD, "velocity_reference": "v_ref at endpoint of interval",
          "position_reference": "q_ref at endpoint of interval"}


def reference_normalization():
    # Use only train trajectories, including later planned curriculum stages.
    pairs = [np.stack(m.reference(np.arange(201)*.02), axis=-1)
             for m in motions("train", 2)]
    samples = np.concatenate(pairs)
    return {"mean": samples.mean(0).tolist(),
            "std": np.maximum(samples.std(0), [.01, .02]).tolist(),
            "source": "all stage-2 train trajectory frames only; pooled q/v; floors .01m/.02m_s"}


class VerticalMotionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, stage=0, split="train"):
        super().__init__()
        self.physical = VerticalMuscles(VerticalConfig(variant=4))
        self.stage, self.split, self.case_index = stage, split, 0
        self.action_space = spaces.Box(0., 1., (2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (54,), dtype=np.float32)
        self.previous = np.zeros(2)
        self.motion = motions(split, stage)[0]
        self.done = True
        norm = reference_normalization()
        self.reference_mean, self.reference_std = np.array(norm["mean"]), np.array(norm["std"])

    def state_observation(self):
        state = self.physical.state().copy()
        state[0] /= .1
        state[1] /= .5
        state[2:4] = (state[2:4]-.48)/.1
        state[4:] = 2*state[4:]-1
        return np.r_[state, 2*self.previous-1].astype(np.float32)

    def reference_window(self):
        pairs = np.stack(self.motion.reference(self.physical.time+TIMES), axis=-1)
        return ((pairs-self.reference_mean)/self.reference_std).ravel().astype(np.float32)

    def observation(self):
        return np.r_[self.state_observation(), self.reference_window()].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.case_index = 0
        available = motions(self.split, self.stage)
        self.motion = (Motion(**options["motion"]) if options and "motion" in options
                       else available[self.case_index % len(available)])
        self.case_index += 1
        self.physical.reset(self.motion.start_m)
        self.previous = self.physical.excitation.copy()
        self.done = False
        return self.observation(), {}

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the completed motion episode")
        action = np.asarray(action, dtype=float)
        failed = False
        try:
            self.physical.step(action)
        except RuntimeError as exc:
            if "left the benchmark workspace" not in str(exc):
                raise
            failed = True
        qref, vref = map(float, self.motion.reference(self.physical.time))
        error = self.physical.position-qref
        velocity_error = self.physical.velocity-vref
        parts = {
            "position": float(position_reward(error)),
            "velocity": float(REWARD["velocity_weight"]*np.exp(-(velocity_error/REWARD["velocity_scale_m_s"])**2)),
            "effort": -float(REWARD["excitation_squared_weight"]*np.mean(action**2)),
            "command_change": -float(REWARD["excitation_change_weight"]*np.mean((action-self.previous)**2)),
            "physical_failure": REWARD["physical_failure"] if failed else 0.,
        }
        self.previous = action.copy()
        truncated = not failed and self.physical.time+1e-9 >= EPISODE_SECONDS
        self.done = failed or truncated
        info = {"physical_failure": failed, "reward_components": parts,
                "raw_reward": float(sum(parts.values())), "q_ref": qref, "v_ref": vref,
                "error_m": error, "velocity_error_m_s": velocity_error}
        return self.observation(), REWARD["training_multiplier"]*info["raw_reward"], failed, truncated, info

    def snapshot(self):
        return {"physical": self.physical.snapshot(), "previous": self.previous.copy(),
                "motion": asdict(self.motion), "stage": self.stage, "split": self.split,
                "case_index": self.case_index, "done": self.done}

    def restore(self, saved):
        self.physical.restore(saved["physical"])
        self.previous = saved["previous"].copy()
        self.motion = Motion(**saved["motion"])
        self.stage, self.split = saved["stage"], saved["split"]
        self.case_index, self.done = saved["case_index"], saved["done"]

    def contract(self):
        return {"schema": "myo.vertical_motion.v1", "physical": self.physical.contract(),
                "state_names": self.physical.contract()["state_names"]+
                               ["previous_excitation/upper", "previous_excitation/lower"],
                "observation_order": "state12, interleaved normalized q_ref/v_ref for offsets 0..400ms",
                "reference_offsets_s": TIMES.tolist(), "normalization": reference_normalization(),
                "reward": REWARD, "episode_seconds": EPISODE_SECONDS,
                "dataset": {split: [asdict(m) for m in motions(split, 2)]
                            for split in ("train", "validation", "test")},
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def evaluate(model, stage=0, split="validation", keep_samples=False):
    """Full-trajectory quality; evaluation cannot spend the training RNG."""
    import random
    import torch
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training
    cases = []
    try:
        env = VerticalMotionEnv(stage, split)
        for motion in motions(split, stage):
            obs, _ = env.reset(options={"motion": asdict(motion)})
            rows, parts, codes = [], [], []
            for _ in range(200):
                with torch.no_grad():
                    codes.append(model.policy.mlp_extractor.encode(torch.as_tensor(obs[None])).numpy()[0])
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, done, info = env.step(action)
                rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                             info["q_ref"], info["v_ref"], *action, *env.physical.activation,
                             *env.physical.forces()])
                parts.append(list(info["reward_components"].values()))
                if failed or done:
                    break
            a = np.array(rows)
            e, ve = a[:, 1]-a[:, 3], a[:, 2]-a[:, 4]
            good = (abs(e) <= .005) & (abs(ve) <= .03)
            tail = a[:, 0] >= 3.-1e-9
            case = {"motion": asdict(motion), "failed": bool(failed),
                    "position_rmse_m": float(np.sqrt(np.mean(e**2))),
                    "velocity_rmse_m_s": float(np.sqrt(np.mean(ve**2))),
                    "max_error_m": float(np.max(abs(e))), "in_tolerance": float(good.mean()),
                    "tail_rmse_m": float(np.sqrt(np.mean(e[tail]**2))) if tail.any() else None,
                    "passed": bool(not failed and good.mean() >= .9),
                    "mean_activation_squared": float(np.mean(a[:, 7:9]**2)),
                    "opposing_force_N": float(np.minimum(a[:, 9], a[:, 10]).mean()),
                    "reward_components_mean": dict(zip(info["reward_components"], np.mean(parts, axis=0).tolist())),
                    "code_mean": np.mean(codes, axis=0).tolist(), "last_position_m": float(a[-1, 1])}
            if keep_samples:
                case["samples"] = a.tolist()
            cases.append(case)
        env.close()
    finally:
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        model.policy.set_training_mode(mode)
    return {"passed": sum(c["passed"] for c in cases), "total": len(cases),
            "failures": sum(c["failed"] for c in cases),
            "position_rmse_m": float(np.mean([c["position_rmse_m"] for c in cases])),
            "velocity_rmse_m_s": float(np.mean([c["velocity_rmse_m_s"] for c in cases])),
            "cases": cases}


def rank(result):
    return (result["failures"], -result["passed"], result["position_rmse_m"])
