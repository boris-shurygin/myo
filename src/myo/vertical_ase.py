"""ASE equations on the existing vertical muscle plant; no CALM conditioning.

Method reference: Peng et al., ASE (SIGGRAPH 2022), sections 5--8.
Executable choices are documented in docs/ase-reproduction-protocol.md.
The upstream code is a read-only research reference, not a dependency.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vertical_muscles import VerticalConfig, VerticalMuscles, heuristic


UPSTREAM_COMMIT = "6f9b4f1f289603eee6a4f45d082bc6e6d83fecec"
FAMILIES = ("sine", "steps", "multisine")


@dataclass(frozen=True)
class ASEConfig:
    seed: int = 0
    num_envs: int = 32
    horizon: int = 32
    minibatch: int = 128
    auxiliary_batch: int = 32
    epochs: int = 6
    units: tuple[int, ...] = (1024, 1024, 512)
    style_units: tuple[int, ...] = (512, 256)
    latent_dim: int = 64
    history_frames: int = 10
    latent_min: int = 1
    latent_max: int = 150
    episode_steps: int = 300
    learning_rate: float = 2e-5
    log_std: float = -2.9
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    replay_capacity: int = 200000
    demo_capacity: int = 200000
    demo_refresh: int = 512
    replay_keep: float = .01


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    root = Path(__file__).parent
    names = ("vertical_ase.py", "vertical_muscles.py", "muscle.py", "delay.py", "fatigue.py")
    return {name: sha256(root / name) for name in names}


def mlp(inputs, units):
    layers = []
    for width in units:
        layers += [nn.Linear(inputs, width), nn.ReLU()]
        inputs = width
    return nn.Sequential(*layers)


class ASENetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.style = nn.Sequential(mlp(config.latent_dim, config.style_units),
                                   nn.Linear(config.style_units[-1], config.latent_dim), nn.Tanh())
        self.actor = mlp(10 + config.latent_dim, config.units)
        self.critic = mlp(10 + config.latent_dim, config.units)
        self.mean = nn.Linear(config.units[-1], 2)
        self.value = nn.Linear(config.units[-1], 1)
        self.motion = mlp(2 * config.history_frames, config.units)
        self.discriminator = nn.Linear(config.units[-1], 1)
        self.encoder = nn.Linear(config.units[-1], config.latent_dim)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        for layer in (self.discriminator, self.encoder):
            nn.init.uniform_(layer.weight, -.1, .1)

    def action_mean(self, state, code):
        return self.mean(self.actor(torch.cat((state, self.style(code)), -1)))

    def value_prediction(self, state, code):
        return self.value(self.critic(torch.cat((state, code), -1))).squeeze(-1)

    def motion_predictions(self, history):
        features = self.motion(history)
        return self.discriminator(features).squeeze(-1), F.normalize(self.encoder(features), dim=-1)


class Moments:
    """Running statistics frozen throughout each rollout/update block."""
    def __init__(self, size):
        self.mean = torch.zeros(size, dtype=torch.float64)
        self.var = torch.ones(size, dtype=torch.float64)
        self.count = 1e-4

    def update(self, x):
        x = x.detach().double().reshape(-1, self.mean.numel())
        n = len(x)
        if not n:
            return
        delta = x.mean(0) - self.mean
        total = self.count + n
        self.var = (self.var * self.count + x.var(0, unbiased=False) * n
                    + delta.square() * self.count * n / total) / total
        self.mean += delta * n / total
        self.count = total

    def normalize(self, x, clip=True):
        result = ((x.double() - self.mean) / torch.sqrt(self.var + 1e-5)).float()
        return result.clamp(-5, 5) if clip else result

    def denormalize(self, x):
        return (x.double() * torch.sqrt(self.var + 1e-5) + self.mean).float()


def sphere(count, dimension, generator):
    return F.normalize(torch.randn(count, dimension, generator=generator), dim=-1)


def gaussian_log_prob(actions, mean, log_std):
    # Likelihood belongs to the sampled unbounded action, before actuator clipping.
    return torch.distributions.Normal(mean.double(), np.exp(log_std)).log_prob(actions.double()).sum(-1)


def excitation(actions):
    return .5 * (actions.clamp(-1, 1) + 1)


def intrinsic_rewards(logits, prediction, code):
    style = 2 * F.softplus(logits).clamp(max=-np.log(1e-4))
    skill = (prediction * code).sum(-1).clamp_min(0)
    return .5 * style + .5 * skill, style, skill


def diversity_loss(first, second, code, other_code):
    action_distance = (first.clamp(-1, 1) - second.clamp(-1, 1)).square().mean(-1)
    code_distance = .5 * (1 - (code * other_code).sum(-1))
    return (action_distance / (code_distance + 1e-5) - 1).square()


def gae(rewards, values, next_values, done, config):
    advantage = torch.zeros_like(rewards)
    tail = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        residual = rewards[t] + config.gamma * next_values[t] - values[t]
        tail = residual + config.gamma * config.gae_lambda * (~done[t]) * tail
        advantage[t] = tail
    return advantage, advantage + values


class Ring:
    def __init__(self, capacity, width):
        self.data = torch.zeros(capacity, width)
        self.head = self.total = 0

    def add(self, values):
        values = values.detach()
        if len(values) > len(self.data):
            values = values[-len(self.data):]
        n = len(values)
        first = min(n, len(self.data) - self.head)
        self.data[self.head:self.head + first] = values[:first]
        if n > first:
            self.data[:n-first] = values[first:]
        self.head = (self.head + n) % len(self.data)
        self.total += n

    def sample(self, count, generator):
        return self.data[torch.randint(min(self.total, len(self.data)), (count,), generator=generator)]


def generate_dataset(path, seconds=12.):
    """Record real physical trajectories; teacher actions never become labels."""
    records = {}
    for split, versions in (("train", range(4)), ("validation", (4,)), ("test", (5,))):
        clips = []
        for family in FAMILIES:
            for version in versions:
                plant = VerticalMuscles(VerticalConfig(variant=4))
                plant.reset()
                pairs, snapshots = [], []
                for _ in range(round(seconds / plant.config.dt) + 1):
                    pairs.append([plant.position, plant.velocity])
                    snapshots.append(plant.snapshot())
                    if len(pairs) <= round(seconds / plant.config.dt):
                        plant.step(heuristic(plant, family, version))
                clips.append({"family": family, "version": version,
                              "pairs": np.asarray(pairs, dtype=np.float32), "snapshots": snapshots})
        records[split] = clips
    contract = VerticalMuscles(VerticalConfig(variant=4)).contract()
    bundle = {"schema": "myo.ase.motion_records.v1", "physical_contract": contract,
              "sources": source_hashes(), "seconds": seconds, "records": records}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, path)
    summary = {"schema": bundle["schema"], "sha256": sha256(path), "seconds": seconds,
               "splits": {s: {"clips": len(cs), "frames": sum(len(c["pairs"]) for c in cs),
                              "q_min_m": min(float(c["pairs"][:, 0].min()) for c in cs),
                              "q_max_m": max(float(c["pairs"][:, 0].max()) for c in cs),
                              "max_abs_v_m_s": max(float(abs(c["pairs"][:, 1]).max()) for c in cs)}
                          for s, cs in records.items()}, "physical_contract": contract}
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


class MotionDataset:
    def __init__(self, path, frames=10):
        self.path = str(path)
        self.sha = sha256(path)
        self.bundle = torch.load(path, weights_only=False, map_location="cpu")
        self.records = self.bundle["records"]
        self.frames = frames
        if self.bundle["physical_contract"] != VerticalMuscles(VerticalConfig(variant=4)).contract():
            raise ValueError("Incompatible recorded muscle physics")

    def windows(self, split, count, rng):
        rows = []
        clips = self.records[split]
        for _ in range(count):
            clip = clips[int(rng.integers(len(clips)))]
            t = int(rng.integers(self.frames-1, len(clip["pairs"])))
            rows.append(clip["pairs"][t - np.arange(self.frames)].ravel())
        return torch.as_tensor(np.asarray(rows), dtype=torch.float32)


class ASEWorld:
    def __init__(self, dataset, config):
        self.dataset, self.config = dataset, config
        self.plants = [VerticalMuscles(VerticalConfig(variant=4)) for _ in range(config.num_envs)]
        self.history = np.zeros((config.num_envs, config.history_frames, 2), dtype=np.float32)
        self.age = np.zeros(config.num_envs, dtype=np.int64)

    def reset_one(self, index, rng):
        plant = self.plants[index]
        if rng.random() < .5:
            clips = self.dataset.records["train"]
            clip = clips[int(rng.integers(len(clips)))]
            t = int(rng.integers(self.config.history_frames-1, len(clip["pairs"])))
            plant.restore(clip["snapshots"][t])
            self.history[index] = clip["pairs"][t - np.arange(self.config.history_frames)]
        else:
            plant.reset()
            self.history[index] = [plant.position, plant.velocity]
        self.age[index] = 0

    def state(self):
        return torch.as_tensor(np.stack([p.state() for p in self.plants]))

    def step(self, commands):
        terminal = np.zeros(self.config.num_envs, dtype=bool)
        for i, (plant, command) in enumerate(zip(self.plants, commands)):
            try:
                plant.step(command)
                terminal[i] = abs(plant.position) > .25
            except RuntimeError:
                terminal[i] = True
            self.history[i, 1:] = self.history[i, :-1].copy()
            self.history[i, 0] = [plant.position, plant.velocity]
        self.age += 1
        truncated = self.age >= self.config.episode_steps
        return self.state(), torch.as_tensor(terminal), torch.as_tensor(terminal | truncated)

    def snapshot(self):
        return {"plants": [p.snapshot() for p in self.plants], "history": self.history.copy(),
                "age": self.age.copy()}

    def restore(self, saved):
        for plant, state in zip(self.plants, saved["plants"]):
            plant.restore(state)
        self.history, self.age = saved["history"].copy(), saved["age"].copy()


class ASETrainer:
    def __init__(self, dataset, config=ASEConfig()):
        self.dataset, self.config = dataset, config
        torch.manual_seed(config.seed)
        self.generator = torch.Generator().manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.network = ASENetwork(config)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate, eps=1e-8)
        self.observation_moments, self.motion_moments, self.value_moments = Moments(10), Moments(2*config.history_frames), Moments(1)
        self.replay = Ring(config.replay_capacity, 2*config.history_frames)
        self.demo = Ring(config.demo_capacity, 2*config.history_frames)
        self.demo.add(dataset.windows("train", config.demo_capacity, self.rng))
        self.world = ASEWorld(dataset, config)
        for i in range(config.num_envs):
            self.world.reset_one(i, self.rng)
        self.codes = sphere(config.num_envs, config.latent_dim, self.generator)
        self.remaining = torch.randint(config.latent_min, config.latent_max, (config.num_envs,), generator=self.generator)
        self.random_probabilities = 1 - torch.exp(10*(torch.linspace(0, 1, config.num_envs)-1))
        self.random_probabilities[0], self.random_probabilities[-1] = 1., 0.
        self.steps = self.updates = 0

    @torch.no_grad()
    def collect(self):
        c, net = self.config, self.network
        rows = {k: [] for k in ("state", "normalized_state", "code", "action", "mean", "log_prob", "mask",
                                "history", "value", "next_value", "done", "terminal", "reward", "style", "skill")}
        for _ in range(c.horizon):
            state = self.world.state()
            normalized = self.observation_moments.normalize(state)
            code = self.codes.clone()
            mean = net.action_mean(normalized, code)
            mask = torch.rand(c.num_envs, generator=self.generator) < self.random_probabilities
            action = mean + torch.randn(mean.shape, generator=self.generator) * np.exp(c.log_std) * mask[:, None]
            value = self.value_moments.denormalize(net.value_prediction(normalized, code).unsqueeze(-1)).squeeze(-1)
            next_state, terminal, done = self.world.step(excitation(action).numpy())
            history = torch.as_tensor(self.world.history.reshape(c.num_envs, -1).copy())
            logit, predicted = net.motion_predictions(self.motion_moments.normalize(history))
            reward, style, skill = intrinsic_rewards(logit, predicted, code)
            # Upstream bootstraps the executed code at the real endpoint, before resampling.
            next_value = self.value_moments.denormalize(net.value_prediction(
                self.observation_moments.normalize(next_state), code).unsqueeze(-1)).squeeze(-1)
            next_value[terminal] = 0
            values = (state, normalized, code, action, mean, gaussian_log_prob(action, mean, c.log_std), mask,
                      history, value, next_value, done, terminal, reward, style, skill)
            for key, tensor in zip(rows, values):
                rows[key].append(tensor.clone())
            self.remaining -= 1
            reset_codes = (self.remaining <= 0) | done
            ids = torch.where(reset_codes)[0]
            if len(ids):
                self.codes[ids] = sphere(len(ids), c.latent_dim, self.generator)
                self.remaining[ids] = torch.randint(c.latent_min, c.latent_max, (len(ids),), generator=self.generator)
            for i in torch.where(done)[0].tolist():
                self.world.reset_one(i, self.rng)
        batch = {key: torch.stack(value) for key, value in rows.items()}
        batch["advantage"], batch["return"] = gae(batch["reward"], batch["value"], batch["next_value"], batch["done"], c)
        self.steps += c.num_envs*c.horizon
        return {key: value.flatten(0, 1) for key, value in batch.items()}

    def update(self, batch):
        c, net = self.config, self.network
        count = len(batch["state"])
        self.demo.add(self.dataset.windows("train", c.demo_refresh, self.rng))
        demo = self.demo.sample(count, self.generator)
        replay = self.replay.sample(count, self.generator) if self.replay.total else batch["history"]
        motion = self.motion_moments.normalize(batch["history"])
        replay = self.motion_moments.normalize(replay)
        demo = self.motion_moments.normalize(demo)
        mask = batch["mask"]
        advantage = batch["advantage"]
        advantage = (advantage - advantage[mask].mean()) / (advantage[mask].std(unbiased=False) + 1e-8)
        self.value_moments.update(batch["return"][:, None])
        target = self.value_moments.normalize(batch["return"][:, None], clip=False).squeeze(-1)
        logs = []
        for _ in range(c.epochs):
            permutation = torch.randperm(count, generator=self.generator)
            for ids in permutation.split(c.minibatch):
                aux = ids[:c.auxiliary_batch]
                active = mask[ids].float()
                denominator = active.sum().clamp_min(1)
                state, code = batch["normalized_state"][ids], batch["code"][ids]
                mean = net.action_mean(state, code)
                log_prob = gaussian_log_prob(batch["action"][ids], mean, c.log_std)
                ratio = (log_prob - batch["log_prob"][ids]).exp()
                a = advantage[ids]
                policy_loss = (torch.maximum(-a*ratio, -a*ratio.clamp(1-c.clip, 1+c.clip))*active).sum()/denominator
                value_loss = (net.value_prediction(state, code)-target[ids]).square().mean()
                bound = ((mean-1).clamp_min(0).square()+(mean+1).clamp_max(0).square()).sum(-1)
                bound_loss = (bound*active).sum()/denominator
                real = demo[aux].detach().requires_grad_(True)
                positive, _ = net.motion_predictions(real)
                negative, _ = net.motion_predictions(torch.cat((motion[aux], replay[aux])))
                _, encoded = net.motion_predictions(motion[aux])
                encoder_loss = -(encoded*batch["code"][aux]).sum(-1).mean()
                bce = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
                gradient = torch.autograd.grad(positive.sum(), real, create_graph=True)[0]
                penalty = gradient.square().sum(-1).mean()
                decay = sum(layer.weight.square().sum() for layer in net.motion.modules() if isinstance(layer, nn.Linear))
                decay = decay + net.discriminator.weight.square().sum()
                disc_loss = bce + 5*penalty + .01*net.discriminator.weight.square().sum() + 1e-4*decay
                other = sphere(len(ids), c.latent_dim, self.generator)
                div = diversity_loss(mean, net.action_mean(state, other), code, other)
                div_loss = (div*active).sum()/denominator
                loss = policy_loss + 5*value_loss + 10*bound_loss + 5*disc_loss + 5*encoder_loss + .01*div_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite ASE joint loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()):
                    raise FloatingPointError("Nonfinite ASE gradient")
                self.optimizer.step()
                self.updates += 1
                with torch.no_grad():
                    new_mean = net.action_mean(state, code)
                    kl = ((new_mean-batch["mean"][ids]).square()/(2*np.exp(2*c.log_std))).sum(-1).mean()
                logs.append({"policy_loss": float(policy_loss.detach()), "value_loss": float(value_loss.detach()),
                             "disc_loss": float(disc_loss.detach()), "bce": float(bce.detach()),
                             "gradient_penalty": float(penalty.detach()), "encoder_loss": float(encoder_loss.detach()),
                             "diversity_loss": float(div_loss.detach()), "kl": float(kl),
                             "disc_real_accuracy": float((positive > 0).float().mean()),
                             "disc_fake_accuracy": float((negative < 0).float().mean())})
        keep = batch["history"]
        if self.replay.total > c.replay_capacity:
            keep = keep[torch.rand(count, generator=self.generator) < c.replay_keep]
        self.replay.add(keep)
        # Changing input statistics only after PPO preserves old/new likelihood coordinates.
        self.observation_moments.update(batch["state"])
        self.motion_moments.update(torch.cat((batch["history"], self.demo.sample(count, self.generator))))
        return {"steps": self.steps, "updates": self.updates,
                **{k: float(np.mean([row[k] for row in logs])) for k in logs[0]},
                "reward_mean": float(batch["reward"].mean()), "reward_std": float(batch["reward"].std()),
                "style_mean": float(batch["style"].mean()), "skill_mean": float(batch["skill"].mean()),
                "terminal_count": int(batch["terminal"].sum()), "done_count": int(batch["done"].sum()),
                "stochastic_fraction": float(batch["mask"].float().mean()),
                "action_mean": batch["action"].mean(0).tolist(), "action_std": batch["action"].std(0).tolist()}

    def contract(self):
        return {"schema": "myo.vertical_ase.v1", "config": asdict(self.config),
                "dataset_sha256": self.dataset.sha, "sources": source_hashes(),
                "physical_contract": self.dataset.bundle["physical_contract"],
                "upstream_commit": UPSTREAM_COMMIT, "predictor": None,
                "actor_input": self.world.plants[0].contract()["state_names"] + [f"latent/{i}" for i in range(self.config.latent_dim)],
                "motion_input": [f"past/{age}/{channel}" for age in range(self.config.history_frames) for channel in ("position_m", "velocity_m_s")],
                "action_mapping": "excitation=(clip(raw_gaussian,-1,1)+1)/2; log_prob on raw action"}

    def save(self, path, protocol_identity, monitor=None):
        payload = {"contract": self.contract(), "protocol_identity": protocol_identity,
                   "network": self.network.state_dict(), "optimizer": self.optimizer.state_dict(),
                   "world": self.world.snapshot(), "codes": self.codes, "remaining": self.remaining,
                   "moments": (self.observation_moments, self.motion_moments, self.value_moments),
                   "replay": self.replay, "demo": self.demo, "steps": self.steps, "updates": self.updates,
                   "generator": self.generator.get_state(), "numpy_rng": self.rng.bit_generator.state,
                   "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(), "monitor": monitor}
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    def load(self, path, protocol_identity):
        payload = torch.load(path, weights_only=False, map_location="cpu")
        if payload["contract"] != self.contract() or payload["protocol_identity"] != protocol_identity:
            raise ValueError("Incompatible ASE checkpoint: physics, data, source or protocol")
        self.network.load_state_dict(payload["network"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.world.restore(payload["world"])
        self.codes, self.remaining = payload["codes"], payload["remaining"]
        self.observation_moments, self.motion_moments, self.value_moments = payload["moments"]
        self.replay, self.demo = payload["replay"], payload["demo"]
        self.steps, self.updates = payload["steps"], payload["updates"]
        self.generator.set_state(payload["generator"])
        self.rng.bit_generator.state = payload["numpy_rng"]
        torch.set_rng_state(payload["torch_rng"])
        random.setstate(payload["python_rng"])
        return payload["monitor"]


def evaluation_panel(dataset, split="validation"):
    rng = np.random.default_rng(6002 if split == "validation" else 6003)
    reference = dataset.windows(split, 1024, rng)
    train = dataset.windows("train", 1024, np.random.default_rng(6004))
    pairs = np.concatenate([c["pairs"] for c in dataset.records["train"]])
    scale = torch.as_tensor(np.tile(np.maximum(pairs.std(0), [.001, .001]), dataset.frames)).float()
    calibration = (reference if split == "validation" else
                   dataset.windows("validation", 1024, np.random.default_rng(6002)))
    distance = torch.cdist(calibration/scale, train/scale) / np.sqrt(reference.shape[1])
    threshold = float(torch.quantile(distance.min(1).values, .95))
    return {"split": split, "reference": reference, "scale": scale, "threshold": threshold}


@torch.no_grad()
def evaluate(trainer, panel, *, sampled_seed=None, codes_count=16):
    c, net = trainer.config, trainer.network
    generator = torch.Generator().manual_seed(6001)
    codes = sphere(codes_count, c.latent_dim, generator)
    noise = torch.Generator().manual_seed(801 if sampled_seed is None else sampled_seed)
    plants = [VerticalMuscles(VerticalConfig(variant=4)) for _ in range(codes_count*3)]
    starts = np.repeat([-.04, 0., .04], codes_count)
    z = codes.repeat(3, 1)
    histories = np.zeros((len(plants), c.history_frames, 2), dtype=np.float32)
    for i, plant in enumerate(plants):
        plant.reset(float(starts[i]))
        histories[i] = [plant.position, plant.velocity]
    alive = np.ones(len(plants), dtype=bool)
    windows, all_style, all_skill = [], [], []
    traces = [[] for _ in plants]
    for step in range(50):
        state = torch.as_tensor(np.stack([p.state() for p in plants]))
        mean = net.action_mean(trainer.observation_moments.normalize(state), z)
        action = mean
        if sampled_seed is not None:
            action = mean + torch.randn(mean.shape, generator=noise) * np.exp(c.log_std)
        commands = excitation(action).numpy()
        for i, plant in enumerate(plants):
            if not alive[i]:
                continue
            try:
                plant.step(commands[i])
                alive[i] = abs(plant.position) <= .25
            except RuntimeError:
                alive[i] = False
            histories[i, 1:] = histories[i, :-1].copy()
            histories[i, 0] = [plant.position, plant.velocity]
            traces[i].append([float(plant.position), float(plant.velocity)])
        if step >= c.history_frames-1 and alive.any():
            raw = torch.as_tensor(histories.reshape(len(plants), -1)[alive].copy())
            logit, predicted = net.motion_predictions(trainer.motion_moments.normalize(raw))
            _, style, skill = intrinsic_rewards(logit, predicted, z[alive])
            windows.append(raw)
            all_style.extend(style.tolist())
            all_skill.extend(skill.tolist())
    if windows:
        generated = torch.cat(windows)
        dist = torch.cdist(generated/panel["scale"], panel["reference"]/panel["scale"]) / np.sqrt(generated.shape[1])
        forward, backward = dist.min(1).values, dist.min(0).values
        metric = float(.5*(forward.mean()+backward.mean()))
        precision, coverage = float((forward <= panel["threshold"]).float().mean()), float((backward <= panel["threshold"]).float().mean())
    else:
        metric, precision, coverage = 1e6, 0., 0.
    displacements = [float(p.position-start) for p, start in zip(plants, starts)]
    center = np.asarray(displacements[codes_count:2*codes_count])
    center_alive = alive[codes_count:2*codes_count]
    directions = {"up": bool(np.any((center >= .005) & center_alive)),
                  "down": bool(np.any((center <= -.005) & center_alive)),
                  "hold": bool(np.any((abs(center) <= .003) & center_alive))}
    failures = int((~alive).sum())
    success = failures/len(plants) <= .05 and precision >= .8 and coverage >= .8 and all(directions.values())
    return {"steps": trainer.steps, "split": panel["split"], "sampled_seed": sampled_seed,
            "metric": metric, "failures": failures, "cases": len(plants), "success": bool(success),
            "precision": precision, "coverage": coverage, "threshold": panel["threshold"],
            "directions": directions, "displacements_m": displacements, "alive": alive.tolist(),
            "center_displacement_std_m": float(center.std()),
            "style_reward_mean": float(np.mean(all_style)) if all_style else 0.,
            "skill_reward_mean": float(np.mean(all_skill)) if all_skill else 0.,
            "codes": codes.tolist(), "traces_qv": traces}
