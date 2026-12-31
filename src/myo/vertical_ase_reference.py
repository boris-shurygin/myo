"""ASE v1.1: RunningMeanStd and replay semantics of pinned rl-games 1.1.4.

Separate backend preserves the already archived v1.0 implementation.
See docs/ase-reference-protocol.md for the deliberate fidelity correction.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vertical_ase import (ASEConfig, ASETrainer, Moments, Ring, diversity_loss,
                           gaussian_log_prob, sha256, sphere)


class ReferenceMoments(Moments):
    def __init__(self, size):
        super().__init__(size)
        self.count = 1.

    def update(self, x):
        x = x.detach().float().reshape(-1, self.mean.numel())
        n = len(x)
        if not n:
            return
        batch_mean, batch_var = x.mean(0), x.var(0)
        delta = batch_mean - self.mean
        total = self.count+n
        self.mean = self.mean+delta*n/total
        self.var = (self.var*self.count+batch_var*n+delta**2*self.count*n/total)/total
        self.count = total

    def normalize(self, x, clip=True):
        # Upstream clips both observations and normalized value targets.
        return ((x-self.mean.float())/torch.sqrt(self.var.float()+1e-5)).clamp(-5, 5)

    def denormalize(self, x):
        return torch.sqrt(self.var.float()+1e-5)*x.clamp(-5, 5)+self.mean.float()


class ReferenceRing(Ring):
    def __init__(self, capacity, width, generator):
        super().__init__(capacity, width)
        self.sample_order = torch.randperm(capacity, generator=generator)
        self.sample_head = 0

    def sample(self, count, generator):
        index = torch.arange(self.sample_head, self.sample_head+count) % len(self.data)
        chosen = self.sample_order[index]
        if self.total < len(self.data):
            chosen = chosen % self.head
        sampled = self.data[chosen]
        self.sample_head += count
        if self.sample_head >= len(self.data):
            self.sample_order = torch.randperm(len(self.data), generator=generator)
            self.sample_head = 0
        return sampled


def reference_advantage(values, masks):
    mask = masks.float()
    count = mask.sum()
    masked = values*mask
    mean = masked.sum()/count
    square = (masked.square()/count).sum()-(masked/count).sum().square()
    std = torch.sqrt(square*count/(count-1))
    return (masked-mean)/(std+1e-8)


class ReferenceTrainer(ASETrainer):
    def __init__(self, dataset, config=ASEConfig()):
        super().__init__(dataset, config)
        self.observation_moments, self.motion_moments, self.value_moments = (
            ReferenceMoments(10), ReferenceMoments(2*config.history_frames), ReferenceMoments(1))
        # Rebuild sampling state without retaining discarded v1.0 random draws.
        self.generator.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.replay = ReferenceRing(config.replay_capacity, 2*config.history_frames, self.generator)
        self.demo = ReferenceRing(config.demo_capacity, 2*config.history_frames, self.generator)
        self.demo.add(dataset.windows("train", config.demo_capacity, self.rng))
        for i in range(config.num_envs):
            self.world.reset_one(i, self.rng)
        self.codes = sphere(config.num_envs, config.latent_dim, self.generator)
        self.remaining = torch.randint(config.latent_min, config.latent_max, (config.num_envs,), generator=self.generator)

    def update(self, batch):
        c, net = self.config, self.network
        count = len(batch["state"])
        self.demo.add(self.dataset.windows("train", c.demo_refresh, self.rng))
        demo = self.demo.sample(count, self.generator)
        replay = self.replay.sample(count, self.generator) if self.replay.total else batch["history"]
        mask = batch["mask"]
        advantage = reference_advantage(batch["return"]-batch["value"], mask)
        # prepare_dataset normalizes old raw values first, then raw returns.
        self.value_moments.update(batch["value"][:, None])
        self.value_moments.normalize(batch["value"][:, None])
        self.value_moments.update(batch["return"][:, None])
        target = self.value_moments.normalize(batch["return"][:, None]).squeeze(-1)
        logs = []
        for _ in range(c.epochs):
            permutation = torch.randperm(count, generator=self.generator)
            for ids in permutation.split(c.minibatch):
                aux = ids[:c.auxiliary_batch]
                active = mask[ids].float()
                denominator = active.sum().clamp_min(1)
                # Match _preproc_obs and _preproc_amp_obs in calc_gradients.
                self.observation_moments.update(batch["state"][ids])
                state = self.observation_moments.normalize(batch["state"][ids])
                self.motion_moments.update(batch["history"][aux])
                motion = self.motion_moments.normalize(batch["history"][aux])
                self.motion_moments.update(replay[aux])
                old_motion = self.motion_moments.normalize(replay[aux])
                self.motion_moments.update(demo[aux])
                real = self.motion_moments.normalize(demo[aux]).detach().requires_grad_(True)
                code = batch["code"][ids]
                mean = net.action_mean(state, code)
                log_prob = gaussian_log_prob(batch["action"][ids], mean, c.log_std)
                ratio = (log_prob-batch["log_prob"][ids]).exp()
                a = advantage[ids]
                policy_loss = (torch.maximum(-a*ratio, -a*ratio.clamp(1-c.clip, 1+c.clip))*active).sum()/denominator
                value_loss = (net.value_prediction(state, code)-target[ids]).square().mean()
                bound = ((mean-1).clamp_min(0).square()+(mean+1).clamp_max(0).square()).sum(-1)
                bound_loss = (bound*active).sum()/denominator
                positive, _ = net.motion_predictions(real)
                negative, _ = net.motion_predictions(torch.cat((motion, old_motion)))
                _, encoded = net.motion_predictions(motion)
                encoder_loss = -(encoded*batch["code"][aux]).sum(-1).mean()
                bce = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
                gradient = torch.autograd.grad(positive.sum(), real, create_graph=True)[0]
                penalty = gradient.square().sum(-1).mean()
                decay = sum(layer.weight.square().sum() for layer in net.motion.modules() if isinstance(layer, nn.Linear))
                decay = decay+net.discriminator.weight.square().sum()
                disc_loss = bce+5*penalty+.01*net.discriminator.weight.square().sum()+1e-4*decay
                other = sphere(len(ids), c.latent_dim, self.generator)
                div = diversity_loss(mean, net.action_mean(state, other), code, other)
                div_loss = (div*active).sum()/denominator
                loss = policy_loss+5*value_loss+10*bound_loss+5*disc_loss+5*encoder_loss+.01*div_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite ASE reference joint loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()):
                    raise FloatingPointError("Nonfinite ASE reference gradient")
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
        return {"steps": self.steps, "updates": self.updates,
                **{k: float(np.mean([row[k] for row in logs])) for k in logs[0]},
                "reward_mean": float(batch["reward"].mean()), "reward_std": float(batch["reward"].std()),
                "style_mean": float(batch["style"].mean()), "skill_mean": float(batch["skill"].mean()),
                "terminal_count": int(batch["terminal"].sum()), "done_count": int(batch["done"].sum()),
                "stochastic_fraction": float(batch["mask"].float().mean()),
                "action_mean": batch["action"].mean(0).tolist(), "action_std": batch["action"].std(0).tolist()}

    def contract(self):
        contract = super().contract()
        contract["schema"] = "myo.vertical_ase.reference.v1"
        contract["sources"]["vertical_ase_reference.py"] = sha256(__file__)
        contract["normalization"] = "rl_games_1.1.4: minibatch updates, unbiased variance, count1, value clamp5"
        contract["replay_sampler"] = "shuffled cyclic permutation"
        return contract
