"""Joint PPO for a reference encoder and muscle executor, with exact Beta KL."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, kl_divergence
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance

from .policy_beta import BetaExcitationPolicy
from .shared_vertical import mlp
from .vertical_motion import VerticalMotionEnv


DESIGN = {"schema": "myo.vertical_motion_ppo.v1", "code_dim": 8,
          "encoder": "reference42 -> 2x128 SiLU -> tanh8; PPO actor gradients only",
          "actor": "concat(private(state12,code8)->2x128, frozen predictor128)->2x128->Beta4",
          "critic": "concat(private(state12,reference42)->2x128, frozen predictor128)->2x128->V1",
          "predictor": "fixed pretrained physical8 -> 4x128 SiLU; no task or reference",
          "guard": "analytic float64 mean KL(old Beta || proposed Beta) on whole rollout <= .03; weights+RMSprop rollback",
          "reference_input": "encoder only in actor; raw reference permitted in independent critic"}


class MotionExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(mlp(42, (128, 128)), nn.Linear(128, 8), nn.Tanh())
        self.predictor = mlp(8, (128,)*4).requires_grad_(False)
        self.actor_private = mlp(20, (128, 128))
        self.critic_private = mlp(54, (128, 128))
        self.policy_net = mlp(256, (128, 128))
        self.value_net = mlp(256, (128, 128))
        self.latent_dim_pi = self.latent_dim_vf = 128

    def encode(self, observations):
        return self.encoder(observations[:, 12:])

    def forward_actor(self, observations):
        with torch.no_grad():
            physical = self.predictor(observations[:, :8])
        private = self.actor_private(torch.cat((observations[:, :12], self.encode(observations)), dim=-1))
        return self.policy_net(torch.cat((private, physical), dim=-1))

    def forward_critic(self, observations):
        with torch.no_grad():
            physical = self.predictor(observations[:, :8])
        return self.value_net(torch.cat((self.critic_private(observations), physical), dim=-1))

    def forward(self, observations):
        return self.forward_actor(observations), self.forward_critic(observations)


class MotionPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != 54:
            raise ValueError("Motion policy requires state12 + reference42")
        self.mlp_extractor = MotionExtractor().to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
                                             lr=lr_schedule(1), **self.optimizer_kwargs)


def beta64(distribution):
    return Beta(distribution.concentration1.detach().double(), distribution.concentration0.detach().double())


class MotionPPO(PPO):
    def __init__(self, *args, **kwargs):
        self.accepted_steps = self.rejected_steps = 0
        self.last_audit = {}
        super().__init__(*args, **kwargs)

    def guarded_step(self, loss, observations, old):
        weights = copy.deepcopy(self.policy.state_dict())
        optimizer = copy.deepcopy(self.policy.optimizer.state_dict())
        self.policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        encoder_grads = [p.grad.square().sum() for p in self.policy.mlp_extractor.encoder.parameters()
                         if p.grad is not None]
        encoder_norm = float(torch.stack(encoder_grads).sum().sqrt()) if encoder_grads else 0.
        norm = float(nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm))
        divergence = float("inf")
        if np.isfinite(norm):
            self.policy.optimizer.step()
            try:
                with torch.no_grad():
                    current = beta64(self.policy.get_distribution(observations).distribution)
                    divergence = float(kl_divergence(old, current).sum(-1).mean().clamp_min(0))
            except ValueError:
                pass
        accepted = np.isfinite(divergence) and divergence <= self.target_kl
        if not accepted:
            self.policy.load_state_dict(weights)
            self.policy.optimizer.load_state_dict(optimizer)
            self.rejected_steps += 1
        else:
            self.accepted_steps += 1
        return accepted, divergence, norm, encoder_norm

    def train(self):
        if self.target_kl is None or self.clip_range_vf is not None or self.use_sde:
            raise ValueError("Motion PPO requires exact KL guard, no value clip or gSDE")
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        buffer = self.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1, 54), device=self.device)
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(observations).distribution)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        norms, divergences, rejected = [], [], []
        metrics = {k: [] for k in ("policy_loss", "value_loss", "entropy", "clip_fraction")}
        proceed = True
        for _ in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage) > 1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor_loss = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip, 1+clip)).mean()
                value_loss = (values.flatten()-batch.returns).square().mean()
                loss = actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted, divergence, norm, encoder_norm = self.guarded_step(loss, observations, old)
                if not accepted:
                    rejected.append(divergence if np.isfinite(divergence) else None)
                    proceed = False
                    break
                norms.append(encoder_norm)
                divergences.append(divergence)
                for key, value in (("policy_loss", actor_loss), ("value_loss", value_loss),
                                   ("entropy", entropy.mean()),
                                   ("clip_fraction", (abs(ratio-1)>clip).float().mean())):
                    metrics[key].append(float(value.detach()))
            self._n_updates += 1
            if not proceed:
                break
        with torch.no_grad():
            z = self.policy.mlp_extractor.encode(observations)
            distribution = self.policy.get_distribution(observations).distribution
        ev = float(explained_variance(buffer.values.flatten(), buffer.returns.flatten()))
        self.last_audit = {"accepted_steps": self.accepted_steps-before, "rejected_kl": rejected,
            "max_accepted_kl": max(divergences, default=0.),
            "encoder_gradient_norm": float(np.mean(norms)) if norms else 0.,
            "code_std": z.std(0, unbiased=False).cpu().tolist(),
            "code_saturation": float((abs(z)>.98).float().mean()),
            "action_mean": distribution.mean.mean(0).cpu().tolist(),
            "action_std": distribution.stddev.mean(0).cpu().tolist(),
            "critic_explained_variance": ev if np.isfinite(ev) else None,
            "reward_mean": float(buffer.rewards.mean()),
            **{k: float(np.mean(v)) if v else 0. for k, v in metrics.items()}}
        for key, values in metrics.items():
            self.logger.record("train/"+key, float(np.mean(values)) if values else 0.)
        self.logger.record("train/exact_kl", self.last_audit["max_accepted_kl"])


def make_model(env, predictor, identity, *, seed=0, learning_rate=3e-4,
               n_steps=1024, batch_size=128, n_epochs=10):
    model = MotionPPO(MotionPolicy, env, device="cpu", seed=seed,
        learning_rate=learning_rate, n_steps=n_steps, batch_size=batch_size, n_epochs=n_epochs,
        gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.001, vf_coef=.5,
        max_grad_norm=.5, target_kl=.03, policy_kwargs={"activation_fn": nn.SiLU,
            "optimizer_class": torch.optim.RMSprop, "optimizer_kwargs": {"alpha": .99, "eps": 1e-5}})
    model.policy.mlp_extractor.predictor.load_state_dict(predictor.encoder.state_dict())
    model.predictor_identity = identity
    model.progress = {"history": [], "updates": [], "stale": 0, "confirmations": 0}
    return model


def contract(env, identity):
    return {"environment": env.contract(), "design": DESIGN, "predictor_identity": identity,
            "policy_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "beta_source_sha256": hashlib.sha256(Path(__file__).with_name("policy_beta.py").read_bytes()).hexdigest()}


def parameter_hash(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def save_motion(model, env, path):
    path = Path(path)
    wrapper = model.get_env().envs[0]
    model.runtime_checkpoint = {"environment": env.snapshot(), "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "monitor_rewards": copy.deepcopy(getattr(wrapper, "rewards", []))}
    model.motion_contract = contract(env, model.predictor_identity)
    model.save(path)
    metadata = {"contract": model.motion_contract, "trained_steps": model.num_timesteps,
                "stage": env.stage, "predictor_weights_sha256": parameter_hash(model.policy.mlp_extractor.predictor),
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    Path(str(path)+".metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')


def load_motion(path, *, resume=False):
    path = Path(path)
    metadata = json.loads(Path(str(path)+".metadata.json").read_text())
    env = VerticalMotionEnv(metadata["stage"])
    expected = contract(env, metadata["contract"]["predictor_identity"])
    if metadata["contract"] != expected:
        raise ValueError("Motion policy contract mismatch")
    if metadata["checkpoint_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Motion checkpoint hash mismatch")
    outer_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = MotionPPO.load(path, env=env, device="cpu", force_reset=False)
    if (model.motion_contract != expected or model.num_timesteps != metadata["trained_steps"]
            or model.predictor_identity != expected["predictor_identity"]
            or parameter_hash(model.policy.mlp_extractor.predictor) != metadata["predictor_weights_sha256"]):
        raise ValueError("Motion runtime identity mismatch")
    saved = model.runtime_checkpoint
    env.restore(saved["environment"])
    wrapper = model.get_env().envs[0]
    wrapper.needs_reset = env.done
    wrapper.rewards = saved["monitor_rewards"]
    rng = (saved["python_rng"], saved["numpy_rng"], saved["torch_rng"]) if resume else outer_rng
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, metadata
