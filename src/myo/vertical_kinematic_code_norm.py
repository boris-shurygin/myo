"""Fixed train-only code standardization with behavior-preserving warm starts."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_kinematic_skills_full_bank as parent
from .vertical_kinematic_skills import Extractor as BaseExtractor, Policy as BasePolicy

ROOT, sha256, parameter_hash = parent.ROOT, parent.sha256, parent.parameter_hash
ServoDataset, load_lower, SkillEnv, SkillPPO = parent.ServoDataset, parent.load_lower, parent.SkillEnv, parent.SkillPPO
Monitor, evaluate, evaluate_monitor = parent.Monitor, parent.evaluate, parent.evaluate_monitor
DiscriminatorFailure, RewardGateFailure = parent.DiscriminatorFailure, parent.RewardGateFailure
TARGET_CENTER, TARGET_SCALE = parent.TARGET_CENTER, parent.TARGET_SCALE
SCHEMA = 'myo.kinematic_code_normalization.v1'
PARENT = ROOT/'runs/kinematic_skills/fullbank1/best.zip'
PARENT_SHA = 'daa43b46fe243818e7d80246582df12ba0dd41983942368836a2b21bf861327e'
PARENT_STEPS = 204800
CAP = 1048576


class Extractor(BaseExtractor):
    def __init__(self):
        super().__init__()
        self.register_buffer('code_mu', torch.zeros(8, dtype=torch.float64))
        self.register_buffer('code_sigma', torch.ones(8, dtype=torch.float64))
        self.register_buffer('code_standardized', torch.tensor(False))
        self.policy_net[0].double()
        self.value_net[0].double()

    def process_code(self, code):
        if bool(self.code_standardized):
            return (code-self.code_mu)/self.code_sigma
        return code

    def forward_actor(self, x):
        return self.policy_net(torch.cat((x[:, :18], self.process_code(self.encode(x))), -1))

    def forward_critic(self, x):
        return self.value_net(torch.cat((x[:, :18], self.process_code(self.encode(x).detach())), -1))


class Policy(BasePolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != 60:
            raise ValueError('Normalization study requires state18+reference42')
        self.mlp_extractor = Extractor().to(self.device)


@torch.no_grad()
def install_normalization(model, variant):
    if variant not in ('raw', 'standardized'):
        raise ValueError('Unknown code normalization variant')
    old = model.policy
    rng = torch.get_rng_state()
    raw = torch.as_tensor(model.bank_r)
    code = old.mlp_extractor.encoder(raw)
    mu, sigma = code.mean(0), code.std(0, unbiased=False).clamp_min(1e-6)
    probes = torch.cat((torch.as_tensor(np.repeat(model._last_obs[:, :18], len(raw), axis=0)), raw), -1)
    old_dist = old.get_distribution(probes).distribution
    old_values = old.predict_values(probes)
    policy = Policy(model.observation_space, model.action_space, model.lr_schedule, **model.policy_kwargs)
    missing = policy.load_state_dict(old.state_dict(), strict=False)
    assert missing.missing_keys == ['mlp_extractor.code_mu', 'mlp_extractor.code_sigma', 'mlp_extractor.code_standardized']
    assert not missing.unexpected_keys
    e = policy.mlp_extractor
    e.code_mu.copy_(mu)
    e.code_sigma.copy_(sigma)
    e.code_standardized.fill_(variant == 'standardized')
    if variant == 'standardized':
        for layer in (e.policy_net[0], e.value_net[0]):
            weights = layer.weight[:, 18:].clone()
            layer.bias.add_(weights@mu)
            layer.weight[:, 18:].mul_(sigma)
    # The fresh optimizer is deliberate and shared by BOTH variants. All other states survive.
    policy.optimizer = policy.optimizer_class(policy.parameters(), lr=float(model.learning_rate), **policy.optimizer_kwargs)
    model.policy, model.policy_class = policy, Policy
    model.install_exploration()
    new_dist = policy.get_distribution(probes).distribution
    new_values = policy.predict_values(probes)
    errors = dict(mean=float((old_dist.mean-new_dist.mean).abs().max()),
                  concentration=float((old_dist.concentration1-new_dist.concentration1).abs().max()),
                  value=float((old_values-new_values).abs().max()))
    np.testing.assert_allclose(new_dist.mean.numpy(), old_dist.mean.numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(new_values.numpy(), old_values.numpy(), rtol=0, atol=1e-9)
    assert not policy.optimizer.state
    model.code_normalization = dict(variant=variant, mu=mu.tolist(), sigma=sigma.tolist(),
        floor=1e-6, frozen_statistics=True, fit_frames=len(raw),
        fit_split='train', dataset_sha256=model.skill_contract['dataset_sha256'],
        parent_sha256=PARENT_SHA, parent_steps=PARENT_STEPS,
        first_layers_dtype='float64', common_optimizer_restart='fresh RMSprop',
        initial_function_max_error=errors)
    torch.set_rng_state(rng)
    return errors


@torch.no_grad()
def code_statistics(model):
    e = model.policy.mlp_extractor
    raw = e.encoder(torch.as_tensor(model.bank_r))
    processed = e.process_code(raw)
    return dict(raw_mean=raw.mean(0).tolist(), raw_std=raw.std(0, unbiased=False).tolist(),
        processed_mean=processed.mean(0).tolist(), processed_std=processed.std(0, unbiased=False).tolist(),
        raw_norm_max_error=float((raw.norm(dim=-1)-1).abs().max()))


@torch.no_grad()
def task_from_code(model, state, code):
    x, z = torch.as_tensor(np.asarray(state), dtype=torch.float64), torch.as_tensor(np.asarray(code), dtype=torch.float64)
    single = x.ndim == 1
    if single:
        x, z = x[None], z[None]
    if x.shape[-1] != 18 or z.shape[-1] != 8 or not torch.allclose(z.norm(dim=-1), torch.ones(len(z), dtype=z.dtype), atol=1e-5, rtol=0):
        raise ValueError('Expected state18 and unit code8')
    e = model.policy.mlp_extractor
    distribution = model.policy.action_dist
    distribution.proba_distribution(model.policy.action_net(e.policy_net(torch.cat((x, e.process_code(z)), -1))))
    action = distribution.get_actions(deterministic=True).numpy()
    target = TARGET_CENTER+(2*action-1)*TARGET_SCALE
    return target[0] if single else target


def contract(dataset, identity, normalization):
    result = parent.contract(dataset, identity)
    result.update(schema=SCHEMA, version='1.0', study='KS-CODE-NORM-01',
                  parent_checkpoint_sha256=PARENT_SHA, normalization=normalization,
                  optimizer_restart='both arms; warm weights; fresh RMSprop', budget_total=CAP)
    for path in (Path(__file__), ROOT/'scripts/train_kinematic_code_normalization.py',
                 ROOT/'docs/kinematic-skills-code-normalization-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return json.loads(json.dumps(result))


def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.skill_contract = contract(env.dataset, env.lower_identity, model.code_normalization)
    model.dataset_path = env.dataset.path
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    sidecar = Path(str(temporary)+'.metadata.json')
    sidecar.write_text(json.dumps(dict(contract=model.skill_contract, normalization=model.code_normalization,
        dataset_path=env.dataset.path, steps=model.num_timesteps, checkpoint_sha256=sha256(temporary),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)), indent=2)+'\n')
    os.replace(temporary, path)
    os.replace(sidecar, Path(str(path)+'.metadata.json'))


def load(path, lower_model, identity, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset = ServoDataset(meta['dataset_path'])
    expected = contract(dataset, identity, meta['normalization'])
    if meta['contract'] != expected or sha256(path) != meta['checkpoint_sha256']:
        raise ValueError('Code normalization checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.skill_contract != expected or model.code_normalization != meta['normalization']
            or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']):
        raise ValueError('Code normalization checkpoint identity mismatch')
    e = model.policy.mlp_extractor
    if (e.code_mu.tolist() != meta['normalization']['mu'] or e.code_sigma.tolist() != meta['normalization']['sigma']
            or bool(e.code_standardized) != (meta['normalization']['variant'] == 'standardized')):
        raise ValueError('Code normalization buffers differ from checkpoint metadata')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.bind(env)
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
