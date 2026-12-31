"""Frozen learned motion similarity rewards over the existing five-skill PPO."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import motion_similarity as similarity
from . import vertical_five_skills_reference_start as native
from .five_skill_continuation import CycleMonitor, family_errors, rank
from .vertical_acceleration_protocol import verify_training_configuration
from .vertical_calm_value import critic_parameter
from .vertical_direct_acceleration import DirectPPO

ROOT = native.ROOT
SCHEMA = 'myo.motion_similarity_ppo.v1'
PROTOCOL = ROOT/'docs/motion-similarity-ppo-protocol.md'
PARENT = ROOT/'runs/five_skills/K5C01/main/last.zip'
ARMS = ('ls', 'identity', 'family')
SOURCES = (PROTOCOL, Path(__file__), ROOT/'scripts/train_motion_similarity_ppo.py',
           ROOT/'src/myo/five_skill_continuation.py', ROOT/'src/myo/motion_similarity.py',
           ROOT/'src/myo/vertical_direct_acceleration.py', ROOT/'src/myo/vertical_motion_ppo.py',
           ROOT/'src/myo/vertical_calm_value.py')
INTERVAL, CAP = 8192, 1048576
ARRAYS = ('observations', 'actions', 'rewards', 'values', 'advantages', 'returns',
          'log_probs', 'episode_starts')


def similarity_path(arm):
    return ROOT/f'runs/motion_similarity/MS01/seed0_{arm}/best.pt'


def read_similarity(arm):
    path = similarity_path(arm)
    meta = json.loads(path.with_suffix('.pt.metadata.json').read_text())
    identity = meta['identity']
    if identity['objective'] != arm or identity['seed'] != 0:
        raise ValueError('Different registered motion similarity')
    for name, digest in identity['sources'].items():
        if similarity.sha(name) != digest:
            raise ValueError(f'Similarity source/data changed: {name}')
    model, _, _, _ = similarity.load(path, identity)
    return model.eval().requires_grad_(False)


def contract(dataset, lower_id):
    base = native.contract(dataset, lower_id)
    return dict(schema=SCHEMA, study='MOTION-SIMILARITY-PPO-01', version='1.1',
        base='PPO-MUSCLE-1.0', native_contract=base, parent_path=str(PARENT),
        parent_sha=similarity.sha(PARENT),
        reward_sha={a: similarity.sha(similarity_path(a)) for a in ARMS[1:]},
        reward='fixed LS / identity S / family S; style-10*physical_failure',
        new_motor_cap=CAP, interval=INTERVAL, PPO_seed=0, similarity_seed=0,
        warm_start='actor/E only; identical fresh critic/value statistics/RMSprop',
        schedule=dict(adaptation=[3e-5,81,32768], narrow=[1.5e-5,729,32768],
                      probe=[7.5e-6,81,8192], post_probe=[7.5e-6,729,32768],
                      failed_cycles=2, patience=4, aggregate_progress=.02,
                      family_progress_floor=.002, success_confirmations=2),
        sources={str(p.relative_to(ROOT)): similarity.sha(p) for p in SOURCES})


@dataclass
class StudyMonitor:
    cycle: CycleMonitor
    adaptation: bool = True

    @classmethod
    def start(cls, panel):
        return cls(CycleMonitor.start(0, panel))

    def observe(self, steps, panel):
        # Same cumulative per-family progress, with one declared warm adaptation prefix.
        if self.adaptation:
            # Keep progress accounting but forbid cycle entry during the prefix.
            start = self.cycle.phase_start
            self.cycle.phase_start = steps
            stop = self.cycle.observe(steps, panel)
            self.cycle.phase_start = start
            if steps >= 32768:
                self.adaptation = False
                self.cycle.phase_start = steps
                self.cycle.stale = 0
            return stop
        return self.cycle.observe(steps, panel)

    @property
    def phase(self):
        return 'adaptation' if self.adaptation else self.cycle.phase

    def state(self):
        return asdict(self)

    @classmethod
    def restore(cls, state):
        return cls(CycleMonitor(**state['cycle']), state['adaptation'])


def configure(model):
    monitor = StudyMonitor.restore(model.study['monitor'])
    phase = monitor.phase
    ceiling = 3e-5 if phase == 'adaptation' else 1.5e-5 if monitor.cycle.cycle == 0 else 7.5e-6
    model.learning_rate = min(float(model.learning_rate), ceiling)
    model._setup_lr_schedule()
    for group in model.policy.optimizer.param_groups:
        group['lr'] = model.learning_rate
    model.concentration = 81. if phase in ('adaptation', 'probe') else 729.
    model.install_exploration()


class SimilarityPPO(native.SkillPPO):
    def _setup_model(self):
        super()._setup_model()
        self.similarity = similarity.MotionSimilarity().eval().requires_grad_(False)
        self.reward_encoder = copy.deepcopy(self.policy.mlp_extractor.encoder).eval().requires_grad_(False)

    def _get_torch_save_params(self):
        names, other = super()._get_torch_save_params()
        return names+['similarity', 'reward_encoder'], other

    def bind(self, env):
        self.runtime_env = env
        env.reward_evaluator, env.recorder = self.style_reward, None
        env.burnin_predictor = lambda obs: self.predict(obs, deterministic=False)[0]

    @torch.no_grad()
    def style_reward(self, history, raw):
        h = torch.as_tensor(np.asarray(history)[None], dtype=torch.float32)
        r = torch.as_tensor(np.asarray(raw)[None], dtype=torch.float32)
        if self.reward_kind == 'ls':
            d = self.discriminator(h, self.reward_encoder(r))
            return float((1-.25*(d-1).square()).clamp_min(0)[0])
        raw_bank = native.canonical_references()
        ids = np.flatnonzero(np.all(np.asarray(raw) == raw_bank, axis=1))
        if len(ids) != 1:
            raise ValueError('Expected one immutable canonical skill reference')
        reference = torch.as_tensor(similarity.canonical()[ids])
        return float(self.similarity(h, reference).clamp(0, 1)[0])

    def train(self):
        # Native five-skill guarded_step, precision/value normalization and PPO;
        # no adversarial fitting or replay mutation in this stationary-reward study.
        DirectPPO.train(self)


def fresh(arm, dataset, lower, lower_id, data):
    if arm not in ARMS:
        raise ValueError(arm)
    parent, previous_env, meta = native.load(PARENT, lower, lower_id)
    if parent.num_timesteps != 524288:
        raise ValueError('Unexpected warm-start parent experience')
    env = native.SkillEnv(dataset, lower, lower_id, data)
    model = SimilarityPPO(native.base.Policy, env, device='cpu', seed=0, learning_rate=3e-5,
        n_steps=1024, batch_size=128, n_epochs=10, gamma=.99, gae_lambda=.95,
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        rollout_buffer_class=native.base.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
                          optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    weights = model.policy.state_dict()
    for name, value in parent.policy.state_dict().items():
        if not critic_parameter(name):
            weights[name] = value.clone()
    model.policy.load_state_dict(weights, strict=True)
    model.discriminator.load_state_dict(parent.discriminator.state_dict(), strict=True)
    model.discriminator.eval().requires_grad_(False)
    model.reward_encoder.load_state_dict(parent.policy.mlp_extractor.encoder.state_dict(), strict=True)
    model.reward_kind = arm
    # Load the same fixed S slot even for LS: initialization RNG remains identical.
    model.similarity.load_state_dict(read_similarity('family' if arm == 'ls' else arm).state_dict())
    model.origin = dict(parent_steps=parent.num_timesteps, parent_PPO=parent.accepted_steps,
                        parent_D=parent.disc_updates, parent_sha=meta['checkpoint_sha'])
    model.bind(env)
    model.study = dict(status='running', stop_reason=None, events=[], elapsed_s=0.)
    verify_training_configuration(model)
    assert float(model.policy.value_net.count) == 0 and not model.policy.optimizer.state
    previous_env.close()
    # Constructors/loaders may use global RNG. A declared seed controls actual sampling.
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    return model, env


def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.study_contract = contract(env.dataset, env.lower_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(),
        python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=copy.deepcopy(vec._seeds),
        options=copy.deepcopy(vec._options))
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    similarity.write(Path(str(temporary)+'.metadata.json'), dict(contract=model.study_contract,
        arm=model.reward_kind, steps=model.num_timesteps, sha=similarity.sha(temporary),
        policy_sha=native.parameter_hash(model.policy), reward_sha=reward_hashes(model)))
    os.replace(temporary, path)
    os.replace(Path(str(temporary)+'.metadata.json'), Path(str(path)+'.metadata.json'))


def reward_hashes(model):
    return dict(D=native.parameter_hash(model.discriminator), E=native.parameter_hash(model.reward_encoder),
                S=native.parameter_hash(model.similarity))


def load(path, lower, lower_id, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset, data = native.ServoDataset(), native.read_data()
    expected = contract(dataset, lower_id)
    if meta['contract'] != expected or meta['sha'] != similarity.sha(path) or meta['arm'] not in ARMS:
        raise ValueError('Motion similarity PPO checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = native.SkillEnv(dataset, lower, lower_id, data)
    model = SimilarityPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.study_contract != expected or model.reward_kind != meta['arm'] or
        model.num_timesteps != meta['steps'] or native.parameter_hash(model.policy) != meta['policy_sha'] or
        reward_hashes(model) != meta['reward_sha']):
        raise ValueError('Motion similarity PPO runtime mismatch')
    # requires_grad is not part of a state_dict; setup re-establishes the contract.
    model.discriminator.eval().requires_grad_(False)
    saved = model.runtime_checkpoint
    env.restore(saved['environment']); model.bind(env); model.install_exploration()
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
