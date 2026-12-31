"""Fresh middle PPO with the registered stationary family similarity reward."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import motion_similarity_ppo as previous
from . import motion_similarity as similarity
from .five_skill_continuation import family_errors, passed_ids
from .vertical_acceleration_protocol import PHASES, verify_training_configuration

native, ROOT = previous.native, previous.ROOT
SCHEMA = 'myo.motion_similarity_fresh.v1'
PROTOCOL = ROOT/'docs/motion-similarity-fresh-protocol.md'
OUT = ROOT/'runs/motion_similarity_fresh/MF01'
INTERVAL, CAP = 8192, 1048576
ARRAYS = previous.ARRAYS
SOURCES = tuple(dict.fromkeys((PROTOCOL, ROOT/'docs/training-protocol.md', Path(__file__),
    ROOT/'scripts/train_motion_similarity_fresh.py', *previous.SOURCES)))
SCHEDULE = {name: list(value) for name, value in PHASES.items()
            if name != 'post_probe'}
SCHEDULE['narrow'] = [7.5e-6, 729.]


def rank(panel):
    return [panel['failures'], -panel['successes'], panel['mean_profile_mse']]


@dataclass
class Monitor:
    phase: str
    phase_start: int
    anchor: float
    family_anchors: dict
    seen_passes: list
    stale: int = 0
    confirmations: int = 0
    cycle: int = 0
    failed_cycles: int = 0
    cycle_progress: bool = False
    last_progress: list = field(default_factory=list)

    @classmethod
    def start(cls, panel):
        return cls('discovery', 0, panel['mean_profile_mse'], family_errors(panel),
                   sorted(passed_ids(panel)))

    def state(self):
        return asdict(self)

    def observe(self, steps, panel):
        passed = not panel['failures'] and panel['successes'] == panel['total']
        self.confirmations = self.confirmations+1 if passed else 0
        self.last_progress = []
        if self.confirmations >= 2:
            return 'success'
        elapsed = steps-self.phase_start
        if self.phase == 'probe':
            if elapsed >= 8192:
                self.phase, self.phase_start, self.stale = 'narrow', steps, 0
            return None
        if not panel['failures']:
            value = panel['mean_profile_mse']
            if self.anchor-value >= .02*self.anchor and value < self.anchor:
                self.anchor = value
                self.last_progress.append('aggregate')
            for name, value in family_errors(panel).items():
                old = self.family_anchors[name]
                if old-value >= max(.002, .02*old):
                    self.family_anchors[name] = value
                    self.last_progress.append(name)
            novel = passed_ids(panel)-set(self.seen_passes)
            if novel:
                self.seen_passes = sorted(set(self.seen_passes)|novel)
                self.last_progress.extend(sorted(novel))
        self.stale = 0 if self.last_progress else self.stale+1
        if self.phase == 'narrow' and self.last_progress:
            self.cycle_progress = True
        if elapsed < 32768:
            return None
        following = None
        if self.phase in ('discovery', 'consolidation'):
            following = {'discovery':'consolidation', 'consolidation':'acquisition'}[self.phase]
        elif self.stale >= 4:
            if self.phase == 'acquisition':
                following = 'refinement'
            elif self.phase == 'refinement':
                following = 'probe'
            elif self.phase == 'narrow':
                self.failed_cycles = 0 if self.cycle_progress else self.failed_cycles+1
                if self.failed_cycles >= 2:
                    return 'motor_plateau'
                following = 'probe'
        if following:
            if following == 'probe':
                self.cycle += 1
                self.cycle_progress = False
            self.phase, self.phase_start, self.stale = following, steps, 0
        return None


def configure(model):
    phase = model.study['monitor']['phase']
    ceiling, concentration = SCHEDULE[phase]
    model.learning_rate = min(float(model.learning_rate), ceiling)
    model._setup_lr_schedule()
    for group in model.policy.optimizer.param_groups:
        group['lr'] = model.learning_rate
    model.concentration = concentration
    model.install_exploration()


def contract(dataset, lower_id):
    return dict(schema=SCHEMA, study='MOTION-SIMILARITY-FRESH-01', version='1.0',
        base='PPO-MUSCLE-1.0', native_contract=native.contract(dataset, lower_id),
        initialization='fresh actor/E/critic/value/RMSprop; no middle parent checkpoint',
        reward='fixed family seed0 S; r=S-10*physical_failure',
        reward_path=str(previous.similarity_path('family')),
        reward_sha=similarity.sha(previous.similarity_path('family')),
        new_motor_cap=CAP, interval=INTERVAL, PPO_seed=0, similarity_seed=0,
        schedule=SCHEDULE, minimum_stage_steps=32768, probe_steps=8192,
        failed_cycles=2, patience=4, aggregate_progress=.02, family_progress_floor=.002,
        success_confirmations=2,
        sources={str(p.relative_to(ROOT)): similarity.sha(p) for p in SOURCES})


class FreshPPO(previous.SimilarityPPO):
    """Use the unchanged S reward and guarded PPO, never load a warm policy."""


def fresh(dataset, lower, lower_id, data):
    env = native.SkillEnv(dataset, lower, lower_id, data)
    model = FreshPPO(native.base.Policy, env, device='cpu', seed=0, learning_rate=3e-4,
        n_steps=1024, batch_size=128, n_epochs=10, gamma=.99, gae_lambda=.95,
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        rollout_buffer_class=native.base.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
                          optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    model.discriminator.eval().requires_grad_(False)
    model.reward_kind = 'family'
    model.similarity.load_state_dict(previous.read_similarity('family').state_dict(), strict=True)
    model.origin = dict(parent_steps=0, parent_PPO=0, parent_D=0, parent_sha=None,
                        initialization='fresh seed0; no inherited middle weights')
    model.bind(env)
    model.study = dict(status='running', stop_reason=None, events=[], elapsed_s=0.)
    verify_training_configuration(model)
    assert float(model.policy.value_net.count) == 0 and not model.policy.optimizer.state
    assert model.num_timesteps == 0 and model.accepted_steps == 0
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    return model, env


reward_hashes = previous.reward_hashes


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


def load(path, lower, lower_id, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset, data = native.ServoDataset(), native.read_data()
    expected = contract(dataset, lower_id)
    if meta['contract'] != expected or meta['sha'] != similarity.sha(path) or meta['arm'] != 'family':
        raise ValueError('Fresh similarity PPO checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = native.SkillEnv(dataset, lower, lower_id, data)
    model = FreshPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.study_contract != expected or model.reward_kind != 'family' or
        model.num_timesteps != meta['steps'] or native.parameter_hash(model.policy) != meta['policy_sha'] or
        reward_hashes(model) != meta['reward_sha'] or model.origin['parent_sha'] is not None):
        raise ValueError('Fresh similarity PPO runtime mismatch')
    model.discriminator.eval().requires_grad_(False)
    saved = model.runtime_checkpoint
    env.restore(saved['environment']); model.bind(env); model.install_exploration()
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
