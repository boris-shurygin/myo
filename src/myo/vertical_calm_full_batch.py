"""Full-repertoire on-policy blocks without resetting an ongoing physical episode.

Historical CALM runtimes stay pinned.  The runner restores D explicitly between
blocks; the inherited PPO/value update and action likelihood remain unchanged.
"""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_calm_covered as base
from .vertical_calm import CalmCallback
from .vertical_calm_balanced import bank, contract, parameter_hash, skills


def _settings(n_steps, coverage, n_epochs):
    settings = dict(n_steps=int(n_steps), coverage=bool(coverage), n_epochs=int(n_epochs))
    if settings['n_steps'] <= 0 or settings['n_steps'] % 128 or settings['n_epochs'] <= 0:
        raise ValueError('Use positive complete 128-transition minibatches and epochs')
    # At most 100 transitions of the current episode followed by 50 complete
    # episodes of at most 100 transitions each.  Failure can only shorten one.
    if coverage and settings['n_steps'] < 5100:
        raise ValueError('Full coverage requires space for the current episode and fifty new episodes')
    return settings


class ExpandedEnv(base.ExpandedEnv):
    def __init__(self, phase='warm', split='train', *, n_steps=5120, coverage=True, n_epochs=10):
        self.full_batch_settings = _settings(n_steps, coverage, n_epochs)
        super().__init__(phase, split)

    def skill_index(self):
        return next(i for i, task in enumerate(skills(self.split)) if task.name == self.motion.name)

    def step(self, action):
        index = self.skill_index()
        observation, reward, failed, truncated, info = super().step(action)
        info.update(full_batch_skill_index=index, full_batch_failed=bool(failed))
        return observation, reward, failed, truncated, info

    def snapshot(self):
        return {**super().snapshot(), 'full_batch_settings': self.full_batch_settings.copy()}

    def restore(self, saved):
        if saved['full_batch_settings'] != self.full_batch_settings:
            raise ValueError('Full-repertoire snapshot settings mismatch')
        super().restore(saved)

    def contract(self):
        sources = ('vertical_calm_full_batch.py', 'vertical_calm_value.py', 'vertical_calm.py')
        return {**super().contract(), 'schema': 'myo.vertical_calm_full_batch.v1',
                'full_batch_settings': self.full_batch_settings.copy(),
                'full_batch_sources': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                      for name in sources},
                'block_sampling': 'full: new permutation of fifty future natural resets; current episode unchanged; '
                                  'control: historical persistent permutation',
                'discriminator_schedule': 'runner explicitly fits D between complete PPO blocks; no automatic fit'}


class FullBatchCallback(CalmCallback):
    """Record actual coverage and schedule only future, ordinary episode resets."""

    def _on_rollout_start(self):
        super()._on_rollout_start()
        env = self.model.get_env().envs[0].unwrapped
        settings = env.full_batch_settings
        if self.model.n_steps != settings['n_steps'] or self.model.n_envs != 1:
            raise RuntimeError('Full-repertoire sampler requires its declared single-environment rollout')
        if settings['coverage']:
            env.remaining_cases = env.np_random.permutation(50).tolist()
        self.model.full_batch_collection = dict(
            start_steps=int(self.model.num_timesteps), phase=env.phase,
            requested_coverage=settings['coverage'], transition_counts=[0]*50,
            completed_counts=[0]*50, failure_counts=[0]*50,
            initial_skill_index=env.skill_index(), initial_episode_time_s=float(env.physical.time),
            # Do not call a partial episode a newly presented complete example.
            active_episode_started_in_block=False)

    def _on_step(self):
        if not super()._on_step():
            return False
        record = self.model.full_batch_collection
        info = self.locals['infos'][0]
        index = int(info['full_batch_skill_index'])
        record['transition_counts'][index] += 1
        if bool(self.locals['dones'][0]):
            if record['active_episode_started_in_block']:
                record['completed_counts'][index] += 1
                record['failure_counts'][index] += int(info['full_batch_failed'])
            # VecEnv has already performed the next ordinary reset.
            record['active_episode_started_in_block'] = True
        return True

    def _on_rollout_end(self):
        record = self.model.full_batch_collection
        record.update(end_steps=int(self.model.num_timesteps),
                      full_coverage=all(count > 0 for count in record['completed_counts']),
                      completed_skills=sum(count > 0 for count in record['completed_counts']))
        self.model.last_coverage = copy.deepcopy(record)
        if sum(record['transition_counts']) != self.model.n_steps:
            raise RuntimeError('Coverage audit does not match the collected PPO transitions')
        if record['requested_coverage'] and not record['full_coverage']:
            raise RuntimeError('PPO block did not complete an episode attempt for all fifty references')


class ExpandedPPO(base.ExpandedPPO):
    def train(self):
        if (self.last_coverage.get('end_steps') != self.num_timesteps or
                sum(self.last_coverage.get('transition_counts', ())) != self.n_steps):
            raise RuntimeError('Collect the complete block with FullBatchCallback before PPO.train')
        self._value_update()
        self.last_audit['coverage'] = copy.deepcopy(self.last_coverage)


def fresh(predictor, identity, seed=0, n_steps=5120, n_epochs=10, *, coverage=True):
    settings = _settings(n_steps, coverage, n_epochs)
    model, env = base.fresh(predictor, identity, seed, n_steps, n_epochs)
    model.__class__ = ExpandedPPO
    env.__class__ = ExpandedEnv
    env.full_batch_settings = settings
    model.full_batch_collection = {}
    model.last_coverage = {}
    return model, env


def save(model, env, path):
    settings = env.full_batch_settings
    if (model.n_steps != settings['n_steps'] or model.n_epochs != settings['n_epochs'] or
            model.rollout_buffer.buffer_size != settings['n_steps']):
        raise ValueError('Full-repertoire model settings disagree with its checkpoint contract')
    base.save(model, env, path)


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    environment = meta['contract']['environment']
    settings = environment['full_batch_settings']
    env = ExpandedEnv(environment['phase'], **settings)
    expected = contract(env, meta['contract']['predictor_identity'])
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Full-repertoire checkpoint/source identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = ExpandedPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.calm_contract != expected or model.num_timesteps != meta['trained_steps'] or
            model.n_steps != settings['n_steps'] or model.n_epochs != settings['n_epochs'] or
            model.rollout_buffer.buffer_size != settings['n_steps'] or
            parameter_hash(model.policy) != meta['policy_weights_sha256'] or
            parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Full-repertoire runtime identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    model.bind(env)
    vector = model.get_env()
    vector._seeds = model.vector_reset_queue['seeds']
    vector._options = model.vector_reset_queue['options']
    vector.envs[0].needs_reset = env.done
    vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


def evaluate(model, split='validation', samples=False):
    result = base.evaluate(model, split, samples)
    for case in result['cases']:
        # A physical failure before the scored window has no compatible samples.
        # The historical evaluator takes mean(empty); keep the failure explicit
        # and serialize its empty-window fraction as zero rather than NaN.
        if case['failed'] and not np.isfinite(case['compatibility']):
            case['compatibility'] = 0.
        if not np.isfinite(case['compatibility']):
            raise RuntimeError('Nonfinite compatibility in a nonfailed evaluation episode')
    return result
