"""Fixed ten-reference D prior; motor sampling and E regularization stay active-only."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_calm_incremental_cpu as base


NUMERICS, enable_numerics = base.NUMERICS, base.enable_numerics
FIRST_IDS, SECOND_IDS, ALL_IDS = base.FIRST_IDS, base.SECOND_IDS, base.ALL_IDS
DISCRIMINATOR_IDS = ALL_IDS
skills, bank, contract, parameter_hash = base.skills, base.bank, base.contract, base.parameter_hash
IncrementalCallback = base.IncrementalCallback
evaluate = base.evaluate


def _motor_ids(values):
    ids = base.base._ids(values)
    if not set(ids).issubset(DISCRIMINATOR_IDS):
        raise ValueError('Motor repertoire must be covered by the fixed discriminator prior')
    return ids


class FixedDEnv(base.CPUEnv):
    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_incremental_fixed_d.v1',
                'fixed_discriminator_ids': list(DISCRIMINATOR_IDS),
                'fixed_discriminator_banks': {split: bank(split, self.phase, DISCRIMINATOR_IDS)['sha256']
                                             for split in ('train', 'validation', 'test')},
                'fixed_d_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'D_reference_coverage': 'fixed ten-reference fitting and QA; motor sampler and E regularizer use active repertoire'}

    def snapshot(self):
        return {**super().snapshot(), 'fixed_discriminator_ids': DISCRIMINATOR_IDS}

    def restore(self, saved):
        if tuple(saved['fixed_discriminator_ids']) != DISCRIMINATOR_IDS:
            raise ValueError('Fixed discriminator snapshot contract mismatch')
        super().restore(saved)


class FixedDPPO(base.CPUPPO):
    @contextmanager
    def _discriminator_scope(self):
        # D fitting freezes E. Only its reference/QA sampling sees the ten-code
        # prior; neither physical sampling nor E's PPO regularizer is changed.
        motor_ids = self.active_ids
        try:
            self.active_ids = DISCRIMINATOR_IDS
            yield
        finally:
            self.active_ids = motor_ids

    def quality(self):
        enable_numerics()
        with self._discriminator_scope():
            return super().quality()

    def fit_discriminator(self, maximum_updates=32768, minimum_updates=32):
        with self._discriminator_scope():
            return super().fit_discriminator(maximum_updates, minimum_updates)


def fresh(predictor, identity, seed=0, active_ids=FIRST_IDS, n_steps=1024, n_epochs=10):
    ids = _motor_ids(active_ids)
    model, env = base.fresh(predictor, identity, seed, ids, n_steps, n_epochs)
    model.__class__ = FixedDPPO
    env.__class__ = FixedDEnv
    return model, env


def configure_active(model, env, ids):
    base.configure_active(model, env, _motor_ids(ids))


set_active_ids = configure_active


def save(model, env, path):
    if env.contract().get('fixed_discriminator_ids') != list(DISCRIMINATOR_IDS):
        raise ValueError('Save requires the fixed discriminator contract')
    base.save(model, env, path)


def load(path, *, resume=False):
    enable_numerics()
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    environment = meta['contract']['environment']
    if (environment.get('cpu_numerics') != NUMERICS or
            environment.get('fixed_discriminator_ids') != list(DISCRIMINATOR_IDS)):
        raise ValueError('Fixed discriminator checkpoint contract mismatch')
    settings = environment['full_batch_settings']
    if settings['coverage']:
        raise ValueError('Incremental study uses the partial-block sampler')
    env = FixedDEnv(environment['phase'], active_ids=_motor_ids(environment['active_ids']),
                    n_steps=settings['n_steps'], n_epochs=settings['n_epochs'])
    expected = contract(env, meta['contract']['predictor_identity'])
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Fixed discriminator checkpoint/source identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = FixedDPPO.load(path, env=env, device='cpu', force_reset=False)
    model.active_ids = _motor_ids(model.active_ids)
    if (model.calm_contract != expected or model.num_timesteps != meta['trained_steps'] or
            model.active_ids != env.active_ids or model.incremental_collecting or
            model.n_steps != settings['n_steps'] or model.n_epochs != settings['n_epochs'] or
            model.rollout_buffer.buffer_size != settings['n_steps'] or
            parameter_hash(model.policy) != meta['policy_weights_sha256'] or
            parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Fixed discriminator runtime identity mismatch')
    base.base._install_active(model, env, model.active_ids)
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    model.bind(env)
    vector = model.get_env()
    vector._seeds, vector._options = model.vector_reset_queue['seeds'], model.vector_reset_queue['options']
    vector.envs[0].needs_reset, vector.envs[0].rewards = env.done, saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
