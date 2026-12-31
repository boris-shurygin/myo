"""Explicit CPU numerics for CALM-INCREMENTAL-01 v1.2.

Keep the v1.1 algorithm intact; flush subnormal CPU values to avoid measured
MKL slowdowns. This is a declared floating-point mode, not bitwise equivalence
with the historical mode. It also applies to native physics in this thread.
"""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_calm_incremental as base


NUMERICS = dict(schema='myo.cpu_numerics.v1', device='cpu', torch_threads=1,
                flush_denormal=True,
                scope='CPU floating-point operations, including native physics in the calling thread')
FIRST_IDS, SECOND_IDS, ALL_IDS = base.FIRST_IDS, base.SECOND_IDS, base.ALL_IDS
skills, bank, contract, parameter_hash = base.skills, base.bank, base.contract, base.parameter_hash
IncrementalCallback = base.IncrementalCallback
configure_active = set_active_ids = base.configure_active


def enable_numerics():
    torch.set_num_threads(NUMERICS['torch_threads'])
    if not torch.set_flush_denormal(True):
        raise RuntimeError('This CPU cannot enable the declared flush-denormal mode')
    # Construct the smallest normal float32 from its bits. Half of it must be
    # flushed; integer inspection avoids interpreting a subnormal as a float.
    minimum_normal = torch.tensor([0x00800000], dtype=torch.int32).view(torch.float32)
    if int((minimum_normal*.5).view(torch.int32).item()) != 0:
        raise RuntimeError('CPU flush-denormal probe failed')
    return copy.deepcopy(NUMERICS)


class CPUEnv(base.IncrementalEnv):
    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_incremental_cpu.v1',
                'cpu_numerics': copy.deepcopy(NUMERICS),
                'cpu_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def snapshot(self):
        return {**super().snapshot(), 'cpu_numerics': copy.deepcopy(NUMERICS)}

    def restore(self, saved):
        if saved['cpu_numerics'] != NUMERICS:
            raise ValueError('CPU numerical snapshot contract mismatch')
        enable_numerics()
        super().restore(saved)


class CPUPPO(base.IncrementalPPO):
    def train(self):
        enable_numerics()
        return super().train()

    def fit_discriminator(self, maximum_updates=32768, minimum_updates=32):
        enable_numerics()
        return super().fit_discriminator(maximum_updates, minimum_updates)


def fresh(predictor, identity, seed=0, active_ids=FIRST_IDS, n_steps=1024, n_epochs=10):
    enable_numerics()
    model, env = base.fresh(predictor, identity, seed, active_ids, n_steps, n_epochs)
    model.__class__ = CPUPPO
    env.__class__ = CPUEnv
    return model, env


def save(model, env, path):
    enable_numerics()
    if env.contract().get('cpu_numerics') != NUMERICS:
        raise ValueError('Save requires the explicit CPU numerical contract')
    base.save(model, env, path)


def load(path, *, resume=False):
    enable_numerics()
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    environment = meta['contract']['environment']
    if environment.get('cpu_numerics') != NUMERICS:
        raise ValueError('CPU numerical checkpoint contract mismatch')
    settings = environment['full_batch_settings']
    if settings['coverage']:
        raise ValueError('Incremental study uses the partial-block sampler')
    env = CPUEnv(environment['phase'], active_ids=environment['active_ids'],
                 n_steps=settings['n_steps'], n_epochs=settings['n_epochs'])
    expected = contract(env, meta['contract']['predictor_identity'])
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('CPU incremental checkpoint/source identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = CPUPPO.load(path, env=env, device='cpu', force_reset=False)
    model.active_ids = base._ids(model.active_ids)
    if (model.calm_contract != expected or model.num_timesteps != meta['trained_steps'] or
            model.active_ids != env.active_ids or model.incremental_collecting or
            model.n_steps != settings['n_steps'] or model.n_epochs != settings['n_epochs'] or
            model.rollout_buffer.buffer_size != settings['n_steps'] or
            parameter_hash(model.policy) != meta['policy_weights_sha256'] or
            parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('CPU incremental runtime identity mismatch')
    base._install_active(model, env, model.active_ids)
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    model.bind(env)
    vector = model.get_env()
    vector._seeds, vector._options = model.vector_reset_queue['seeds'], model.vector_reset_queue['options']
    vector.envs[0].needs_reset, vector.envs[0].rewards = env.done, saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


def evaluate(model, split='validation', samples=False, skill_ids=None, *, active_ids=None):
    enable_numerics()
    return base.evaluate(model, split, samples, skill_ids, active_ids=active_ids)
