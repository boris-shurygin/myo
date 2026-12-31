"""Absolute-command policy initialized near the native equilibrium preload.

No online feedforward, residual action, teacher trajectory or physical rescue.
Only fresh output biases and the initial exploration multiplier differ.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import vertical_acceleration_tempered as base
from .train_vertical_ppo import write_json

AccelerationEnv = base.AccelerationEnv
evaluate = base.evaluate


def make_model(env, predictor, identity, seed=0):
    model = base.make_model(env, predictor, identity, seed=seed)
    mean = env.physical.activation.copy()  # existing balanced q=v=0 reset
    alpha, beta = 10*mean, 10*(1-mean)
    with torch.no_grad():
        raw = np.log(np.expm1(np.r_[alpha, beta]-.05))
        model.policy.action_net.bias.copy_(torch.tensor(raw, dtype=torch.float32))
    model.concentration = 729.; model.install_exploration()
    model.learning_rate = 3e-5; model._setup_lr_schedule()
    model.initialization = dict(schema='myo.acceleration_equilibrium_initialization.v1',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        mean=mean.tolist(), base_concentration=10., multiplier=729., learning_rate=3e-5,
        semantics='fresh action-head bias only; unchanged small random action weights; absolute commands, no online correction')
    return model


def save(model, env, path):
    base.save(model, env, path)
    meta_path = Path(str(path)+'.metadata.json')
    meta = json.loads(meta_path.read_text()); meta['initialization'] = model.initialization
    write_json(meta_path, meta)


def load(path, *, resume=False):
    model, env, meta = base.load(path, resume=resume)
    if (meta.get('initialization') != model.initialization or
            model.initialization['source_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError('Equilibrium initialization provenance mismatch')
    return model, env, meta
