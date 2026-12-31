"""Opt-in ACC-D-LS-02 discriminator-only continuation; parent contracts stay intact."""
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import vertical_acceleration_least_squares as parent
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

native = parent.native
SCHEMA = 'myo.acceleration_discriminator_only.v1'
PROTOCOL = dict(study='ACC-D-LS-02', version='1.0', base='PPO-MUSCLE-1.0',
    additional_updates=32768, slices=[0, 1024, 4096, 8192, 16384, 32768],
    monitor_batches=8, monitor_seed=20000, fixed_replay=True, merge_pending=False,
    parent_optimizer=True, early_stopping=False, ppo_updates=0,
    objective='LS + 5*R1 + .01*logit_weight_L2',
    reward='unchanged min(20,2*softplus(D/20))')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    root = Path(__file__).parents[2]
    return {str(p.relative_to(root)): sha256(p) for p in
            (Path(__file__), root/'scripts/train_acceleration_discriminator_only.py')}


def replay_hash(model):
    digest = hashlib.sha256()
    for array in (model.replay_h, model.replay_r):
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    return digest.hexdigest()


def sample_batch(model):
    """Preserve ACC-LS01's draw order, perturbations and replay weighting."""
    durations = np.array([s.duration_s for s in native.skills()])
    tails = np.array([0. if s.family == 'coast' else native.TAIL_S for s in native.skills()])
    ids = np.random.randint(len(native.skills()), size=128)
    rates = np.random.choice([.75, 1., 1.25], 128)/durations[ids]
    phases = np.random.uniform(size=128)*(1+tails[ids]*rates)
    phases[:64] = np.random.uniform(size=64)
    lengths = np.random.choice([1, 2, 3], 128, p=[.01, .01, .98])
    real = torch.tensor(native.histories(ids, phases, rates, lengths))
    refs = torch.tensor(np.stack([native.skills()[i].features() for i in ids]))
    wrong = real.clone()
    bias = np.random.choice([-1., 1.], (128, 1))*np.random.uniform(.25, 4., (128, 1))
    perturb = bias+np.random.normal(0., .1, (128, native.HISTORY))
    wrong[:, :native.HISTORY] += torch.tensor(perturb, dtype=torch.float32)*(wrong[:, 3*native.HISTORY:] > 0)
    active = real[:, :native.HISTORY].square().mean(-1).sqrt() >= .2
    zero = active & (torch.arange(128) % 3 == 0)
    reverse = active & (torch.arange(128) % 3 == 1)
    wrong[zero, :native.HISTORY] = 0.
    wrong[reverse, :native.HISTORY] = -real[reverse, :native.HISTORY]
    fake = fr = None
    if len(model.replay_h):
        index = np.random.randint(len(model.replay_h), size=128)
        fake, fr = torch.tensor(model.replay_h[index]), torch.tensor(model.replay_r[index])
    return real, refs, wrong, fake, fr


def objective(model, batch, *, training):
    real, refs, wrong, fake, fr = batch
    real = real.detach().clone().requires_grad_(True)
    with torch.no_grad():
        z = model.policy.mlp_extractor.encoder(refs)
    positive = model.discriminator(real, z)
    classification = parent.pair_loss(positive, model.discriminator(wrong, z), 'least_squares')
    if fake is not None:
        with torch.no_grad():
            fz = model.policy.mlp_extractor.encoder(fr)
            target = native.expected_history(fake, fr)
        classification = (2*classification+parent.pair_loss(
            model.discriminator(target, fz), model.discriminator(fake, fz), 'least_squares'))/3
    grad = torch.autograd.grad(positive.sum(), real, create_graph=training,
                               retain_graph=training)[0][:, :native.HISTORY]
    r1 = grad.square().sum(-1).mean()
    l2 = model.discriminator.logit.weight.square().sum()
    loss = classification+5*r1+.01*l2
    return loss, dict(classification=float(classification.detach()),
                     r1=float(r1.detach()), l2=float(l2.detach()), objective=float(loss.detach()))


class DiscriminatorTraining:
    def __init__(self, model, parent_path, metadata):
        if model.discriminator_loss != 'least_squares':
            raise ValueError('This protocol continues the LS parent only')
        self.model = model
        self.parent_path = str(Path(parent_path).resolve())
        self.parent_metadata = metadata
        self.updates = 0
        self.rng = copy.deepcopy(model.discriminator_rng)
        self.policy_hash = parameter_hash(model.policy)
        self.replay_hash = replay_hash(model)
        self.motor_steps = model.num_timesteps
        outer = np.random.get_state()
        try:
            np.random.seed(PROTOCOL['monitor_seed'])
            self.monitor = [sample_batch(model) for _ in range(PROTOCOL['monitor_batches'])]
        finally:
            np.random.set_state(outer)

    def step(self):
        outer = np.random.get_state()
        try:
            np.random.set_state(self.rng)
            batch = sample_batch(self.model)
            self.rng = np.random.get_state()
        finally:
            np.random.set_state(outer)
        self.model.disc_optimizer.zero_grad(set_to_none=True)
        loss, values = objective(self.model, batch, training=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.discriminator.parameters(), 5.)
        self.model.disc_optimizer.step()
        self.updates += 1
        return values

    def measure(self):
        rows = [objective(self.model, batch, training=False)[1] for batch in self.monitor]
        return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}

    def verify_frozen(self):
        assert parameter_hash(self.model.policy) == self.policy_hash
        assert replay_hash(self.model) == self.replay_hash
        assert self.model.num_timesteps == self.motor_steps
        assert sha256(self.parent_path) == self.parent_metadata['checkpoint_sha256']

    def save(self, path):
        self.verify_frozen()
        path = Path(path)
        contract = dict(schema=SCHEMA, protocol=PROTOCOL, source_sha256=sources(),
                        parent_path=self.parent_path, parent_sha256=self.parent_metadata['checkpoint_sha256'],
                        policy_sha256=self.policy_hash, replay_sha256=self.replay_hash,
                        motor_steps=self.motor_steps)
        state = dict(contract=contract, updates=self.updates, rng=self.rng, monitor=self.monitor,
                     discriminator=self.model.discriminator.state_dict(),
                     optimizer=self.model.disc_optimizer.state_dict())
        temporary = path.with_name('.'+path.name+'.writing')
        torch.save(state, temporary)
        meta = dict(contract=contract, additional_d_updates=self.updates,
                    discriminator_sha256=parameter_hash(self.model.discriminator),
                    checkpoint_sha256=sha256(temporary))
        write_json(Path(str(temporary)+'.metadata.json'), meta)
        os.replace(temporary, path)
        os.replace(Path(str(temporary)+'.metadata.json'), Path(str(path)+'.metadata.json'))


def load(path):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    contract = meta['contract']
    if (contract['schema'] != SCHEMA or contract['protocol'] != PROTOCOL
        or contract['source_sha256'] != sources() or sha256(path) != meta['checkpoint_sha256']):
        raise ValueError('Discriminator-only checkpoint contract mismatch')
    model, _, parent_meta = parent.load(contract['parent_path'])
    if parent_meta['checkpoint_sha256'] != contract['parent_sha256']:
        raise ValueError('Discriminator-only parent mismatch')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['contract'] != contract or state['updates'] != meta['additional_d_updates']:
        raise ValueError('Discriminator-only state mismatch')
    trainer = DiscriminatorTraining(model, contract['parent_path'], parent_meta)
    if (trainer.policy_hash != contract['policy_sha256'] or trainer.replay_hash != contract['replay_sha256']
        or trainer.motor_steps != contract['motor_steps']):
        raise ValueError('Frozen context mismatch')
    model.discriminator.load_state_dict(state['discriminator'])
    model.disc_optimizer.load_state_dict(state['optimizer'])
    trainer.updates, trainer.rng, trainer.monitor = state['updates'], state['rng'], state['monitor']
    if parameter_hash(model.discriminator) != meta['discriminator_sha256']:
        raise ValueError('Discriminator weights mismatch')
    return trainer, meta
