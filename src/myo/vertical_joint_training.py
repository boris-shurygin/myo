"""Resumable long-horizon training of the unchanged shared-rollout hierarchy."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from .vertical_adaptation_precision import PreciseBeta
from .vertical_alternating import save_pair
from .vertical_calm_value import critic_parameter
from .vertical_joint_ppo import SharedCollector, load_pair, sources as joint_sources
from .vertical_motion_ppo import parameter_hash


SCHEMA = 'myo.vertical_joint_training.v1'


def sources():
    return {**joint_sources(), Path(__file__).name:
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PlateauMonitor:
    """Monotonic records; a hard case's progress can postpone a plateau."""
    def __init__(self, minimum_steps=122880, patience=6):
        self.minimum_steps, self.patience = minimum_steps, patience
        self.records, self.history = {}, []
        self.stale = 0

    def observe(self, steps, results):
        changes = []
        for name, result in results.items():
            current = dict(passed=result['passed'], rmse=result['scored_rmse_m'],
                           fractions=[c['in_tolerance'] for c in result['cases']])
            if name not in self.records:
                self.records[name] = copy.deepcopy(current)
                changes.append(name+':initial')
                continue
            best = self.records[name]
            if current['passed'] > best['passed']:
                best['passed'] = current['passed']; changes.append(name+':passes')
            # Accumulate small improvements against the last credited record.
            if current['rmse'] <= best['rmse']*.98:
                best['rmse'] = current['rmse']; changes.append(name+':rmse')
            for i, fraction in enumerate(current['fractions']):
                if fraction >= best['fractions'][i]+.01-1e-12:
                    best['fractions'][i] = fraction
                    changes.append(f'{name}:case{i}')
        self.stale = 0 if changes else self.stale+1
        stopped = steps >= self.minimum_steps and self.stale >= self.patience
        self.history.append(dict(steps=steps, changes=changes, stale=self.stale, plateau=stopped))
        return stopped


def install_anchor(lower, weights):
    # Only its actor is used by the prior. Critic weights are immaterial.
    lower.anchor_policy = copy.deepcopy(lower.policy)
    lower.anchor_policy.load_state_dict(weights)
    lower.anchor_policy.concentration = lower.reference_concentration
    lower.anchor_policy.action_dist = PreciseBeta(2, lower.reference_concentration)
    lower.anchor_policy.requires_grad_(False).eval()


def migrate(parent, initial, *, seed=91000):
    """Explicit new physical/RNG phase; no bitwise old-run resume claim."""
    upper, lower, old_env = load_pair(parent)
    first_upper, first_lower, initial_env = load_pair(initial)
    if (first_lower.reference_concentration != lower.reference_concentration
            or first_lower.task_contract['chart'] != lower.task_contract['chart']):
        raise ValueError('Initial prior does not belong to this code interface')
    original=upper.executor_bundle['weights']
    for name,value in first_lower.policy.state_dict().items():
        if not critic_parameter(name) and not torch.equal(value,original[name]):
            raise ValueError('Initial actor is not the original fixed prior')
    # The original fixed prior and this initial policy have identical actors.
    install_anchor(lower, first_lower.policy.state_dict())
    old_env.close(); initial_env.close()
    collector = SharedCollector(upper,lower)
    for model in (upper,lower):
        model.set_logger(configure(format_strings=[]))
    lower.task_contract['training_extension'] = dict(schema=SCHEMA, sources=sources(),
        parent_metadata_sha256=sha(Path(parent)/'metadata.json'),
        initial_metadata_sha256=sha(Path(initial)/'metadata.json'), seed=seed,
        boundary='new physical episode and RNG; optimizer/value/weights preserved',
        prior='initial actor, fixed reference concentration; no change to prior meaning')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    return upper,lower,collector


def save_training(upper, lower, collector, monitor, state, directory):
    """Save only at completed update boundaries, before the next rollout."""
    directory = Path(directory)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    save_pair(upper,lower,directory)
    runtime = dict(rig=collector.env.rig.snapshot(),
        observation=copy.deepcopy(collector.observation), episode_start=collector.episode_start,
        native_total=collector.native_total, code=collector.env.code.copy(),
        remaining=collector.env.remaining, rng=rng,
        anchor=lower.anchor_policy.state_dict(), monitor=copy.deepcopy(monitor.__dict__),
        state=copy.deepcopy(state))
    torch.save(runtime,directory/'training.pt')
    meta = dict(schema=SCHEMA,sources=sources(),
        files={name:sha(directory/name) for name in ('metadata.json','training.pt')},
        upper_hash=parameter_hash(upper.policy),lower_hash=parameter_hash(lower.policy),
        anchor_hash=parameter_hash(lower.anchor_policy),
        physical=collector.env.rig.physical.contract(),environment=collector.env.rig.contract())
    (directory/'training.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def load_training(directory):
    directory = Path(directory)
    meta = json.loads((directory/'training.json').read_text())
    if meta['schema'] != SCHEMA or meta['sources'] != sources():
        raise ValueError('Joint training source contract mismatch')
    if any(sha(directory/name) != digest for name,digest in meta['files'].items()):
        raise ValueError('Joint training file identity mismatch')
    # Locally generated and hash-verified runtime; includes MuJoCo/muscle state.
    runtime = torch.load(directory/'training.pt',map_location='cpu',weights_only=False)
    upper,lower,old_env = load_pair(directory)
    old_env.close()
    collector = SharedCollector(upper,lower)
    collector.env.rig.restore(runtime['rig'])
    collector.observation = copy.deepcopy(runtime['observation'])
    collector.episode_start,collector.native_total = runtime['episode_start'],runtime['native_total']
    collector.env.code,collector.env.remaining = runtime['code'].copy(),runtime['remaining']
    install_anchor(lower,runtime['anchor'])
    monitor = PlateauMonitor(); monitor.__dict__.update(runtime['monitor'])
    for model in (upper,lower):
        model.set_logger(configure(format_strings=[]))
    if (parameter_hash(upper.policy) != meta['upper_hash']
            or parameter_hash(lower.policy) != meta['lower_hash']
            or parameter_hash(lower.anchor_policy) != meta['anchor_hash']
            or collector.env.rig.physical.contract() != meta['physical']
            or collector.env.rig.contract() != meta['environment']):
        raise ValueError('Joint training runtime identity mismatch')
    random.setstate(runtime['rng'][0]); np.random.set_state(runtime['rng'][1]); torch.set_rng_state(runtime['rng'][2])
    return upper,lower,collector,monitor,runtime['state']
