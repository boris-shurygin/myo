"""Opt-in single-factor BCE/least-squares discriminator comparison."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import vertical_acceleration_protocol as baseline
from . import vertical_acceleration_native_single as native
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

SCHEMA = 'myo.acceleration_least_squares.v1'
PROTOCOL = copy.deepcopy(baseline.PROTOCOL)
PROTOCOL.update(study='ACC-D-LS-01', version='1.0', run_id='ACC-LS01',
    discriminator_loss='0.5*(mean((D(real)-1)^2)+mean((D(fake)+1)^2))',
    reward_mapping='unchanged min(20,2*softplus(D/20))',
    limitation='original float32 Beta likelihood retained in both arms')
Monitor = baseline.Monitor
configure_phase = baseline.configure_phase
finish_pending_phase = baseline.finish_pending_phase
verify_training_configuration = baseline.verify_training_configuration


def pair_loss(positive, negative, kind):
    if kind == 'least_squares':
        return .5*((positive-1).square().mean()+(negative+1).square().mean())
    if kind == 'bce':
        return .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
    raise ValueError('Unknown discriminator objective')


class LeastSquaresPPO(native.NativePPO):
    def fit_discriminator(self, maximum_updates=8192):
        # Same data, RNG draws, replay weighting, regularization and QA as native.
        before = parameter_hash(self.policy)
        self.replay_h = np.concatenate((self.replay_h,
            np.asarray(self.pending_h, np.float32).reshape(-1, 4*native.HISTORY)))[-8192:]
        self.replay_r = np.concatenate((self.replay_r,
            np.asarray(self.pending_r, np.float32).reshape(-1, native.REFERENCE_SIZE)))[-8192:]
        self.pending_h, self.pending_r = [], []
        best, best_key, best_bce, progress_score, stale, trace = None, None, np.inf, -np.inf, 0, []
        durations = np.array([s.duration_s for s in native.skills()])
        tails = np.array([0. if s.family == 'coast' else native.TAIL_S for s in native.skills()])
        for update in range(1, maximum_updates+1):
            ids = np.random.randint(len(native.skills()), size=128)
            rates = np.random.choice([.75, 1., 1.25], 128)/durations[ids]
            phases = np.random.uniform(size=128)*(1+tails[ids]*rates)
            phases[:64] = np.random.uniform(size=64)
            lengths = np.random.choice([1, 2, 3], 128, p=[.01, .01, .98])
            real = torch.tensor(native.histories(ids, phases, rates, lengths), requires_grad=True)
            refs = torch.tensor(np.stack([native.skills()[i].features() for i in ids]))
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(refs)
            wrong = real.detach().clone()
            bias = np.random.choice([-1., 1.], (128, 1))*np.random.uniform(.25, 4., (128, 1))
            perturb = bias+np.random.normal(0., .1, (128, native.HISTORY))
            wrong[:, :native.HISTORY] += torch.tensor(perturb, dtype=torch.float32)*(wrong[:, 3*native.HISTORY:] > 0)
            active = real[:, :native.HISTORY].detach().square().mean(-1).sqrt() >= .2
            zero = active & (torch.arange(128) % 3 == 0)
            reverse = active & (torch.arange(128) % 3 == 1)
            wrong[zero, :native.HISTORY] = 0.
            wrong[reverse, :native.HISTORY] = -real.detach()[reverse, :native.HISTORY]
            positive, negative = self.discriminator(real, z), self.discriminator(wrong, z)
            classification = pair_loss(positive, negative, self.discriminator_loss)
            if len(self.replay_h):
                index = np.random.randint(len(self.replay_h), size=128)
                fake = torch.tensor(self.replay_h[index]); fr = torch.tensor(self.replay_r[index])
                with torch.no_grad():
                    fz = self.policy.mlp_extractor.encoder(fr)
                    target = native.expected_history(fake, fr)
                classification = (2*classification+pair_loss(self.discriminator(target, fz),
                    self.discriminator(fake, fz), self.discriminator_loss))/3
            grad = torch.autograd.grad(positive.sum(), real, create_graph=True)[0][:, :native.HISTORY]
            loss = classification+5*grad.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()
            self.disc_optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.); self.disc_optimizer.step()
            if update % 128 == 0 or update == maximum_updates:
                q = self.quality(); trace.append(dict(update=update, **q))
                key = (q['score'], q['mean_score'], -q['balanced_bce'])
                if best_key is None or key > best_key:
                    best_key = key
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                bce_progress = q['balanced_bce'] < best_bce*.98
                score_progress = q['score'] > progress_score+.002
                stale = 0 if bce_progress or score_progress else stale+1
                if bce_progress:
                    best_bce = q['balanced_bce']
                if score_progress:
                    progress_score = q['score']
                if update % 1024 == 0:
                    print('D progress', self.num_timesteps, update, round(q['score'], 4), flush=True)
                if q['passed']:
                    reason = 'quality_reached'; break
                if stale >= 32:
                    reason = 'development_plateau'; break
        else:
            reason = 'maximum_updates'
        if reason != 'quality_reached' and best is not None:
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
        assert before == parameter_hash(self.policy), 'D fitting changed motor weights'
        return dict(updates=update, stop_reason=reason, quality=self.quality(), trace=trace)


def make_model(env, predictor, identity, *, n_steps=1024, n_epochs=10, loss='least_squares'):
    if loss not in ('bce', 'least_squares'):
        raise ValueError('Unknown discriminator objective')
    model = baseline.make_model(env, predictor, identity, n_steps=n_steps, n_epochs=n_epochs)
    model.__class__ = LeastSquaresPPO
    model.discriminator_loss = loss
    model.initialization['study'] = PROTOCOL['study']
    model.bind(env)
    return model


def contract(env, identity, loss='least_squares'):
    result = baseline.contract(env, identity)
    result.update(schema=SCHEMA, training_protocol=copy.deepcopy(PROTOCOL),
        runtime='native-single task with opt-in discriminator objective; unchanged reward',
        discriminator_objective=loss)
    for path in (Path(__file__), Path(__file__).parents[2]/'scripts/train_acceleration_least_squares.py'):
        result['source_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save(model, env, path):
    path = Path(path); vec = model.get_env()
    model.acceleration_contract = contract(env, model.predictor_identity, model.discriminator_loss)
    model.runtime_checkpoint = dict(
        environment=env.snapshot(), python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(vec.envs[0].rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options),
        pending_h=copy.deepcopy(model.pending_h), pending_r=copy.deepcopy(model.pending_r))
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    metadata = dict(contract=model.acceleration_contract, initialization=model.initialization,
        trained_steps=model.num_timesteps, checkpoint_sha256=hashlib.sha256(temporary.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator))
    temp_sidecar = Path(str(temporary)+'.metadata.json')
    write_json(temp_sidecar, metadata)
    os.replace(temporary, path)
    os.replace(temp_sidecar, Path(str(path)+'.metadata.json'))


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract'].get('schema') != SCHEMA:
        raise ValueError('Least-squares checkpoint schema mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = native.AccelerationEnv('discriminator')
    objective = meta['contract']['discriminator_objective']
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'], objective)))
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Least-squares checkpoint contract mismatch')
    model = LeastSquaresPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
        or parameter_hash(model.discriminator) != meta['discriminator_sha256']
        or json.loads(json.dumps(model.acceleration_contract)) != expected
        or model.initialization != meta['initialization'] or model.discriminator_loss != objective):
        raise ValueError('Least-squares checkpoint identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    model.pending_h, model.pending_r = saved['pending_h'], saved['pending_r']
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
