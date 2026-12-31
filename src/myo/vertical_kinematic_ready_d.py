"""One autonomous skill with an imported discriminator and fixed reference encoder."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from . import vertical_kinematic_fixed_cycle as old

ROOT, sha256, parameter_hash = old.ROOT, old.sha256, old.parameter_hash
ServoDataset, load_lower, SkillEnv = old.ServoDataset, old.load_lower, old.SkillEnv
Monitor, configure_phase, evaluate = old.Monitor, old.configure_phase, old.evaluate
WarmupFailure, DiscriminatorFailure = old.WarmupFailure, old.DiscriminatorFailure
RewardGateFailure = old.RewardGateFailure
REFERENCE, CAP = old.REFERENCE, old.CAP
TARGET_CENTER, TARGET_SCALE = old.TARGET_CENTER, old.TARGET_SCALE
reference_data, cycle_metrics = old.reference_data, old.cycle_metrics
SCHEMA = 'myo.kinematic_ready_d.v1.0'
D_PARENT = ROOT/'runs/kinematic_fixed_cycle/KR01/r1_0.5_seed20261217/last.pt'
E_PARENT = ROOT/'runs/kinematic_fixed_cycle/KF01/sine1/last.zip'
QA_DATA = ROOT/'runs/kinematic_fixed_cycle/KD01/data.npz'
ORACLE_DATA = ROOT/'runs/kinematic_fixed_cycle/KF01/preflight/oracle.json'
PROTOCOL = ROOT/'docs/fixed-cycle-ready-d-protocol.md'
INHERITED_D = 21688
HOLD_NAMES = ('center', 'minimum', 'maximum')


def objective(d, z, real, fake):
    real = real.detach().clone().requires_grad_(True)
    p, n = d(real, z.expand(len(real), -1)), d(fake, z.expand(len(fake), -1))
    ls = .5*((p-1).square().mean()+(n+1).square().mean())
    gradient = torch.autograd.grad(p.sum(), real, create_graph=True)[0]
    r1 = .5*gradient.square().sum(-1).mean()
    decay = 1e-4*sum(w.square().sum() for w in d.parameters() if w.ndim > 1)
    loss = ls+r1+.01*d.head.weight.square().sum()+decay
    return loss, dict(LS=float(ls.detach()), R1=float(r1.detach()), total=float(loss.detach()))


def reward(d):
    return np.maximum(0, 1-.25*(np.asarray(d)-1)**2)


def far_histories(h, bank):
    parts = []
    for i in range(0, len(h), 256):
        distances = ((h[i:i+256, None]-bank[None])**2).mean(-1).min(-1)
        parts.append(h[i:i+256][distances >= .01])
    return np.concatenate(parts) if parts else np.empty((0, 32), np.float32)


class SkillPPO(old.SkillPPO):
    def _setup_model(self):
        super()._setup_model()
        self.policy.mlp_extractor.encoder.requires_grad_(False)

    @torch.no_grad()
    def scores(self, h):
        if not len(h):
            return np.empty(0)
        z = self.policy.mlp_extractor.encoder(torch.as_tensor(self.bank_r[:1]))
        result = []
        for i in range(0, len(h), 1024):
            x = torch.as_tensor(h[i:i+1024])
            result.append(self.discriminator(x, z.expand(len(x), -1)).numpy())
        return np.concatenate(result)

    @torch.no_grad()
    def discriminator_quality(self):
        scores = {k:self.scores(h) for k,h in self.qa_groups.items()}
        reports = {}
        ratios = []
        real_reward = float(reward(scores['real']).mean())
        for key,d in scores.items():
            positive = key in ('real', 'oracle')
            fraction = float(((d > 0) if positive else (d < 0)).mean())
            rr = float(reward(d).mean())
            reports[key] = dict(count=len(d), correct_sign=fraction, mean_D=float(d.mean()), reward=rr)
            ratios.append(fraction/.9)
            if key == 'oracle':
                ratios.append(rr/.65)
            elif not positive:
                reports[key]['reward_margin'] = real_reward-rr
                ratios.append((real_reward-rr)/.1)
        robustness = {}
        for key,h in self.qa_noise.items():
            d = self.scores(h).reshape(4, -1)
            delta = np.abs(reward(d)-reward(scores[key][None]))
            flip = float(((d > 0) != (scores[key][None] > 0)).mean())
            p95 = float(np.quantile(delta, .95))
            robustness[key] = dict(sign_flips=flip, reward_delta_p95=p95)
            ratios += [.05/max(flip, 1e-15), .05/max(p95, 1e-15)]
        generated = {}
        for key,h in (('current', self.qa_current), ('replay', self.qa_replay)):
            far = getattr(self, 'qa_'+key+'_far')
            if not len(far):
                generated[key] = dict(total=len(h), far=0, near=len(h), QA='not_applicable_overlap')
                continue
            d = self.scores(far)
            fraction, rr = float((d < 0).mean()), float(reward(d).mean())
            generated[key] = dict(total=len(h), far=len(far), near=len(h)-len(far),
                                  negative_fraction=fraction, reward=rr, margin=real_reward-rr)
            ratios += [fraction/.9, (real_reward-rr)/.1]
        # All generated examples remain source-fake in the loss, including near ones.
        for key,h in (('current', self.qa_current), ('replay', self.qa_replay)):
            if len(h):
                d = self.scores(h)
                generated[key].update(all_mean_D=float(d.mean()), all_reward=float(reward(d).mean()))
        neg = .5*float(((self.scores(self.qa_replay)+1)**2).mean())
        holds = np.concatenate([scores['hold_'+k] for k in HOLD_NAMES])
        neg += .5*float(((holds+1)**2).mean())
        ls = .5*(float(((scores['real']-1)**2).mean())+neg)
        return dict(ready=bool(min(ratios) >= 1), score=float(np.clip(min(ratios), 0, 1)),
                    dev_LS=ls, panels=reports, robustness=robustness, generated=generated)

    def fit_discriminator(self):
        current = np.asarray(self.pending_h, dtype=np.float32)
        if not len(current):
            raise RuntimeError('No fresh physical examples')
        if not np.all(np.asarray(self.pending_r) == self.bank_r[0]):
            raise ValueError('Moving reference entered PPO')
        pool = np.concatenate((self.replay_h, current))
        self.qa_current, self.qa_replay = current.copy(), pool.copy()
        self.qa_current_far = far_histories(current, self.bank_h)
        self.qa_replay_far = far_histories(pool, self.bank_h)
        train = np.flatnonzero(np.arange(len(self.bank_h))%5 != 4)
        start, tail, anchor, stale = self.disc_updates, [], None, 0
        terms = None
        with torch.no_grad():
            z = self.policy.mlp_extractor.encoder(torch.as_tensor(self.bank_r[:1]))
        while self.disc_updates-start < 131072:
            consumed = self.disc_updates-start
            chunk = 8 if consumed == 0 else (64 if consumed < 32768 else 512)
            chunk = min(chunk, 131072-consumed, 1048576-self.disc_updates)
            if chunk <= 0:
                raise DiscriminatorFailure('D total budget')
            for _ in range(chunk):
                ids = train[torch.randint(len(train), (128,)).numpy()]
                ci = torch.randint(len(current), (32,)).numpy()
                ri = torch.randint(len(pool), (32,)).numpy()
                hi = torch.randint(len(self.holds_train), (64,)).numpy()
                fake = torch.as_tensor(np.concatenate((current[ci], pool[ri], self.holds_train[hi])))
                loss, terms = objective(self.discriminator, z, torch.as_tensor(self.bank_h[ids]), fake)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite D objective')
                self.disc_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.)
                self.disc_optimizer.step()
                self.disc_updates += 1
            quality = self.discriminator_quality()
            consumed = self.disc_updates-start
            tail.append(quality['ready'])
            self.last_D_fit = dict(updates=consumed, total_updates=self.disc_updates,
                                   terms=terms, tail=tail[-8:], **quality)
            if consumed <= 8 or consumed%512 < 64 or quality['ready']:
                print('D_FIT '+json.dumps(dict(motor=self.num_timesteps, updates=consumed,
                    total=self.disc_updates, ready=quality['ready'], dev_LS=quality['dev_LS'],
                    tail=tail[-8:])), flush=True)
            if len(tail) >= 8 and all(tail[-3:]) and sum(tail[-8:]) >= 6:
                break
            improved = anchor is None or quality['dev_LS'] <= anchor*.995
            if improved:
                anchor = quality['dev_LS']
            stale = 0 if improved else stale+1
            if consumed >= 32768 and stale >= 6:
                raise DiscriminatorFailure('D plateau: '+json.dumps(self.last_D_fit))
        else:
            raise DiscriminatorFailure('D recovery budget: '+json.dumps(self.last_D_fit))
        self.replay_h = pool[-8192:].copy()
        self.replay_r = np.broadcast_to(self.bank_r[0], (len(self.replay_h), 42)).copy()
        self.pending_h, self.pending_r = [], []
        if parameter_hash(self.policy.mlp_extractor.encoder) != self.frozen_encoder_sha:
            raise RuntimeError('Reference encoder changed')
        return self.last_D_fit

    def train(self):
        # Imported D is ready: no discarded bootstrap rollout or inherited early gates.
        old.DirectPPO.train(self)
        self.last_audit['discriminator'] = self.fit_discriminator()


def make_model(dataset, lower_model, identity, *, reference=REFERENCE, n_steps=1024, n_epochs=10, pretrained=True):
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO(old.Policy, env, device='cpu', seed=0, learning_rate=3e-4,
        n_steps=n_steps, batch_size=min(128, n_steps), n_epochs=n_epochs,
        gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.001, vf_coef=.5,
        max_grad_norm=.5, target_kl=.03, rollout_buffer_class=old.parent.baseline.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    phases = np.arange(len(env.cycle_pairs))
    indices = (phases[:, None]-np.arange(16)[None])%len(phases)
    model.bank_h = (env.cycle_pairs[indices]/[.05, .1]).astype(np.float32).reshape(len(phases), 32)
    model.bank_r = np.broadcast_to(env.fixed_raw, (len(phases), 42)).copy()
    model.single_reference, model.fixed_raw_sha256 = reference, old.raw_hash(env.fixed_raw)
    model.bootstrap_done = True
    if pretrained:
        outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
        parent, other, _ = old.load(E_PARENT, lower_model, identity)
        model.policy.mlp_extractor.encoder.load_state_dict(parent.policy.mlp_extractor.encoder.state_dict())
        other.close()
        state = torch.load(D_PARENT, map_location='cpu', weights_only=False)
        if state['parent'] != sha256(E_PARENT) or state['r1'] != .5 or state['seed'] != 20261217:
            raise ValueError('Wrong pretrained D')
        model.discriminator.load_state_dict(state['D'])
        model.disc_optimizer.load_state_dict(state['optimizer'])
        model.disc_updates = state['parent_D_updates']+state['updates']
        assert model.disc_updates == INHERITED_D
        data = np.load(QA_DATA)
        model.replay_h = data['replay'].copy()
        model.replay_r = np.broadcast_to(env.fixed_raw, (len(model.replay_h), 42)).copy()
        model.holds_train = np.concatenate([data['hold_train_'+k] for k in HOLD_NAMES])
        oracle = json.loads(ORACLE_DATA.read_text())
        h = []
        for row in oracle['cases']:
            if row['start_frame'] not in (140, 210):
                continue
            qv = np.asarray(row['burnin_samples']+row['samples'])[:, 1:3].astype(np.float32)
            h.extend([(qv[5+j-np.arange(16)]/[.05, .1]).astype(np.float32).ravel()
                      for j in range(15, len(row['samples']))])
        model.qa_groups = dict(real=model.bank_h[np.arange(140)%5 == 4], oracle=np.asarray(h),
                               **{'hold_'+k:data['hold_dev_'+k].copy() for k in HOLD_NAMES})
        rng = np.random.default_rng(46021)
        model.qa_noise = {k:(x[None]+rng.uniform(-.002, .002, (4,)+x.shape).astype(np.float32)).reshape(-1,32)
                          for k,x in model.qa_groups.items()}
        model.qa_current = np.empty((0,32), np.float32)
        model.qa_replay = model.replay_h.copy()
        model.qa_current_far = model.qa_current.copy()
        model.qa_replay_far = far_histories(model.qa_replay, model.bank_h)
        with torch.no_grad():
            np.testing.assert_array_equal(data['z'], model.policy.mlp_extractor.encoder(torch.as_tensor(model.bank_r[:1])).numpy())
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    model.frozen_encoder_sha = parameter_hash(model.policy.mlp_extractor.encoder)
    model.bind(env)
    return model, env


def contract(dataset, identity, reference=REFERENCE):
    result = old.contract(dataset, identity, reference)
    result.update(schema=SCHEMA, study='KS-READY-D-01', version='1.0',
        encoder='frozen imported E; same fixed code as pretrained D',
        initialization=dict(PPO='fresh seed0', D=str(D_PARENT.relative_to(ROOT)), D_sha=sha256(D_PARENT),
                            E_sha=sha256(E_PARENT), data_sha=sha256(QA_DATA), oracle_sha=sha256(ORACLE_DATA),
                            inherited_D_updates=INHERITED_D),
        online_D=dict(R1=.5, mixture='32current+32replay+64holds', readiness='stable3 and6/8;real/oracle/holds/jitter/far',
                      far_MSE=.01, period='after each PPO rollout; no retroactive reward'))
    for path in (Path(__file__), ROOT/'scripts/train_kinematic_ready_d.py', PROTOCOL):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return json.loads(json.dumps(result))


def save(model, env, path):
    if model.single_reference != env.reference_name or not np.all(model.bank_r == env.fixed_raw):
        raise ValueError('One constant reference required')
    if parameter_hash(model.policy.mlp_extractor.encoder) != model.frozen_encoder_sha:
        raise ValueError('Frozen encoder changed')
    path = Path(path)
    model.skill_contract = contract(env.dataset, env.lower_identity, env.reference_name)
    model.dataset_path = env.dataset.path
    vec = model.get_env()
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temp = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temp)
    meta = dict(contract=model.skill_contract, dataset_path=env.dataset.path, steps=model.num_timesteps,
        checkpoint_sha256=sha256(temp), policy_sha256=parameter_hash(model.policy),
        discriminator_sha256=parameter_hash(model.discriminator))
    sidecar = Path(str(temp)+'.metadata.json')
    sidecar.write_text(json.dumps(meta, indent=2)+'\n')
    os.replace(temp, path); os.replace(sidecar, Path(str(path)+'.metadata.json'))


def load(path, lower_model, identity, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset = ServoDataset(meta['dataset_path'])
    reference = meta['contract']['single_reference']
    expected = contract(dataset, identity, reference)
    if meta['contract'] != expected or sha256(path) != meta['checkpoint_sha256']:
        raise ValueError('Ready-D checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.skill_contract != expected or model.num_timesteps != meta['steps']
            or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or parameter_hash(model.policy.mlp_extractor.encoder) != model.frozen_encoder_sha):
        raise ValueError('Ready-D checkpoint identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.bind(env); model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
