"""One autonomous periodic skill conditioned on one immutable reference."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import random

import gymnasium as gym
from torch import nn
from .vertical_direct_acceleration import DirectPPO
import numpy as np
import torch

from . import vertical_kinematic_burnin as previous

parent = previous.parent

ROOT, sha256, parameter_hash = parent.ROOT, parent.sha256, parent.parameter_hash
ServoDataset, load_lower = parent.ServoDataset, parent.load_lower
Policy = parent.Policy
Monitor, configure_phase = parent.Monitor, parent.configure_phase
DiscriminatorFailure, RewardGateFailure = parent.DiscriminatorFailure, parent.RewardGateFailure
TARGET_CENTER, TARGET_SCALE = parent.TARGET_CENTER, parent.TARGET_SCALE
SCHEMA = 'myo.kinematic_fixed_cycle.v1.0'
CYCLE_BEGIN, CYCLE_END, EVAL_STEPS = 140, 280, 420
PERIOD = .02*(CYCLE_END-CYCLE_BEGIN)
BURNIN_STEPS, SCORED_STEPS = 5, 120
REFERENCE = 'train_sine_1'
CAP = 1048576


WarmupFailure = previous.WarmupFailure


def reference_data(dataset, reference=REFERENCE):
    clip = next(c for c in dataset.records['train'] if c['name'] == reference)
    indices = np.rint(np.linspace(CYCLE_BEGIN, CYCLE_END, 21)).astype(int)
    raw = (clip['pairs'][indices]/np.array([.05, .1])).astype(np.float32).ravel()
    return raw, clip['pairs'][CYCLE_BEGIN:CYCLE_END].copy()


def raw_hash(raw):
    return hashlib.sha256(np.asarray(raw, dtype=np.float32).tobytes()).hexdigest()


class SkillEnv(previous.SkillEnv):
    def __init__(self, dataset, lower_model, identity, reference=REFERENCE, *, scored_steps=SCORED_STEPS):
        super().__init__(dataset, lower_model, identity, reference)
        self.fixed_raw, self.cycle_pairs = reference_data(dataset, reference)
        self.fixed_raw.flags.writeable = False
        self.scored_steps = int(scored_steps)

    def observation(self):
        return np.r_[self.world.state()[0].numpy(), self.fixed_raw].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if options is None:
            gym.Env.reset(self, seed=seed)
            options = dict(clip_index=self.reference_index,
                           start_frame=int(self.np_random.integers(CYCLE_BEGIN, CYCLE_END)))
            seed = None
        if not CYCLE_BEGIN <= options['start_frame'] < CYCLE_END:
            raise ValueError('Reset must come from the single registered native cycle')
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the finished fixed-cycle episode')
        _, failed, _ = self.world.step(np.asarray(action)[None])
        self.steps += 1; self.frame += 1
        failed = bool(failed[0])
        h = (self.world.history[0]/np.array([.05, .1])).astype(np.float32).ravel()
        style = 0. if self.reward_evaluator is None else self.reward_evaluator(h, self.fixed_raw.copy())
        if self.recorder is not None:
            self.recorder(h, self.fixed_raw)
        self.done = failed or self.steps >= BURNIN_STEPS+self.scored_steps
        # Nearest state is a diagnostic only, never an input or a reward target.
        qv = np.array([self.physical.position, self.physical.velocity])
        nearest = int(np.argmin(np.sum(((self.cycle_pairs-qv)/[.005, .01])**2, axis=1)))
        goal = self.cycle_pairs[nearest]
        info = dict(physical_failure=failed, history=h, reference=self.fixed_raw.copy(),
            q_m=float(qv[0]), v_m_s=float(qv[1]), q_ref_m=float(goal[0]), v_ref_m_s=float(goal[1]),
            nearest_phase_diagnostic=nearest, style_reward=style,
            target=(TARGET_CENTER+(2*np.asarray(action)-1)*TARGET_SCALE).tolist(),
            excitation=self.physical.excitation.copy(), activation=self.physical.activation.copy())
        return self.observation(), float(style-10*failed), failed, self.done and not failed, info

    def snapshot(self):
        result = super().snapshot()
        result.update(scored_steps=self.scored_steps, fixed_raw_sha256=raw_hash(self.fixed_raw))
        return result

    def restore(self, saved):
        if saved['fixed_raw_sha256'] != raw_hash(self.fixed_raw):
            raise ValueError('Different fixed motion on restore')
        super().restore(saved)
        self.scored_steps = saved['scored_steps']


class SkillPPO(previous.SkillPPO):
    def guarded_step(self, loss, observations, old):
        # A single identity has no distinct codes for alignment/uniformity.
        return DirectPPO.guarded_step(self, loss, observations, old)

    @torch.no_grad()
    def physical_bootstrap_audit(self, h, r):
        if not np.all(np.asarray(r) == self.bank_r[0]):
            raise ValueError('A moving reference entered fixed-cycle PPO')
        distances = ((np.asarray(h)[:, None]-self.bank_h[None])**2).mean(-1)
        indices = distances.argmin(1)
        keep = 100*distances[np.arange(len(h)), indices] >= 1.
        oracle, fake = self.bank_h[indices[keep]], np.asarray(h)[keep]
        z = self.policy.mlp_extractor.encoder(torch.as_tensor(r[keep]))
        real = self.discriminator(torch.as_tensor(oracle), z)
        generated = self.discriminator(torch.as_tensor(fake), z)
        rr, fr = (1-.25*(real-1).square()).clamp_min(0), (1-.25*(generated-1).square()).clamp_min(0)
        fraction = float((rr > fr).double().mean()) if len(rr) else 0.
        margin = float((rr-fr).mean()) if len(rr) else 0.
        return dict(pairs=int(keep.sum()), native_ranked_better_fraction=fraction, reward_margin=margin,
                    matching='nearest cyclic physical history, not time',
                    passed=bool(keep.sum() >= 32 and fraction >= .6 and margin >= .02))

    @torch.no_grad()
    def discriminator_quality(self):
        ids = torch.arange(4, len(self.bank_r), 5)
        h, r = torch.as_tensor(self.bank_h[ids]), torch.as_tensor(self.bank_r[ids])
        positive = self.discriminator(h, self.policy.mlp_extractor.encoder(r))
        accuracy = float((positive > 0).double().mean())
        reward = float((1-.25*(positive-1).square()).clamp_min(0).mean())
        ready = accuracy >= .7 and reward >= .65
        ratios = [accuracy/.7, reward/.65]
        result = dict(real_accuracy=accuracy, real_reward=reward, wrong_pairs=0,
                      wrong_qa='not_applicable_single_identity', wrong_accuracy=None, margin=None)
        if not self.bootstrap_done and self.pending_h:
            audit = self.physical_bootstrap_audit(np.asarray(self.pending_h), np.asarray(self.pending_r))
            result['physical_reward_audit'] = audit
            ready = ready and audit['passed']
            ratios += [audit['native_ranked_better_fraction']/.6, audit['reward_margin']/.02, audit['pairs']/32]
        result.update(ready=bool(ready), score=float(np.clip(min(ratios), 0, 1)))
        return result

    def fit_discriminator(self):
        current_h,current_r = np.asarray(self.pending_h),np.asarray(self.pending_r)
        if not len(current_h): raise RuntimeError('No fresh physical CALM examples')
        fake_h = np.concatenate((self.replay_h,current_h)); fake_r = np.concatenate((self.replay_r,current_r))
        train_ids = np.flatnonzero(np.arange(len(self.bank_r))%5!=4)
        anchor,stale,start = -1.,0,self.disc_updates
        minimum = 64 if not self.bootstrap_done else 8
        loss_value = 0.
        while self.disc_updates-start < 131072:
            chunk = minimum if self.disc_updates==start else 64
            chunk = min(chunk,131072-(self.disc_updates-start))
            for _ in range(chunk):
                if self.disc_updates>=1048576: raise DiscriminatorFailure('D total budget')
                ids = train_ids[torch.randint(len(train_ids),(128,)).numpy()]
                real = torch.tensor(self.bank_h[ids],requires_grad=True)
                r = torch.as_tensor(self.bank_r[ids])
                ci = torch.randint(len(current_h),(64,)).numpy()
                ri = torch.randint(len(fake_h),(64,)).numpy()
                h = torch.as_tensor(np.concatenate((current_h[ci],fake_h[ri])))
                fr = torch.as_tensor(np.concatenate((current_r[ci],fake_r[ri])))
                with torch.no_grad():
                    e = self.policy.mlp_extractor.encoder
                    z,fz = e(r),e(fr)
                p,n = self.discriminator(real,z),self.discriminator(h,fz)
                negative = (n+1).square().mean()
                ls = .5*((p-1).square().mean()+negative)
                gradient = torch.autograd.grad(p.sum(),real,create_graph=True)[0]
                decay = sum(x.square().sum() for x in self.discriminator.parameters() if x.ndim>1)
                loss = ls+5*gradient.square().sum(-1).mean()+.01*self.discriminator.head.weight.square().sum()+1e-4*decay
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite conditional D loss')
                self.disc_optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.discriminator.parameters(),5.)
                self.disc_optimizer.step();self.disc_updates += 1
                loss_value = float(loss.detach())
            quality = self.discriminator_quality()
            if (self.disc_updates-start)%512 < 64:
                print('D_FIT '+json.dumps(dict(updates=self.disc_updates-start,**quality)),flush=True)
            if quality['ready']: break
            improved = quality['score']>=anchor+.005
            if improved: anchor=quality['score']
            stale = 0 if improved else stale+1
            if self.disc_updates-start>=32768 and stale>=6:
                raise DiscriminatorFailure(f'D plateau: {quality}')
            if self.disc_updates>=1048576: raise DiscriminatorFailure('D total budget')
        else: raise DiscriminatorFailure(f'D recovery budget: {quality}')
        self.replay_h,self.replay_r = fake_h[-8192:].copy(),fake_r[-8192:].copy()
        self.pending_h,self.pending_r = [],[]
        return dict(updates=self.disc_updates-start,total_updates=self.disc_updates,loss=loss_value,**quality)


def make_model(dataset, lower_model, identity, *, reference=REFERENCE, n_steps=1024, n_epochs=10):
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO(Policy, env, device='cpu', seed=0, learning_rate=3e-4,
        n_steps=n_steps, batch_size=min(128, n_steps), n_epochs=n_epochs,
        gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.001, vf_coef=.5,
        max_grad_norm=.5, target_kl=.03, rollout_buffer_class=parent.baseline.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    phases = np.arange(len(env.cycle_pairs))
    indices = (phases[:, None]-np.arange(16)[None]) % len(phases)
    model.bank_h = (env.cycle_pairs[indices]/np.array([.05, .1])).astype(np.float32).reshape(len(phases), 32)
    model.bank_r = np.broadcast_to(env.fixed_raw, (len(phases), 42)).copy()
    model.single_reference, model.fixed_raw_sha256 = reference, raw_hash(env.fixed_raw)
    model.bind(env)
    return model, env


def contract(dataset, identity, reference=REFERENCE):
    result = previous.contract(dataset, identity, reference)
    raw, cycle = reference_data(dataset, reference)
    result.update(schema=SCHEMA, study='KS-FIXED-CYCLE-01', version='1.0',
        reference='one immutable q/v21x140ms[140..280] native frames; /[.05,.1]',
        fixed_reference=dict(name=reference, native_frames=[CYCLE_BEGIN, CYCLE_END],
            fixed_raw_sha256=raw_hash(raw), period_s=PERIOD, encoder_points=21,
            conditioning='one constant raw42, no rolling windows or clock'),
        motor_sampler='one native cycle, integer starts140..279',
        auxiliary_bank='140 physical histories, all with the identical raw reference',
        motor_reward=dict(source='conditional LS D', formula='max(0,1-.25*(D-1)^2)-10*failure'),
        observer_discriminator=False, encoder_auxiliary='disabled: one fixed identity',
        monitor='phase-shift-only aligned three-cycle executions; starts140/210',
        evaluation_steps=EVAL_STEPS)
    result['burnin']['reference'] = 'same immutable M before and after preparation'
    for path in (Path(__file__), ROOT/'scripts/train_kinematic_fixed_cycle.py',
                 ROOT/'docs/kinematic-fixed-cycle-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return json.loads(json.dumps(result))


def save(model, env, path):
    if model.single_reference != env.reference_name:
        raise ValueError('Single-reference checkpoint identity mismatch')
    if model.fixed_raw_sha256 != raw_hash(env.fixed_raw) or not np.all(model.bank_r == env.fixed_raw):
        raise ValueError('Checkpoint must contain exactly one fixed reference')
    path = Path(path)
    model.skill_contract = contract(env.dataset, env.lower_identity, env.reference_name)
    model.dataset_path = env.dataset.path
    vec = model.get_env()
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    metadata = dict(contract=model.skill_contract, dataset_path=env.dataset.path,
        steps=model.num_timesteps, checkpoint_sha256=sha256(temporary),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator))
    sidecar = Path(str(temporary)+'.metadata.json')
    sidecar.write_text(json.dumps(metadata, indent=2)+'\n')
    os.replace(temporary, path)
    os.replace(sidecar, Path(str(path)+'.metadata.json'))


def load(path, lower_model, identity, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset = ServoDataset(meta['dataset_path'])
    reference = meta['contract']['single_reference']
    expected = contract(dataset, identity, reference)
    if meta['contract'] != expected or sha256(path) != meta['checkpoint_sha256']:
        raise ValueError('Single-reference checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.skill_contract != expected or model.single_reference != reference
            or model.num_timesteps != meta['steps']
            or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']):
        raise ValueError('Single-reference checkpoint identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    if env.clip_index != env.reference_index:
        raise ValueError('Saved runtime points to another reference')
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    if model.fixed_raw_sha256 != raw_hash(env.fixed_raw) or not np.all(model.bank_r == env.fixed_raw):
        raise ValueError('Loaded checkpoint contains a moving reference')
    model.bind(env)
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


def cycle_metrics(trace, cycle, *, failed=False, expected_steps=EVAL_STEPS):
    a = np.asarray(trace); qv = a[:, 1:3]
    indices = (np.arange(len(a))[None, :]+np.arange(len(cycle))[:, None]) % len(cycle)
    candidates = cycle[indices]
    error = (qv[None]-candidates)/[.005, .01]
    costs = .5*np.mean(error[..., 0]**2, axis=1)+.5*np.mean(error[..., 1]**2, axis=1)
    shift = int(costs.argmin()); aligned = candidates[shift]
    qr, vr = np.sqrt(np.mean((qv-aligned)**2, axis=0))
    span = float(np.ptp(cycle[:, 0])); gain = float(np.ptp(qv[:, 0])/span)
    corr = float(np.corrcoef(qv[:, 0], aligned[:, 0])[0, 1]) if qv[:, 0].std() > 1e-12 else 0.
    center, amplitude = .5*(cycle[:, 0].max()+cycle[:, 0].min()), .5*span
    phase = np.unwrap(np.arctan2((qv[:, 0]-center)/amplitude, qv[:, 1]/(amplitude*2*np.pi/PERIOD)))
    slope = float(np.polyfit(np.arange(len(a))*.02, phase, 1)[0]) if len(a) > 1 else 0.
    period_ratio = float(2*np.pi/(slope*PERIOD)) if slope > 1e-9 else None
    cost = .5*(qr/.005)**2+.5*(vr/.01)**2+(100*(expected_steps-len(a))/expected_steps if failed else 0)
    passed = (not failed and qr <= .005 and vr <= .01 and .5 <= gain <= 1.5 and corr >= .5
              and period_ratio is not None and .8 <= period_ratio <= 1.2)
    return dict(passed=bool(passed), failed=bool(failed), M=float(cost), q_rmse_mm=float(1000*qr),
        v_rmse_mm_s=float(1000*vr), gain=gain, correlation=corr, period_ratio=period_ratio,
        phase_shift_steps=shift), aligned


@torch.no_grad()
def evaluate(model, dataset, lower_model, identity, *, starts=(140, 210), deterministic=True,
             seeds=(0,), samples=True, oracle=False):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity, model.single_reference, scored_steps=EVAL_STEPS)
    env.reward_evaluator = model.style_reward
    def choose(obs):
        if not oracle:
            return model.predict(obs, deterministic=deterministic)[0]
        target = env.cycle_pairs[(env.frame-CYCLE_BEGIN) % len(env.cycle_pairs)]
        action = .5+.5*(target-TARGET_CENTER)/TARGET_SCALE
        if np.any((action < 0) | (action > 1)):
            raise ValueError('Fixed native reference outside frozen lower task bounds')
        return action
    env.burnin_predictor = choose
    rows = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for start in starts:
                obs, _ = env.reset(seed=seed, options=dict(clip_index=env.reference_index, start_frame=start))
                trace = []
                while not env.done:
                    obs, reward, _, _, info = env.step(choose(obs))
                    trace.append(previous.trace_row(env, info, reward))
                metrics, aligned = cycle_metrics(trace, env.cycle_pairs, failed=info['physical_failure'])
                rows.append(dict(name=env.reference_name, start_frame=start, seed=seed, **metrics,
                    samples=trace if samples else [], burnin_samples=env.burnin_trace if samples else [],
                    aligned_reference=aligned.tolist() if samples else []))
    finally:
        env.close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    return dict(split='one_fixed_cycle_memorization', steps=model.num_timesteps,
        deterministic=deterministic, seeds=list(seeds), starts=list(starts), oracle=oracle,
        mean_profile_mse=float(np.mean([r['M'] for r in rows])),
        successes=sum(r['passed'] for r in rows), total=len(rows), failures=sum(r['failed'] for r in rows),
        q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
        v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])), cases=rows)
