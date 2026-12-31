"""Short acceleration CALM references, preserving the historical runtimes."""
import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import vertical_acceleration_calm as core
from . import vertical_acceleration_fraction as fraction
from . import vertical_acceleration_tempered as tempered
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import MotionPPO, parameter_hash

DT, HISTORY, ACC_SCALE = core.DT, core.HISTORY, core.ACC_SCALE
REFERENCE_SIZE, OBS_SIZE = core.REFERENCE_SIZE, core.OBS_SIZE
PRE_ROLL_S = .1
TAIL_S = .1
SCHEMA = 'myo.acceleration_short_profiles.v1'


@dataclass(frozen=True)
class ShortSkill(core.AccelerationSkill):
    def features(self):
        return (self.acceleration(np.linspace(0., self.duration_s, REFERENCE_SIZE))/ACC_SCALE).astype(np.float32)


@lru_cache(maxsize=3)
def skills(split='train'):
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown physical-context split')
    return tuple(ShortSkill(**{**asdict(s), 'duration_s': .1 if s.family == 'coast' else s.duration_s})
                 for s in core.skills())


def contexts(skill, split='train', broad=True):
    return fraction.contexts(skill, split, broad)


interval = fraction.interval


def histories(ids, phase, rate, valid=None):
    """Batched paired labels on causal interval starts; time integration is float64."""
    ids, phase, rate = np.broadcast_arrays(ids, phase, rate)
    ids, phase, rate = ids.ravel(), phase.ravel(), rate.ravel()
    phases = phase[:, None]+np.arange(-HISTORY+1, 1)*rate[:, None]*DT
    valid = np.broadcast_to(HISTORY if valid is None else valid, ids.shape)
    mask = np.arange(HISTORY)[None] >= HISTORY-valid[:, None]
    target = np.empty_like(phases)
    for i in np.unique(ids):
        selected = ids == i
        target[selected] = interval(skills()[i], phases[selected], rate[selected, None])/ACC_SCALE
    return np.concatenate((target*mask, phases*mask,
        np.broadcast_to(rate[:, None], phases.shape)*mask, mask), axis=-1).astype(np.float32)


def expected_history(history, references):
    canonical = torch.tensor(np.stack([s.features() for s in skills()]))
    ids = (references[:, None]-canonical[None]).square().sum(-1).argmin(-1).numpy()
    if not torch.allclose(references, canonical[ids], atol=1e-6, rtol=0):
        raise ValueError('Replay reference is outside the short-profile bank')
    result = history.clone()
    phase = history[:, HISTORY:2*HISTORY].double().numpy()
    rate = history[:, 2*HISTORY:3*HISTORY].double().numpy()
    duration = history[:, 3*HISTORY:].double().numpy()
    for i in np.unique(ids):
        selected = ids == i
        target = interval(skills()[i], phase[selected], rate[selected],
            np.where(duration[selected] > 0, duration[selected]*DT, DT))/ACC_SCALE
        result[selected, :HISTORY] = torch.tensor(target*(duration[selected] > 0), dtype=torch.float32)
    return result


class AccelerationEnv(core.AccelerationEnv):
    observation = fraction.AccelerationEnv.observation

    @property
    def profile_end_s(self):
        return PRE_ROLL_S+1/self.rate

    @property
    def episode_end_s(self):
        return self.profile_end_s+(0. if self.skill.family == 'coast' else TAIL_S)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.remaining = []
        if options:
            self.skill = ShortSkill(**options['skill'])
            if self.skill not in skills(self.split):
                raise ValueError('Choose one of the nine short references')
            q, v, self.rate = options['context']
        else:
            bank = skills(self.split)
            count = len(bank)*len(contexts(bank[0], self.split, self.broad))
            if not self.remaining:
                self.remaining = self.np_random.permutation(count).tolist()
            index = self.remaining.pop()
            self.skill = bank[index % len(bank)]
            q, v, self.rate = contexts(self.skill, self.split, self.broad)[index//len(bank)]
        self.phase = -PRE_ROLL_S*self.rate
        self.physical.reset(q)
        self.physical.data.qvel[0] = v
        mujoco.mj_forward(self.physical.model, self.physical.data)
        self.previous = self.physical.excitation.copy()
        self.acc_history = np.zeros(HISTORY, np.float32)
        self.phase_history = np.zeros(HISTORY, np.float32)
        self.rate_history = np.zeros(HISTORY, np.float32)
        self.mask = np.zeros(HISTORY, np.float32)
        self.done = False
        return self.observation(), {}

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset completed short acceleration episode')
        velocity, time, phase = self.physical.velocity, self.physical.time, self.phase
        failed = False
        try:
            self.physical.step(action)
        except RuntimeError as exc:
            if 'left the benchmark workspace' not in str(exc):
                raise
            failed = True
        elapsed = self.physical.time-time
        actual = (self.physical.velocity-velocity)/elapsed
        desired = float(interval(self.skill, phase, self.rate, elapsed))
        for buffer, value in ((self.acc_history, actual/ACC_SCALE),
                              (self.phase_history, phase), (self.rate_history, self.rate),
                              (self.mask, min(elapsed/DT, 1.))):
            buffer[:-1] = buffer[1:]; buffer[-1] = value
        self.phase += self.rate*elapsed
        self.previous = np.asarray(action).copy()
        h = np.r_[self.acc_history, self.phase_history, self.rate_history, self.mask].astype(np.float32)
        if self.reward_evaluator is None:
            raise RuntimeError('Attach frozen-per-rollout discriminator')
        scored = time >= PRE_ROLL_S-1e-9
        style = self.reward_evaluator(h, self.skill.features()) if scored else 0.
        truncated = not failed and self.physical.time+1e-9 >= self.episode_end_s
        self.done = failed or truncated
        info = dict(acceleration_m_s2=actual, target_acceleration_m_s2=desired,
            acceleration_error_m_s2=actual-desired, style_reward=style, amp_history=h,
            amp_reference=self.skill.features(), physical_failure=failed, interval_dt_s=elapsed,
            interval_phase_start=phase, phase_fraction=self.phase, phase_rate_s_inv=self.rate,
            reward_scored=scored, physical_time_s=self.physical.time,
            physical_q_m=self.physical.position, physical_v_m_s=self.physical.velocity)
        return self.observation(), style-10.*failed, failed, truncated, info

    def snapshot(self):
        return dict(super().snapshot(), clock='short_fraction.v1', split=self.split)

    def restore(self, saved):
        if saved.get('clock') != 'short_fraction.v1':
            raise ValueError('Short-profile snapshot contract mismatch')
        super().restore(saved)
        self.skill = ShortSkill(**saved['skill'])
        self.split = saved['split']


@lru_cache(maxsize=4)
def _panels(split):
    panels = []
    tempos = (.75, 1., 1.25) if split == 'train' else (.85, 1.15)
    for i, skill in enumerate(skills(split)):
        for active in (True, False):
            rows = []
            for tempo in tempos:
                rate = tempo/skill.duration_s
                end = 1. if active or skill.family == 'coast' else 1+TAIL_S*rate
                phases = np.linspace(0., end, 65)
                if split == 'validation':
                    phases = np.minimum(end, phases+.0017)
                h = histories(np.full(len(phases), i), phases, np.full(len(phases), rate))
                if active and skill.family != 'coast':
                    h = h[np.sqrt(np.mean(h[:, :HISTORY]**2, axis=-1)) >= .2]
                rows.append(h)
            h = torch.tensor(np.concatenate(rows))
            refs = torch.tensor(np.repeat(skill.features()[None], len(h), 0))
            panels.append((skill.name, active, h, refs))
    return panels


class ShortPPO(tempered.TemperedPPO):
    def guarded_step(self, loss, observations, old):
        refs = torch.tensor(np.stack([s.features() for s in skills()]))
        z = self.policy.mlp_extractor.encoder(refs)
        uniform = torch.logsumexp(-2*torch.pdist(z).square(), 0)-np.log(len(z)*(len(z)-1)/2)
        return MotionPPO.guarded_step(self, loss+.05*uniform, observations, old)

    @torch.no_grad()
    def quality(self):
        components, diagnostics, losses = [], {}, []
        reward = lambda x: (2*F.softplus(x/tempered.TEMPERATURE)).clamp(max=20)
        for split in ('train', 'validation'):
            diagnostics[split] = {}
            for name, active, h, refs in _panels(split):
                z = self.policy.mlp_extractor.encoder(refs)
                logit = self.discriminator(h, z); real = reward(logit)
                fine = []
                for sign in (-1., 1.):
                    near, far = h.clone(), h.clone()
                    near[:, :HISTORY] += sign*.5; far[:, :HISTORY] += sign*2.
                    n = reward(self.discriminator(near, z)); f = reward(self.discriminator(far, z))
                    fine.append(((real > n) & (n > f)).float())
                q = dict(fine_rank=float(torch.cat(fine).mean()))
                components.append(q['fine_rank']/.85)
                if active:
                    zero, reverse = h.clone(), h.clone()
                    if name.endswith('_zero'):
                        zero[:, :HISTORY] += .5; reverse[:, :HISTORY] -= .5
                    else:
                        zero[:, :HISTORY] = 0.; reverse[:, :HISTORY] *= -1.
                    a_logit, b_logit = self.discriminator(zero, z), self.discriminator(reverse, z)
                    a, b = reward(a_logit), reward(b_logit)
                    q.update(rank_zero=float((real > a).float().mean()),
                        rank_reverse=float((real > b).float().mean()),
                        margin=float(torch.minimum(real-a, real-b).median()))
                    components.extend([q['rank_zero']/.9, q['rank_reverse']/.9, q['margin']/.02])
                    losses.append(float((2*F.softplus(-logit).mean()+
                        F.softplus(a_logit).mean()+F.softplus(b_logit).mean())/4))
                diagnostics[split][name+('/active' if active else '/whole')] = q
        score = min(components)
        return dict(passed=score >= 1., score=score,
            mean_score=float(np.minimum(components, 1.1).mean()),
            balanced_bce=float(np.mean(losses)), profiles=diagnostics)

    def fit_discriminator(self, maximum_updates=8192):
        before = parameter_hash(self.policy)
        self.replay_h = np.concatenate((self.replay_h,
            np.asarray(self.pending_h, np.float32).reshape(-1, 4*HISTORY)))[-8192:]
        self.replay_r = np.concatenate((self.replay_r,
            np.asarray(self.pending_r, np.float32).reshape(-1, REFERENCE_SIZE)))[-8192:]
        self.pending_h, self.pending_r = [], []
        best, best_key, best_bce, progress_score, stale, trace = None, None, np.inf, -np.inf, 0, []
        durations = np.array([s.duration_s for s in skills()])
        tails = np.array([0. if s.family == 'coast' else TAIL_S for s in skills()])
        for update in range(1, maximum_updates+1):
            ids = np.random.randint(len(skills()), size=128)
            rates = np.random.choice([.75, 1., 1.25], 128)/durations[ids]
            phases = np.random.uniform(size=128)*(1+tails[ids]*rates)
            phases[:64] = np.random.uniform(size=64)
            lengths = np.random.choice([1, 2, 3], 128, p=[.01, .01, .98])
            real = torch.tensor(histories(ids, phases, rates, lengths), requires_grad=True)
            refs = torch.tensor(np.stack([skills()[i].features() for i in ids]))
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(refs)
            wrong = real.detach().clone()
            bias = np.random.choice([-1., 1.], (128, 1))*np.random.uniform(.25, 4., (128, 1))
            perturb = bias+np.random.normal(0., .1, (128, HISTORY))
            wrong[:, :HISTORY] += torch.tensor(perturb, dtype=torch.float32)*(wrong[:, 3*HISTORY:] > 0)
            active = real[:, :HISTORY].detach().square().mean(-1).sqrt() >= .2
            zero = active & (torch.arange(128) % 3 == 0)
            reverse = active & (torch.arange(128) % 3 == 1)
            wrong[zero, :HISTORY] = 0.; wrong[reverse, :HISTORY] = -real.detach()[reverse, :HISTORY]
            positive, negative = self.discriminator(real, z), self.discriminator(wrong, z)
            classification = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
            if len(self.replay_h):
                index = np.random.randint(len(self.replay_h), size=128)
                fake = torch.tensor(self.replay_h[index]); fr = torch.tensor(self.replay_r[index])
                with torch.no_grad():
                    fz = self.policy.mlp_extractor.encoder(fr)
                    target = expected_history(fake, fr)
                classification = (2*classification+.5*(F.softplus(-self.discriminator(target, fz)).mean()
                                                       +F.softplus(self.discriminator(fake, fz)).mean()))/3
            grad = torch.autograd.grad(positive.sum(), real, create_graph=True)[0][:, :HISTORY]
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


def make_model(env, predictor, identity, seed=0, n_steps=1024, n_epochs=10):
    model = fraction.make_model(env, predictor, identity, seed, n_steps, n_epochs)
    model.__class__ = ShortPPO
    model.bind(env)
    return model


def contract(env, identity):
    result = fraction.contract(env, identity)
    result.pop('reference_times_s', None)
    result.update(schema=SCHEMA, anticipation='known profile/phase/rate; .1s unscored pre-roll',
        reference_features='101 samples at phase fractions 0..1; no zero padding beyond profile',
        reference_phase_fraction=np.linspace(0., 1., REFERENCE_SIZE).tolist(),
        episode_seconds='.1 + 1/phase_rate + .1 tail (coast: no tail); ceil to native .02s',
        short_windows=dict(pre_roll_s=PRE_ROLL_S, tail_s=TAIL_S, zero_profile_s=.1, pre_roll_reward=0.),
        dataset={s: [asdict(k) for k in skills(s)] for s in ('train', 'validation', 'test')},
        contexts={s: {k.name: contexts(k, s) for k in skills(s)} for s in ('train', 'validation', 'test')},
        evaluation='acceleration only; mean normalized profile MSE; active waveform and tail separately; no q/v gates',
        discriminator_training='original BCE/R1=5/logit L2=.01/Adam3e-4/negatives; short scored-window prior; '
            'reference>zero/reverse90%, fine85%, actual T20 margin .02; no long-tail panels')
    for path in (Path(__file__), Path(__file__).with_name('muscle.py'),
                 Path(__file__).with_name('delay.py'), Path(__file__).with_name('vertical_muscles.py'),
                 Path(__file__).parents[2]/'scripts/train_acceleration_short.py'):
        result['source_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save(model, env, path):
    path = Path(path); vec = model.get_env(); wrapper = vec.envs[0]
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options),
        pending_h=copy.deepcopy(model.pending_h), pending_r=copy.deepcopy(model.pending_r))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'), dict(contract=model.acceleration_contract,
        initialization=model.initialization, trained_steps=model.num_timesteps,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)))


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract'].get('schema') != SCHEMA:
        raise ValueError('Short-profile checkpoint requires a new training run')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = AccelerationEnv(split=meta['contract']['environment_split'])
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Short-profile checkpoint contract mismatch')
    model = ShortPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected
            or model.initialization != meta['initialization']):
        raise ValueError('Short-profile checkpoint identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    model.pending_h, model.pending_r = saved['pending_h'], saved['pending_r']
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


def metrics(rows, skill, context, failed=False):
    a = np.asarray(rows, dtype=np.float64)
    t, actual, target = a[:, 0], a[:, 3], a[:, 4]
    starts = np.r_[0., t[:-1]]
    scored = starts >= PRE_ROLL_S-1e-9
    profile = scored & (starts < PRE_ROLL_S+1/context[2]-1e-9)
    tail = scored & ~profile
    active = profile & (abs(target) >= .02)
    error = actual-target
    rmse = lambda mask: float(np.sqrt(np.mean(error[mask]**2))) if mask.any() else None
    rms_ref = float(np.sqrt(np.mean(target[profile]**2))) if profile.any() else 0.
    denominator = .1 if skill.family == 'coast' else max(rms_ref, .02)
    score = float(np.mean(error[profile]**2)/denominator**2) if profile.any() else 1e6
    nrmse = rmse(active)/float(np.sqrt(np.mean(target[active]**2))) if active.any() else None
    ref = target[profile]; response = actual[profile]
    variance = float(np.var(ref)) if len(ref) else 0.
    gain = float(np.mean((ref-ref.mean())*(response-response.mean()))/variance) if variance > 1e-15 else None
    fraction_ok = float(np.mean(abs(error[scored]) <= .05)) if scored.any() else 0.
    return dict(failed=bool(failed), normalized_profile_mse=score,
        passed=bool(not failed and fraction_ok >= .9 and (nrmse is None or nrmse <= .75)),
        fraction=fraction_ok, acceleration_rmse_m_s2=rmse(scored), profile_rmse_m_s2=rmse(profile),
        active_nrmse=nrmse, waveform_gain=gain, tail_rmse_m_s2=rmse(tail),
        velocity_impulse_error_m_s=float(np.sum(error[scored]*np.diff(np.r_[0., t])[scored])),
        profile_intervals=int(profile.sum()), tail_intervals=int(tail.sum()))


def evaluate(model, split='validation', broad=True, samples=False, *, deterministic=True, seeds=(0,)):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training; bound = model.get_env().envs[0].unwrapped
    env = AccelerationEnv(split, broad); model.bind(env); cases = []
    try:
        for skill in skills(split):
            for context in contexts(skill, split, broad):
                for seed in seeds:
                    torch.manual_seed(seed)
                    obs, _ = env.reset(options=dict(skill=asdict(skill), context=context)); rows = []
                    while not env.done:
                        action, _ = model.predict(obs, deterministic=deterministic)
                        obs, reward, failed, _, info = env.step(action)
                        rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                                     info['acceleration_m_s2'], info['target_acceleration_m_s2'], *action, reward])
                    case = dict(skill=asdict(skill), context=context, seed=seed, **metrics(rows, skill, context, failed))
                    if samples:
                        case['samples'] = rows
                    cases.append(case)
    finally:
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        model.policy.set_training_mode(mode); model.bind(bound)
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases), failures=sum(c['failed'] for c in cases),
        normalized_profile_mse=float(np.mean([c['normalized_profile_mse'] for c in cases])),
        acceleration_rmse_m_s2=float(np.mean([c['acceleration_rmse_m_s2']
            if c['acceleration_rmse_m_s2'] is not None else 1e6 for c in cases])), cases=cases)
