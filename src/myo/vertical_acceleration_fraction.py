"""Nine fixed acceleration skills with phase fractions and cycles/second.

Only the task clock changes; native delayed series-elastic dynamics are reused.
Historical seconds-based runtimes and checkpoints remain source-compatible.
"""
import copy
from dataclasses import asdict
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
from . import vertical_acceleration_tempered as tempered
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

DT, HISTORY, ACC_SCALE = core.DT, core.HISTORY, core.ACC_SCALE
REFERENCE_SIZE, OBS_SIZE = core.REFERENCE_SIZE, core.OBS_SIZE
TEMPERATURE = tempered.TEMPERATURE


def skills(split='train'):
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown physical-context split')
    return core.skills()  # Same nine references; only physical contexts differ.


def contexts(skill, split='train', broad=True):
    return tuple((q, v, tempo/skill.duration_s) for q, v, tempo in core.contexts(split, broad))


def interval(skill, phase, phase_rate, dt=DT):
    """Mean a(phi) over physical dt; changing rate never multiplies a by rate²."""
    # Replay stores float32 conditions; integrate the reference in float64 to
    # avoid cancellation when subtracting primitives over a short interval.
    return skill.interval(np.asarray(phase, dtype=np.float64)*skill.duration_s,
                          np.asarray(phase_rate, dtype=np.float64)*skill.duration_s,
                          np.asarray(dt, dtype=np.float64))


def real_history(skill, phase, phase_rate, valid=HISTORY):
    phases = phase+np.arange(-HISTORY+1, 1)*phase_rate*DT
    mask = np.arange(HISTORY) >= HISTORY-valid
    return np.r_[interval(skill, phases, phase_rate)/ACC_SCALE*mask,
                 phases*mask, np.full(HISTORY, phase_rate)*mask, mask].astype(np.float32)


def expected_history(history, references):
    canonical = torch.tensor(np.stack([s.features() for s in skills()]))
    ids = (references[:, None]-canonical[None]).square().sum(-1).argmin(-1).numpy()
    if not torch.allclose(references, canonical[ids], atol=1e-6, rtol=0):
        raise ValueError('Replay reference is outside the fixed nine-profile bank')
    result = history.clone()
    for j, i in enumerate(ids):
        phase = history[j, HISTORY:2*HISTORY].numpy()
        rate = history[j, 2*HISTORY:3*HISTORY].numpy()
        duration = history[j, 3*HISTORY:].numpy()
        # Duration fraction: zero padding, one full interval, fractional terminal.
        dt = np.where(duration > 0, duration*DT, DT)
        target = interval(skills()[i], phase, rate, dt)/ACC_SCALE*(duration > 0)
        result[j, :HISTORY] = torch.tensor(target)
    return result


class AccelerationEnv(core.AccelerationEnv):
    """phase is a fraction; rate is fraction/second, including in snapshots."""

    def observation(self):
        return np.r_[self.state_observation(), self.phase, self.rate, self.skill.features()].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        # Parent __init__ calls this after constructing the unchanged native plant.
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.remaining = []
        if options:
            self.skill = core.AccelerationSkill(**options['skill'])
            if self.skill not in skills(self.split):
                raise ValueError('Choose one of the nine fixed references')
            q, v, self.rate = options['context']
        else:
            bank = skills(self.split)
            count = len(bank)*len(contexts(bank[0], self.split, self.broad))
            if not self.remaining:
                self.remaining = self.np_random.permutation(count).tolist()
            index = self.remaining.pop()
            self.skill = bank[index % len(bank)]
            q, v, self.rate = contexts(self.skill, self.split, self.broad)[index//len(bank)]
        self.phase = -.2*self.rate  # Same 200 ms physical pre-roll at any duration.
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
            raise RuntimeError('Reset completed acceleration episode')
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
        style = self.reward_evaluator(h, self.skill.features())
        truncated = not failed and self.physical.time+1e-9 >= core.EPISODE_SECONDS
        self.done = failed or truncated
        info = dict(acceleration_m_s2=actual, target_acceleration_m_s2=desired,
            acceleration_error_m_s2=actual-desired, style_reward=style, amp_history=h,
            amp_reference=self.skill.features(), physical_failure=failed, interval_dt_s=elapsed,
            interval_phase_start=phase, phase_fraction=self.phase, phase_rate_s_inv=self.rate)
        return self.observation(), style-10.*failed, failed, truncated, info

    def snapshot(self):
        return dict(super().snapshot(), clock='fraction_and_fraction_per_second.v1', split=self.split)

    def restore(self, saved):
        if saved.get('clock') != 'fraction_and_fraction_per_second.v1':
            raise ValueError('Snapshot phase units mismatch')
        super().restore(saved)
        self.split = saved['split']


def _panel(skill, split, active=False):
    tempos = (.75, 1., 1.25) if split == 'train' else (.85, 1.15)
    canonical = np.linspace(.02, skill.duration_s+.02, 65) if active else np.linspace(-.15, 1.6, 32)
    if split == 'validation':
        canonical = canonical+.0017
    h = np.stack([real_history(skill, p/skill.duration_s, tempo/skill.duration_s)
                  for tempo in tempos for p in canonical])
    if active and skill.family != 'coast':
        h = h[np.sqrt(np.mean(h[:, :HISTORY]**2, axis=-1)) >= .2]
    return torch.tensor(h), torch.tensor(np.repeat(skill.features()[None], len(h), 0))


class FractionPPO(tempered.TemperedPPO):
    @torch.no_grad()
    def quality(self):
        diagnostics, components, losses = {}, [], []
        for split in ('train', 'validation'):
            diagnostics[split] = {}
            for skill in skills(split):
                h, refs = _panel(skill, split, active=True)
                z = self.policy.mlp_extractor.encoder(refs)
                real = self.discriminator(h, z)
                zero, reverse = h.clone(), h.clone()
                if skill.family == 'coast':
                    zero[:, :HISTORY] += .5; reverse[:, :HISTORY] -= .5
                else:
                    zero[:, :HISTORY] = 0.; reverse[:, :HISTORY] *= -1.
                a, b = self.discriminator(zero, z), self.discriminator(reverse, z)
                # Fine ordering is checked for both signs at every phase.
                fine = []
                for sign in (-1., 1.):
                    near, far = h.clone(), h.clone()
                    near[:, :HISTORY] += sign*.5
                    far[:, :HISTORY] += sign*2.
                    n, f = self.discriminator(near, z), self.discriminator(far, z)
                    fine.append(((real > n) & (n > f)).float())
                reward = lambda x: (2*F.softplus(x/TEMPERATURE)).clamp(max=20)
                q = dict(real=float((real > 0).float().mean()),
                    zero_negative=float((a < 0).float().mean()), reverse_negative=float((b < 0).float().mean()),
                    rank_zero=float((real > a).float().mean()), rank_reverse=float((real > b).float().mean()),
                    fine_rank=float(torch.cat(fine).mean()),
                    margin=float(torch.minimum(reward(real)-reward(a), reward(real)-reward(b)).median()),
                    bce=float((2*F.softplus(-real).mean()+F.softplus(a).mean()+F.softplus(b).mean())/4))
                c = [q['real']/.85, q['zero_negative']/.85, q['reverse_negative']/.85,
                     q['rank_zero']/.9, q['rank_reverse']/.9, q['margin']/.02, q['fine_rank']/.85]
                q['score'] = min(c); diagnostics[split][skill.name] = q
                components.extend(c); losses.append(q['bce'])
                # Preserve whole-episode coverage, including pre-roll and zero tails.
                all_h, all_refs = _panel(skill, split)
                all_z = self.policy.mlp_extractor.encoder(all_refs)
                r = self.discriminator(all_h, all_z)
                for sign in (-1., 1.):
                    near, far = all_h.clone(), all_h.clone()
                    near[:, :HISTORY] += sign*.5; far[:, :HISTORY] += sign*2.
                    n, f = self.discriminator(near, all_z), self.discriminator(far, all_z)
                    components.extend([float((r > 0).float().mean())/.85,
                        float((f < 0).float().mean())/.85,
                        float(((r > n) & (n > f)).float().mean())/.85])
        score = min(components)
        return dict(passed=score >= 1., score=score, mean_score=float(np.minimum(components, 1.1).mean()),
                    balanced_bce=float(np.mean(losses)), active_profiles=diagnostics)

    def fit_discriminator(self, maximum_updates=8192):
        before = parameter_hash(self.policy)
        self.replay_h = np.concatenate((self.replay_h, np.asarray(self.pending_h, np.float32).reshape(-1, 4*HISTORY)))[-8192:]
        self.replay_r = np.concatenate((self.replay_r, np.asarray(self.pending_r, np.float32).reshape(-1, REFERENCE_SIZE)))[-8192:]
        self.pending_h, self.pending_r = [], []
        best, best_key, best_bce, progress_score, stale, trace = None, None, np.inf, -np.inf, 0, []
        for update in range(1, maximum_updates+1):
            ids = np.random.randint(len(skills()), size=128)
            seconds = np.random.uniform(-.2, 1.8, 128)
            for j in range(64):
                seconds[j] = np.random.uniform(0., skills()[ids[j]].duration_s)
            tempos = np.random.choice([.75, 1., 1.25], 128)
            lengths = np.random.choice([1, 2, 3], 128, p=[.01, .01, .98])
            real = torch.tensor(np.stack([real_history(skills()[i], p/skills()[i].duration_s,
                t/skills()[i].duration_s, int(n)) for i, p, t, n in zip(ids, seconds, tempos, lengths)]), requires_grad=True)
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
                # Do not call it plateau solely because a worst-case gate is flat.
                bce_progress = q['balanced_bce'] < best_bce*.98
                score_progress = q['score'] > progress_score+.002
                stale = 0 if bce_progress or score_progress else stale+1
                # Accumulate small improvements since the last meaningful
                # record rather than resetting that reference at every check.
                if bce_progress:
                    best_bce = q['balanced_bce']
                if score_progress:
                    progress_score = q['score']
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
    model = FractionPPO(core.AccelerationPolicy, env, seed=seed, device='cpu', learning_rate=3e-5,
        n_steps=n_steps, batch_size=128, n_epochs=n_epochs, gamma=.99, gae_lambda=.95,
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop, optimizer_kwargs=dict(alpha=.99, eps=1e-5)))
    model.policy.mlp_extractor.predictor.load_state_dict(predictor.encoder.state_dict())
    model.predictor_identity = identity
    mean = env.physical.activation.copy()
    with torch.no_grad():
        model.policy.action_net.bias.copy_(torch.tensor(np.log(np.expm1(np.r_[10*mean, 10*(1-mean)]-.05)), dtype=torch.float32))
    model.initialization = dict(mean=mean.tolist(), base_concentration=10., multiplier=729., learning_rate=3e-5)
    model.concentration = 729.; model.install_exploration(); model.bind(env)
    return model


def contract(env, identity):
    result = core.contract(env, identity)
    result.update(schema='myo.acceleration_fraction.v1', observation_order='state12; phase_fraction; phase_rate_s_inv; acceleration101/.1',
        phase_semantics='phi=canonical_time/duration; nu=dphi/dt in fraction/second; phi advances nu*actual_dt; no wrapping/clipping',
        acceleration='a(phi)=canonical_a(phi*T); physical interval average; no nu^2 amplitude scaling',
        discriminator='acceleration3/.1; interval_phase_start_fraction3; phase_rate_s_inv3; interval_duration/DT3 (0 padding)',
        reward='min(20,2*softplus(D/20)); failure -10; no direct tracking or effort',
        discriminator_training='R1=5, Adam3e-4, logit L2=.01; same paired negative priors; fine ordering >=85% per active profile',
        dataset={s: [asdict(k) for k in skills(s)] for s in ('train', 'validation', 'test')},
        contexts={s: {k.name: contexts(k, s) for k in skills(s)} for s in ('train', 'validation', 'test')},
        reference_features='unchanged 101 acceleration samples at canonical seconds 0:.02:2, encoder only; not phase resampling',
        environment_split=env.split)
    for path in (Path(__file__), Path(tempered.__file__),
                 Path(__file__).parents[2]/'scripts/train_acceleration_conditioned.py',
                 Path(__file__).parents[2]/'scripts/train_acceleration_fraction.py'):
        result['source_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save(model, env, path):
    path = Path(path); vec = model.get_env(); wrapper = vec.envs[0]
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'), dict(contract=model.acceleration_contract,
        initialization=model.initialization, trained_steps=model.num_timesteps,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)))


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract'].get('schema') != 'myo.acceleration_fraction.v1':
        raise ValueError('Fraction checkpoint contract mismatch: phase units differ')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = AccelerationEnv(split=meta['contract']['environment_split'])
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Fraction checkpoint contract mismatch')
    model = FractionPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected
            or model.initialization != meta['initialization']):
        raise ValueError('Fraction checkpoint identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


def evaluate(model, split='validation', broad=True, samples=False):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training
    bound = model.get_env().envs[0].unwrapped
    env = AccelerationEnv(split, broad); model.bind(env); cases = []
    try:
        for skill in skills(split):
            for context in contexts(skill, split, broad):
                obs, _ = env.reset(options=dict(skill=asdict(skill), context=context)); rows = []
                while not env.done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, failed, _, info = env.step(action)
                    rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                                 info['acceleration_m_s2'], info['target_acceleration_m_s2'], *action])
                a = np.asarray(rows); scored = a[:, 0] >= .2-1e-9; error = a[:, 3]-a[:, 4]
                fraction = float((abs(error[scored]) <= .05).mean()) if scored.any() else 0.
                active = scored & (abs(a[:, 4]) >= .02)
                active_rmse = float(np.sqrt(np.mean(error[active]**2))) if active.any() else None
                active_nrmse = active_rmse/float(np.sqrt(np.mean(a[active, 4]**2))) if active.any() else None
                case = dict(skill=asdict(skill), context=context, phase_rate_units='fraction/second', failed=failed,
                    passed=bool(not failed and fraction >= .9 and (active_nrmse is None or active_nrmse <= .75)),
                    fraction=fraction, acceleration_rmse_m_s2=float(np.sqrt(np.mean(error[scored]**2))) if scored.any() else 1e6,
                    active_rmse_m_s2=active_rmse, active_nrmse=active_nrmse,
                    velocity_impulse_error_m_s=float(np.sum(error*np.diff(np.r_[0., a[:, 0]]))),
                    position_span_m=float(np.ptp(a[:, 1])), final_velocity_m_s=float(a[-1, 2]))
                if samples:
                    case['samples'] = rows
                cases.append(case)
    finally:
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        model.policy.set_training_mode(mode); model.bind(bound)
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases), failures=sum(c['failed'] for c in cases),
        acceleration_rmse_m_s2=float(np.mean([c['acceleration_rmse_m_s2'] for c in cases])), cases=cases)
