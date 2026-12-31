"""Fifty canonical motion codes on the unchanged delayed vertical plant.

Causal reference windows and exactly paired conditional code priors; the original pilot stays pinned.
Only adversarial rewards train the lower actor. Tracking is external telemetry.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vertical_calm import (CalmEnv, CalmPPO, CLIP_TIMES, HISTORY_TIMES,
                            SCALES, contract, features, make_calm, save_calm)
from .vertical_calm_coverage import NormalizedDiscriminator
from .vertical_calm_exploration import ConcentratedBeta
from .vertical_calm_gate import classification_threshold
from .vertical_calm_quality import RewardQuality, RewardQualityFailure
from .vertical_calm_value import ValueHead, ValuePPO, ValuePolicy, ValueSettings
from .vertical_motion import Motion, VerticalMotionEnv
from .vertical_motion_ppo import parameter_hash


@dataclass(frozen=True)
class Skill:
    name: str
    family: str
    start_m: float
    end_m: float
    duration_s: float = 1.
    initial_velocity_m_s: float = 0.

    def reference(self, time_s):
        t = np.asarray(time_s, dtype=float)
        if self.family == 'hold':
            return np.full_like(t, self.start_m), np.zeros_like(t)
        x = np.clip(t/self.duration_s, 0., 1.)
        distance = self.end_m-self.start_m
        b = self.initial_velocity_m_s*self.duration_s
        c3, c4, c5 = 10*distance-6*b, -15*distance+8*b, 6*distance-3*b
        q = self.start_m+b*x+c3*x**3+c4*x**4+c5*x**5
        v = (b+3*c3*x**2+4*c4*x**3+5*c5*x**4)/self.duration_s
        # Linear prehistory is used only to describe the reference, never to
        # synthesize observations in the physical trajectory.
        return (np.where(t < 0, self.start_m+t*self.initial_velocity_m_s, q),
                np.where(t < 0, self.initial_velocity_m_s, np.where(t >= self.duration_s, 0., v)))


@lru_cache(maxsize=3)
def skills(split='train'):
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown whole-trajectory split')
    shift = dict(train=0., validation=.0004, test=-.00035)[split]
    tempo = dict(train=1., validation=1.08, test=.94)[split]
    positions = np.linspace(-.0135, .0135, 10)+shift
    result = [Skill(f'{split}_hold_{i}', 'hold', float(q), float(q)) for i, q in enumerate(positions)]
    # Eighteen adjacent transfers plus two full crossings. Include resting,
    # already moving, and initially counter-moving starts in both directions.
    pairs = [(i, i+1) for i in range(9)]+[(i+1, i) for i in range(9)]+[(0, 9), (9, 0)]
    for i, (a, b) in enumerate(pairs):
        sign = np.sign(b-a)
        v = sign*(0., .006, -.006, .012)[i % 4]/tempo
        result.append(Skill(f'{split}_move_{i}', 'move', float(positions[a]), float(positions[b]),
                            (1.2 if abs(b-a) > 1 else .7)*tempo, float(v)))
    # Every target has approaches from both sides, two stopping distances and
    # speeds. Starts may lie outside the ten-target grid, inside the workspace.
    for i, q in enumerate(positions):
        for sign in (-1, 1):
            distance = (.003 if (i+(sign > 0)) % 2 else .006)
            speed = .012 if (i//2+(sign > 0)) % 2 else .024
            v = sign*speed/tempo
            result.append(Skill(f'{split}_brake_{i}_{sign}', 'brake', float(q-sign*distance),
                                float(q), 2*distance/speed*tempo, float(v)))
    assert len(result) == 50
    return tuple(result)


def causal_windows(task, phase_offset=0.):
    """Every scored 20ms transition, including the actual reset padding."""
    times = phase_offset+np.arange(101)*.02
    states = features(task, times).reshape(101, 2)
    padded = np.concatenate((np.repeat(states[:1], 9, axis=0), states))
    return np.stack([padded[i:i+10].ravel() for i in range(1, 101)])


def incompatible_pairs(histories, references, quality):
    native = F.interpolate(references.reshape(-1, 21, 2).transpose(1, 2),
                           size=101, mode='linear', align_corners=True)
    # Shared reset prefixes must not become false wrong-code negatives.
    native = F.pad(native, (9, 0), mode='replicate')
    windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
    scale = torch.as_tensor(SCALES / np.array([
        quality.position_tolerance_m, quality.velocity_tolerance_m_s]),
        dtype=histories.dtype, device=histories.device)
    distance = ((windows-histories.detach().reshape(-1, 1, 10, 2))*scale).square().mean((-1, -2))
    return distance.min(-1).values > 1.


@lru_cache(maxsize=6)
def bank(split='train', phase='canonical'):
    tasks = skills(split)
    clips = np.stack([features(t, CLIP_TIMES) for t in tasks])
    overlap = np.stack([features(t, .02+CLIP_TIMES) for t in tasks])
    shifts = (0., .2, .4, .6, .8) if phase == 'warm' else (0.,)
    histories = np.stack([np.concatenate([causal_windows(t, shift) for shift in shifts]) for t in tasks])
    mean = histories.mean((0, 1)); std = np.maximum(histories.std((0, 1)), .05)
    return dict(tasks=tasks, clips=clips, overlap=overlap, histories=histories,
                weights=np.full(50, .02), mean=mean, std=std,
                code_indices={row.tobytes(): i for i, row in enumerate(clips)},
                sha256=hashlib.sha256(clips.tobytes()+histories.tobytes()).hexdigest())


def discriminator_batch(data, all_h, all_r, current_count, size=128):
    """Pair every generated history with a real window under the SAME code.

    With partial-repertoire rollouts, a uniform real code prior would leak the
    label through code frequencies even for perfect reference trajectories.
    """
    fake = None
    if len(all_h):
        ix = torch.randint(len(all_h), (size,))
        if current_count:
            ix[:size//2] = torch.randint(len(all_h)-current_count, len(all_h), (size//2,))
        fake = all_h[ix]
        clips = all_r[ix]
        index = np.array([data['code_indices'][row.numpy().tobytes()] for row in clips])
    else:
        index = torch.randint(50, (size,)).numpy()
        clips = torch.tensor(data['clips'][index])
    offsets = torch.randint(data['histories'].shape[1], (size,)).numpy()
    real = torch.tensor(data['histories'][index, offsets])
    return real, clips, fake


@lru_cache(maxsize=6)
def quality_panel(split, phase="canonical"):
    data = bank(split, phase)
    # Whole trajectories are disjoint between train/development. Choose a
    # bounded, deterministic set of wrong codes rather than a quadratic panel.
    offsets = tuple(np.linspace(0, data["histories"].shape[1]-1, 8).round().astype(int))
    h = torch.tensor(data['histories'][:, offsets].reshape(-1, 20))
    r = torch.tensor(np.repeat(data['clips'], len(offsets), axis=0))
    family = [t.family for t in data['tasks'] for _ in offsets]
    left, right = [], []
    quality = RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)
    for i in range(len(h)):
        candidates = np.array([(i//len(offsets)+k) % 50 for k in (1, 2, 5, 10, 17, 25, 33, 49)])
        refs = torch.tensor(data['clips'][candidates])
        valid = incompatible_pairs(h[i:i+1].expand(len(refs), -1), refs, quality)
        left.extend([i]*int(valid.sum()))
        right.extend((candidates[valid.numpy()]*len(offsets)).tolist())
    return h, r, torch.tensor(left), torch.tensor(right), family


class ExpandedEnv(CalmEnv):
    def __init__(self, phase='warm', split='train'):
        super().__init__(0, split)
        self.phase = phase
        self.motion = skills(split)[0]
        self.phase_offset = 0.
        self.remaining_cases = []
        self.episode_counts = np.zeros(50, dtype=int)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if options and 'skill' in options:
            self.motion = Skill(**options['skill'])
            index = None
        else:
            if not self.remaining_cases:
                self.remaining_cases = self.np_random.permutation(50).tolist()
            index = self.remaining_cases.pop()
            self.motion = skills(self.split)[index]
            self.episode_counts[index] += 1
        self.phase_offset = (float(self.np_random.choice([0., .2, .4, .6, .8]))
                             if self.phase == 'warm' and not options else 0.)
        q, v = self.motion.reference(self.phase_offset)
        self.physical.reset(float(q))
        # Explicit initial-condition kick, only at reset. Elastic state,
        # activation and FIFO retain the real equilibrated preload. This is not
        # claimed to be a steady moving equilibrium or a post-step correction.
        self.physical.data.qvel[0] = float(v)
        mujoco.mj_forward(self.physical.model, self.physical.data)
        self.previous = self.physical.excitation.copy()
        self.condition = features(self.motion, CLIP_TIMES)
        self.history[:] = np.array([self.physical.position, self.physical.velocity])/SCALES
        self.next_switch = 10**9; self.tracking = False; self.done = False
        return self.observation(), dict(skill_index=index, phase_offset_s=self.phase_offset)

    def step(self, action):
        # Reuse the unchanged native physical transition. Tracking diagnostics
        # are recomputed at the actual reference phase, not used in the reward.
        _, _, failed, _, info = VerticalMotionEnv.step(self, action)
        self.history[:-1] = self.history[1:]
        self.history[-1] = np.array([self.physical.position, self.physical.velocity])/SCALES
        q, v = self.motion.reference(self.physical.time+self.phase_offset)
        info.update(q_ref=float(q), v_ref=float(v), amp_history=self.history.ravel().copy(),
                    amp_reference=self.condition.copy())
        if self.reward_evaluator is None:
            raise RuntimeError('Missing frozen-per-rollout discriminator')
        style = float(self.reward_evaluator(self.history.ravel(), self.condition))
        truncated = not failed and self.physical.time+1e-9 >= 2.
        self.done = failed or truncated
        info['style_reward'] = style
        return self.observation(), style-10.*failed, failed, truncated, info

    def snapshot(self):
        saved = super().snapshot()
        saved.update(phase=self.phase, phase_offset=self.phase_offset,
                     remaining_cases=self.remaining_cases.copy(), episode_counts=self.episode_counts.copy())
        return saved

    def restore(self, saved):
        temporary = Motion('temporary', 0., 0.)
        VerticalMotionEnv.restore(self, {**saved, 'motion': asdict(temporary)})
        self.motion = Skill(**saved['motion'])
        for name in ('condition', 'history'):
            setattr(self, name, saved[name].copy())
        for name in ('next_switch', 'tracking', 'phase', 'phase_offset'):
            setattr(self, name, saved[name])
        self.remaining_cases = saved['remaining_cases'].copy()
        self.episode_counts = saved['episode_counts'].copy()
        self.np_random.bit_generator.state = copy.deepcopy(saved['np_random'])

    def contract(self):
        base = super().contract()
        return {**base, 'schema': 'myo.vertical_calm_balanced.v1', 'phase': self.phase,
                'dataset': {s: [asdict(t) for t in skills(s)] for s in ('train', 'validation', 'test')},
                'bank_sha256': bank()['sha256'], 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'reset': 'native equilibrium preload; q/v initial condition; current-frame history padding; shuffled coverage',
                'initial_reference': 'one canonical 2s code held throughout episode; no clock in actor input',
                'design': {**base['design'], 'episode_seconds': 2., 'code_switch_steps': None},
                'real_window_sampling': 'uniform canonical transition times; causal reset padding; warm offsets matched to resets',
                'conditional_code_prior': 'exactly paired real/fake codes and real/wrong-history codes in every D minibatch'}


class ExpandedPPO(CalmPPO):
    _value_update = ValuePPO._value_update

    def _setup_model(self):
        super()._setup_model()
        data = bank()
        self.discriminator = NormalizedDiscriminator(data['mean'], data['std']).to(self.device)
        self.disc_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=3e-4)
        self.train_clips = data['clips']; self.overlap_clips = data['overlap']
        self.install_exploration()

    def install_exploration(self):
        self.policy.action_dist = ConcentratedBeta(2, self.concentration)

    def encoder_regularization(self):
        index = torch.randint(50, (64,))
        z = self.policy.mlp_extractor.encoder(torch.tensor(self.train_clips[index]))
        near = self.policy.mlp_extractor.encoder(torch.tensor(self.overlap_clips[index]))
        return ((z-near).square().sum(-1).mean()+.5*(torch.logsumexp(-2*torch.pdist(z).square(), 0)
                                                    -np.log(64*63/2)))

    @torch.no_grad()
    def quality(self):
        outputs = {}
        quality = RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)
        for split in ('train', 'validation'):
            h, r, left, right, families = quality_panel(split, self.get_env().envs[0].unwrapped.phase)
            z = self.policy.mlp_extractor.encoder(r)
            real = self.discriminator(h, z)
            wrong = self.discriminator(h[left], z[right])
            outputs[split] = (real, wrong, left, families)
        train_real, train_wrong, _, _ = outputs['train']
        threshold = classification_threshold(train_real.numpy(), train_wrong.numpy(), quality)
        result = dict(threshold=threshold, splits={})
        for split, (real, wrong, left, families) in outputs.items():
            ranks = {f: float((real[left]-wrong)[torch.tensor([families[i] == f for i in left.tolist()])]
                             .gt(0).float().mean()) for f in ('hold', 'move', 'brake')}
            margin = (2*F.softplus(real[left])).clamp(max=20)-(2*F.softplus(wrong)).clamp(max=20)
            result['splits'][split] = dict(real=float((real > threshold['threshold']).float().mean()),
                wrong=float((wrong < threshold['threshold']).float().mean()),
                rank=float((real[left] > wrong).float().mean()), family_ranking=ranks,
                margin=float(margin.median()), loss=float(.5*(F.softplus(-real).mean()+F.softplus(wrong).mean())))
        result['score'] = min(min(r['real']/.85, r['wrong']/.85, r['rank']/.9,
                                 min(r['family_ranking'].values())/.8, r['margin']/.2)
                              for r in result['splits'].values())
        result['passed'] = bool(threshold['train_passed'] and result['score'] >= 1.)
        return result

    def fit_discriminator(self, maximum_updates=32768, minimum_updates=32):
        start = time.monotonic(); policy_before = parameter_hash(self.policy)
        current_h = np.asarray(self.pending_history, np.float32).reshape(-1, 20)
        current_r = np.asarray(self.pending_reference, np.float32).reshape(-1, 42)
        all_h = np.concatenate((self.replay_history, current_h))
        all_r = np.concatenate((self.replay_reference, current_r))
        h = torch.tensor(all_h); references = torch.tensor(all_r)
        before = self.quality(); metrics = before; trace = []
        best_key = (before['score'], -before['splits']['validation']['loss'])
        best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
        best_update = stale = updates = 0; stop = 'maximum_updates'
        data = bank(phase=self.get_env().envs[0].unwrapped.phase)
        quality = RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)
        for updates in range(1, maximum_updates+1):
            real, clips, fake = discriminator_batch(data, h, references, len(current_h))
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(clips)
                wrong_h = real.roll(int(torch.randint(1, 128, ()).item()), 0)
                mask = incompatible_pairs(wrong_h, clips, quality)
            normalized = self.discriminator.normalized(real).detach().requires_grad_(True)
            positive = self.discriminator.forward_normalized(normalized, z)
            conditional = (.5*(F.softplus(-positive[mask]).mean()+
                           F.softplus(self.discriminator(wrong_h[mask], z[mask])).mean()) if mask.any() else None)
            if fake is not None:
                generated = self.discriminator(fake, z)
                classification = .5*(F.softplus(-positive).mean()+F.softplus(generated).mean())
                if conditional is not None:
                    classification = (2*classification+conditional)/3
            elif conditional is not None:
                classification = conditional
            else:
                continue
            gradient = torch.autograd.grad(positive.sum(), normalized, create_graph=True)[0]
            l2 = sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim > 1)
            loss = classification+5.*gradient.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()+1e-4*l2
            self.disc_optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.); self.disc_optimizer.step()
            if updates % 128 == 0:
                metrics = self.quality()
                trace.append(dict(updates=updates, quality=metrics))
                key = (metrics['score'], -metrics['splits']['validation']['loss'])
                if key[0] > best_key[0]+.002 or (key[0] >= best_key[0] and key[1] > best_key[1]+.001):
                    best_key = key; best_update = updates; stale = 0
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                else:
                    stale += 1
                if updates % 1024 == 0:
                    print('D', updates, 'score', round(metrics['score'], 4), metrics['passed'], flush=True)
                if metrics['passed'] and updates >= minimum_updates:
                    stop = 'quality_reached'; break
                if stale >= 64:
                    stop = 'development_plateau'; break
        if stop != 'quality_reached':
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
            metrics = self.quality()
        self.replay_history = all_h[-8192:].copy(); self.replay_reference = all_r[-8192:].copy()
        self.pending_history = []; self.pending_reference = []
        if parameter_hash(self.policy) != policy_before:
            raise RuntimeError('D fitting changed the policy')
        return dict(passed=bool(metrics['passed']), stop_reason=stop, updates=updates, selected_updates=best_update,
                    before=before, after=metrics, trace=trace, elapsed_s=time.monotonic()-start)

    def train(self):
        self._value_update()
        self.last_quality = self.fit_discriminator()
        self.last_audit['discriminator'] = self.last_quality
        if not self.last_quality['passed']:
            raise RewardQualityFailure('expanded_discriminator_quality_failure')


def fresh(predictor, identity, seed=0, n_steps=1024, n_epochs=10):
    env = ExpandedEnv()
    # Fresh actor, critic, motion encoder, D and optimizers. Reuse only the
    # immutable physical feature extractor, just as in the small-repertoire run.
    model = make_calm(env, predictor, identity, seed=seed, n_steps=n_steps, n_epochs=n_epochs)
    model.__class__ = ExpandedPPO
    model.value_settings = ValueSettings(True)
    model.policy.__class__ = ValuePolicy; model.policy.value_settings = model.value_settings
    model.policy.value_net = ValueHead(model.policy.value_net, model.value_settings)
    model.policy_class = ValuePolicy; model.policy_kwargs['value_settings'] = asdict(model.value_settings)
    model.concentration = 1.; model.install_exploration()
    data = bank()
    model.discriminator = NormalizedDiscriminator(data['mean'], data['std'])
    model.disc_optimizer = torch.optim.Adam(model.discriminator.parameters(), lr=3e-4)
    model.train_clips = data['clips']; model.overlap_clips = data['overlap']
    return model, env


def save(model, env, path):
    vector = model.get_env()
    model.vector_reset_queue = dict(seeds=copy.deepcopy(vector._seeds), options=copy.deepcopy(vector._options))
    save_calm(model, env, path)


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    env = ExpandedEnv(meta['contract']['environment']['phase'])
    expected = contract(env, meta['contract']['predictor_identity'])
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Expanded repertoire checkpoint mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = ExpandedPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.calm_contract != expected or model.num_timesteps != meta['trained_steps'] or
        parameter_hash(model.policy) != meta['policy_weights_sha256'] or
        parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Expanded runtime identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vector = model.get_env(); vector._seeds = model.vector_reset_queue['seeds']; vector._options = model.vector_reset_queue['options']
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


@torch.no_grad()
def evaluate(model, split='validation', samples=False):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training; env = ExpandedEnv('canonical', split); model.bind(env); cases = []
    try:
        for task in skills(split):
            obs, _ = env.reset(options={'skill': asdict(task)}); rows = []
            while not env.done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, _, info = env.step(action)
                rows.append([env.physical.time, env.physical.position, env.physical.velocity, info['q_ref'], info['v_ref']])
            a = np.asarray(rows); error = a[:, 1]-a[:, 3]; ve = a[:, 2]-a[:, 4]
            h = torch.tensor(np.stack([np.pad(a[max(0, i-9):i+1, 1:3], ((max(0, 9-i), 0), (0, 0)),
                                                   mode='edge').ravel()/np.tile(SCALES, 10) for i in range(len(a))]), dtype=torch.float32)
            refs = torch.tensor(np.repeat(features(task, CLIP_TIMES)[None], len(a), axis=0))
            incompatible = incompatible_pairs(h, refs, RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)).numpy()
            valid = a[:, 0] >= .2
            fraction = float((~incompatible[valid]).mean())
            span = abs(task.end_m-task.start_m)
            coverage = float(np.ptp(a[:, 1])/span) if span > 1e-9 else 1.
            passed = bool(not failed and fraction >= .9 and (span < 1e-9 or coverage >= .75))
            sign = np.sign(task.end_m-task.start_m)
            case = dict(skill=asdict(task), passed=passed, failed=bool(failed), compatibility=fraction,
                        coverage=coverage, position_rmse_m=float(np.sqrt(np.mean(error**2))),
                        velocity_rmse_m_s=float(np.sqrt(np.mean(ve**2))),
                        overshoot_m=float(max(0., np.max(sign*(a[:, 1]-task.end_m)))),
                        final_error_m=float(error[-1]))
            if samples:
                case['samples'] = rows
            cases.append(case)
    finally:
        env.close(); random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
        model.policy.set_training_mode(mode)
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases), failures=sum(c['failed'] for c in cases),
                position_rmse_m=float(np.mean([c['position_rmse_m'] for c in cases])),
                families={f: dict(passed=sum(c['passed'] for c in cases if c['skill']['family'] == f),
                                 total=sum(c['skill']['family'] == f for c in cases)) for f in ('hold', 'move', 'brake')},
                cases=cases)
