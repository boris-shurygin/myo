"""Phase-conditioned acceleration skills; unchanged delayed elastic plant.

Reference acceleration is a physical acceleration indexed by canonical time.
Changing phase rate changes impulse, not just playback speed of a q trajectory.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import copy
import hashlib
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .policy_beta import BetaExcitationPolicy
from .shared_vertical import mlp
from .vertical_calm import SphereEncoder
from .vertical_calm_exploration import ConcentratedBeta
from .vertical_calm_value import ValueHead, ValueSettings
from .vertical_motion import VerticalMotionEnv
from .vertical_motion_ppo import MotionPPO, beta64, parameter_hash
from .vertical_muscles import VerticalConfig, VerticalMuscles
from .train_vertical_ppo import write_json
from stable_baselines3.common.utils import explained_variance


DT = .02
REFERENCE_TIMES = np.arange(101)*DT
REFERENCE_SIZE = len(REFERENCE_TIMES)
OBS_SIZE = 14+REFERENCE_SIZE
HISTORY = 3
ACC_SCALE = .1  # m/s^2; fixed engineering scale, no held-out statistics
EPISODE_SECONDS = 2.


@dataclass(frozen=True)
class AccelerationSkill:
    name: str
    family: str
    magnitude: float
    duration_s: float

    def velocity_primitive(self, phase):
        """Integral of reference acceleration; independent of physical q/v."""
        x = np.clip(np.asarray(phase)/self.duration_s, 0., 1.)
        if self.family == 'transfer':
            return self.magnitude/self.duration_s*30*x*x*(1-x)**2
        return self.magnitude*(10*x**3-15*x**4+6*x**5)

    def acceleration(self, phase):
        x = np.clip(np.asarray(phase)/self.duration_s, 0., 1.)
        if self.family == 'transfer':
            return self.magnitude/self.duration_s**2*60*x*(1-x)*(1-2*x)
        return self.magnitude/self.duration_s*30*x*x*(1-x)**2

    def interval(self, phase, rate, dt=DT):
        phase, rate = np.broadcast_arrays(phase, rate)
        safe = np.where(abs(rate) > 1e-10, rate, 1.)
        average = (self.velocity_primitive(phase+rate*dt)-self.velocity_primitive(phase))/(safe*dt)
        return np.where(abs(rate) > 1e-10, average, self.acceleration(phase))

    def features(self):
        return (self.acceleration(REFERENCE_TIMES)/ACC_SCALE).astype(np.float32)


@lru_cache(maxsize=3)
def skills(split='train'):
    # Whole profile parameter combinations differ, never neighboring frame splits.
    scale = dict(train=1., validation=.9, test=1.1)[split]
    tempo = dict(train=1., validation=1.06, test=.96)[split]
    result = [AccelerationSkill(f'{split}_zero', 'coast', 0., 1.)]
    for family, amount, duration, fast_amount, fast_duration in (
            ('transfer', .01, .8, .02, .5),
            ('velocity_change', .015, .6, .03, .4)):
        for fast in (False, True):
            for sign in (-1, 1):
                result.append(AccelerationSkill(f'{split}_{family}_{"fast" if fast else "normal"}_{sign}',
                    family, float(sign*(fast_amount if fast else amount)*scale),
                    float((fast_duration if fast else duration)*tempo)))
    return tuple(result)


def contexts(split='train', broad=True):
    if not broad:
        return ((0., 0., 1.),)
    if split == 'train':
        return ((-.02, -.015, .75), (0., 0., 1.), (.02, .015, 1.25),
                (-.02, .015, 1.25), (.02, -.015, .75))
    if split == 'validation':
        return ((-.01, -.01, .85), (.01, .01, 1.15), (0., 0., 1.))
    return ((-.015, .012, .9), (.015, -.012, 1.1), (0., 0., 1.))


class AccelerationEnv(gym.Env):
    metadata = {'render_modes': []}
    state_observation = VerticalMotionEnv.state_observation

    def __init__(self, split='train', broad=False):
        super().__init__()
        self.physical = VerticalMuscles(VerticalConfig(variant=4))
        self.split, self.broad = split, broad
        self.action_space = spaces.Box(0., 1., (2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)
        self.remaining = []
        self.previous = np.zeros(2)
        self.skill = skills(split)[0]
        self.done = True
        self.reward_evaluator = None
        self.reset(seed=0)
        self.done = True  # snapshot is valid before SB3's first scheduled reset

    def observation(self):
        return np.r_[self.state_observation(), self.phase/2., self.rate-1., self.skill.features()].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.remaining = []
        if options:
            self.skill = AccelerationSkill(**options['skill'])
            q, v, self.rate = options['context']
        else:
            count = len(skills(self.split))*len(contexts(self.split, self.broad))
            if not self.remaining:
                self.remaining = self.np_random.permutation(count).tolist()
            index = self.remaining.pop()
            self.skill = skills(self.split)[index % len(skills(self.split))]
            q, v, self.rate = contexts(self.split, self.broad)[index//len(skills(self.split))]
        self.phase = -.2*self.rate  # known pre-roll; no impossible instantaneous onset
        self.physical.reset(q)
        # Explicit initial condition only; no q/v corrections after a transition.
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
        v, time, phase = self.physical.velocity, self.physical.time, self.phase
        failed = False
        try:
            self.physical.step(action)
        except RuntimeError as exc:
            if 'left the benchmark workspace' not in str(exc):
                raise
            failed = True
        elapsed = self.physical.time-time
        actual = (self.physical.velocity-v)/elapsed
        desired = float(self.skill.interval(phase, self.rate, elapsed))
        for buffer, value in ((self.acc_history, actual/ACC_SCALE),
                              (self.phase_history, phase/2.),
                              (self.rate_history, self.rate-1.), (self.mask, 1.)):
            buffer[:-1] = buffer[1:]
            buffer[-1] = value
        self.phase += self.rate*elapsed
        self.previous = np.asarray(action).copy()
        h = np.r_[self.acc_history, self.phase_history, self.rate_history, self.mask].astype(np.float32)
        if self.reward_evaluator is None:
            raise RuntimeError('Attach frozen-per-rollout discriminator')
        style = self.reward_evaluator(h, self.skill.features())
        truncated = not failed and self.physical.time+1e-9 >= EPISODE_SECONDS
        self.done = failed or truncated
        info = dict(acceleration_m_s2=actual, target_acceleration_m_s2=desired,
                    acceleration_error_m_s2=actual-desired, style_reward=style,
                    amp_history=h, amp_reference=self.skill.features(), physical_failure=failed)
        return self.observation(), style-10.*failed, failed, truncated, info

    def snapshot(self):
        return dict(physical=self.physical.snapshot(), previous=self.previous.copy(), skill=asdict(self.skill),
            phase=self.phase, rate=self.rate, acc_history=self.acc_history.copy(),
            phase_history=self.phase_history.copy(), rate_history=self.rate_history.copy(), mask=self.mask.copy(),
            done=self.done, remaining=self.remaining.copy(), broad=self.broad,
            rng=copy.deepcopy(self.np_random.bit_generator.state))

    def restore(self, saved):
        self.physical.restore(saved['physical'])
        self.skill = AccelerationSkill(**saved['skill'])
        for key in ('previous', 'phase', 'rate', 'acc_history', 'phase_history', 'rate_history', 'mask',
                    'done', 'remaining', 'broad'):
            setattr(self, key, copy.deepcopy(saved[key]))
        self.np_random.bit_generator.state = copy.deepcopy(saved['rng'])


class AccelerationExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SphereEncoder(mlp(REFERENCE_SIZE, (128, 128)), nn.Linear(128, 8))
        self.predictor = mlp(8, (128,)*4).requires_grad_(False)
        self.actor_private = mlp(22, (128, 128))
        self.critic_private = mlp(22, (128, 128))
        self.policy_net = mlp(256, (128, 128))
        self.value_net = mlp(256, (128, 128))
        self.latent_dim_pi = self.latent_dim_vf = 128

    def encode(self, x):
        return self.encoder(x[:, 14:])

    def forward_actor(self, x):
        return self.actor_from_code(x[:, :14], self.encode(x))

    def actor_from_code(self, state_and_phase, code):
        """Same executor path for a future upper's code, without a raw reference."""
        with torch.no_grad():
            physical = self.predictor(state_and_phase[:, :8])
        private = self.actor_private(torch.cat((state_and_phase, code), -1))
        return self.policy_net(torch.cat((private, physical), -1))

    def forward_critic(self, x):
        with torch.no_grad():
            physical = self.predictor(x[:, :8])
            z = self.encode(x)
        return self.value_net(torch.cat((self.critic_private(torch.cat((x[:, :14], z), -1)), physical), -1))

    def forward(self, x):
        return self.forward_actor(x), self.forward_critic(x)


class AccelerationPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != OBS_SIZE:
            raise ValueError('Acceleration observation contract mismatch')
        self.mlp_extractor = AccelerationExtractor().to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net = ValueHead(self.value_net, ValueSettings(normalized=True))
        with torch.no_grad():
            self.mlp_extractor.encoder[-1].bias[0] = .1
        self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
            lr=lr_schedule(1), **self.optimizer_kwargs)


class AccelerationDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.code = mlp(8, (128, 32))
        self.motion = mlp(4*HISTORY+32, (128, 128))
        self.logit = nn.Linear(128, 1)

    def forward(self, history, code):
        return self.logit(self.motion(torch.cat((history, self.code(code)), -1))).flatten()


def real_history(skill, phase, rate, valid=HISTORY):
    phases = phase+np.arange(-HISTORY+1, 1)*rate*DT
    mask = np.arange(HISTORY) >= HISTORY-valid
    return np.r_[skill.interval(phases, rate)/ACC_SCALE*mask,
                 phases/2.*mask, np.full(HISTORY, rate-1.)*mask, mask].astype(np.float32)


class AccelerationPPO(MotionPPO):
    def _setup_model(self):
        super()._setup_model()
        self.discriminator = AccelerationDiscriminator().to(self.device)
        self.disc_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=3e-4)
        self.concentration = getattr(self, 'concentration', 1.)
        self.install_exploration()
        if not hasattr(self, 'replay_h'):
            self.replay_h = np.empty((0, 4*HISTORY), np.float32)
            self.replay_r = np.empty((0, REFERENCE_SIZE), np.float32)
        self.pending_h, self.pending_r = [], []

    def install_exploration(self):
        self.policy.action_dist = ConcentratedBeta(2, self.concentration)

    def _get_torch_save_params(self):
        return ['policy', 'policy.optimizer', 'discriminator', 'disc_optimizer'], []

    def bind(self, env):
        env.reward_evaluator = self.style_reward

    @torch.no_grad()
    def style_reward(self, h, r):
        z = self.policy.mlp_extractor.encoder(torch.as_tensor(r[None]))
        return float((2*F.softplus(self.discriminator(torch.as_tensor(h[None]), z))).clamp(max=20))

    def guarded_step(self, loss, observations, old):
        refs = torch.tensor(np.stack([s.features() for s in skills()]))
        z = self.policy.mlp_extractor.encoder(refs)
        # No alignment regularizer between distinct phases: code denotes full profile.
        uniform = torch.logsumexp(-2*torch.pdist(z).square(), 0)-np.log(len(z)*(len(z)-1)/2)
        return super().guarded_step(loss+.05*uniform, observations, old)

    @torch.no_grad()
    def quality(self):
        result = {}
        for split in ('train', 'validation'):
            h, r = [], []
            for s in skills(split):
                for rate in (.85, 1.15):
                    for phase in np.linspace(-.15, 1.6, 32):
                        h.append(real_history(s, phase, rate))
                        r.append(s.features())
            h, r = torch.tensor(np.stack(h)), torch.tensor(np.stack(r))
            z = self.policy.mlp_extractor.encoder(r)
            real = self.discriminator(h, z)
            near = h.clone(); far = h.clone()
            sign = torch.where(torch.arange(len(h)) % 2 == 0, 1., -1.)[:, None]
            near[:, :HISTORY] += sign*.5  # .05 m/s^2 bias
            far[:, :HISTORY] += sign*2.  # .20 m/s^2 bias
            a, b = self.discriminator(near, z), self.discriminator(far, z)
            result[split] = dict(real=float((real > 0).float().mean()),
                wrong=float((b < 0).float().mean()), rank=float(((real > a)&(a > b)).float().mean()),
                margin=float((2*F.softplus(real)-2*F.softplus(b)).median()),
                loss=float((F.softplus(-real).mean()+F.softplus(b).mean())/2))
        score = min(min(v['real']/.85, v['wrong']/.85, v['rank']/.85, v['margin']/.2) for v in result.values())
        return dict(passed=score >= 1., score=score, splits=result)

    def fit_discriminator(self, maximum_updates=4096):
        before = parameter_hash(self.policy)
        self.replay_h = np.concatenate((self.replay_h, np.asarray(self.pending_h, np.float32).reshape(-1, 4*HISTORY)))[-8192:]
        self.replay_r = np.concatenate((self.replay_r, np.asarray(self.pending_r, np.float32).reshape(-1, REFERENCE_SIZE)))[-8192:]
        self.pending_h, self.pending_r = [], []
        best_score, stale, best, trace = -np.inf, 0, None, []
        for update in range(1, maximum_updates+1):
            ids = np.random.randint(len(skills()), size=128)
            phases = np.random.uniform(-.2, 1.8, 128)
            rates = np.random.choice([.75, 1., 1.25], 128)
            lengths = np.random.choice([1, 2, 3], 128, p=[.01, .01, .98])
            real = torch.tensor(np.stack([real_history(skills()[i], p, r, int(n))
                for i, p, r, n in zip(ids, phases, rates, lengths)]), requires_grad=True)
            refs = torch.tensor(np.stack([skills()[i].features() for i in ids]))
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(refs)
            wrong = real.detach().clone()
            # Both signs, coherent offsets and shape errors; masks match positives.
            bias = np.random.choice([-1., 1.], (128, 1))*np.random.uniform(.25, 4., (128, 1))
            perturb = bias+np.random.normal(0., .1, (128, HISTORY))
            wrong[:, :HISTORY] += torch.tensor(perturb, dtype=torch.float32)*wrong[:, 3*HISTORY:]
            positive, negative = self.discriminator(real, z), self.discriminator(wrong, z)
            classification = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
            if len(self.replay_h):
                index = np.random.randint(len(self.replay_h), size=128)
                fake = torch.tensor(self.replay_h[index]); fr = torch.tensor(self.replay_r[index])
                # Real and generated examples have identical code/phase/mask priors.
                with torch.no_grad():
                    fz = self.policy.mlp_extractor.encoder(fr)
                    # Reconstruct expected acceleration from the complete reference
                    # on the SAME actual phase history, rather than resampling phase.
                    target = expected_history(fake, fr)
                generated = self.discriminator(fake, fz)
                paired = self.discriminator(target, fz)
                classification = (2*classification+.5*(F.softplus(-paired).mean()+F.softplus(generated).mean()))/3
            grad = torch.autograd.grad(positive.sum(), real, create_graph=True)[0][:, :HISTORY]
            loss = classification+5*grad.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()
            self.disc_optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.)
            self.disc_optimizer.step()
            if update % 128 == 0:
                quality = self.quality(); trace.append(dict(update=update, **quality))
                score = quality['score']
                if score > best_score+.002:
                    best_score, stale = score, 0
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                else:
                    stale += 1
                if quality['passed']:
                    reason = 'quality_reached'; break
                if stale >= 16:
                    reason = 'development_plateau'; break
        else:
            reason = 'maximum_updates'
        if reason != 'quality_reached' and best is not None:
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
        assert before == parameter_hash(self.policy), 'D fitting changed motor weights'
        return dict(updates=update, stop_reason=reason, quality=self.quality(), trace=trace)

    def train(self):
        if self.target_kl is None or self.clip_range_vf is not None or self.use_sde:
            raise ValueError("Motion PPO requires exact KL guard, no value clip or gSDE")
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        buffer = self.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1, OBS_SIZE), device=self.device)
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(observations).distribution)
        head = self.policy.value_net
        rollout_digest = hashlib.sha256()
        for array in (buffer.observations, buffer.actions, buffer.rewards, buffer.values,
                      buffer.returns, buffer.advantages, buffer.log_probs):
            rollout_digest.update(array.tobytes())
        head.update(buffer.returns, self.policy)
        scale = float(head.scale) if True else 1.
        raw_losses = []
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        norms, divergences, rejected = [], [], []
        metrics = {k: [] for k in ("policy_loss", "value_loss", "entropy", "clip_fraction")}
        proceed = True
        for _ in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage) > 1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor_loss = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip, 1+clip)).mean()
                raw_value_loss = (values.flatten()-batch.returns).square().mean()
                value_loss = raw_value_loss/scale**2
                loss = actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted, divergence, norm, encoder_norm = self.guarded_step(loss, observations, old)
                if not accepted:
                    rejected.append(divergence if np.isfinite(divergence) else None)
                    proceed = False
                    break
                raw_losses.append(float(raw_value_loss.detach()))
                norms.append(encoder_norm)
                divergences.append(divergence)
                for key, value in (("policy_loss", actor_loss), ("value_loss", value_loss),
                                   ("entropy", entropy.mean()),
                                   ("clip_fraction", (abs(ratio-1)>clip).float().mean())):
                    metrics[key].append(float(value.detach()))
            self._n_updates += 1
            if not proceed:
                break
        with torch.no_grad():
            z = self.policy.mlp_extractor.encode(observations)
            distribution = self.policy.get_distribution(observations).distribution
        ev = float(explained_variance(buffer.values.flatten(), buffer.returns.flatten()))
        self.last_audit = {"accepted_steps": self.accepted_steps-before, "rejected_kl": rejected,
            "max_accepted_kl": max(divergences, default=0.),
            "encoder_gradient_norm": float(np.mean(norms)) if norms else 0.,
            "code_std": z.std(0, unbiased=False).cpu().tolist(),
            "code_saturation": float((abs(z)>.98).float().mean()),
            "action_mean": distribution.mean.mean(0).cpu().tolist(),
            "action_std": distribution.stddev.mean(0).cpu().tolist(),
            "critic_explained_variance": ev if np.isfinite(ev) else None,
            "reward_mean": float(buffer.rewards.mean()),
            **{k: float(np.mean(v)) if v else 0. for k, v in metrics.items()}}
        with torch.no_grad():
            post_values = self.policy.predict_values(observations).flatten().cpu().numpy()
        returns = buffer.returns.flatten()
        post_ev = float(explained_variance(post_values, returns))
        self.last_audit.update(value_normalized=True,
            rollout_sha256=rollout_digest.hexdigest(),
            value_raw_mse=float(np.mean(raw_losses)) if raw_losses else None,
            value_post_raw_mse=float(np.mean((post_values-returns)**2)),
            critic_post_explained_variance=post_ev if np.isfinite(post_ev) else None,
            target_mean=float(returns.mean()), target_std=float(returns.std()),
            value_running_mean=float(head.mean), value_running_std=float(head.scale),
            value_running_count=int(head.count))
        for key, values in metrics.items():
            self.logger.record("train/"+key, float(np.mean(values)) if values else 0.)
        self.logger.record("train/exact_kl", self.last_audit["max_accepted_kl"])


def expected_history(h, refs):
    """Canonical reference samples are a LABEL, never a physical outcome input."""
    # Exact lookup of profile identity avoids interpolation changing D real labels.
    canonical = torch.tensor(np.stack([s.features() for s in skills()]))
    ids = (refs[:, None]-canonical[None]).square().sum(-1).argmin(-1).numpy()
    if not torch.allclose(refs, canonical[ids], atol=1e-6, rtol=0):
        raise ValueError('Generated replay reference is not in the training bank')
    result = h.clone()
    for j, i in enumerate(ids):
        p = h[j, HISTORY:2*HISTORY].numpy()*2.
        rate = h[j, 2*HISTORY:3*HISTORY].numpy()+1.
        result[j, :HISTORY] = torch.tensor(skills()[i].interval(p, rate)/ACC_SCALE)*h[j, 3*HISTORY:]
    return result


def make_model(env, predictor, identity, seed=0, n_steps=1024, n_epochs=10):
    model = AccelerationPPO(AccelerationPolicy, env, seed=seed, device='cpu', learning_rate=3e-4,
        n_steps=n_steps, batch_size=128, n_epochs=n_epochs, gamma=.99, gae_lambda=.95,
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop, optimizer_kwargs=dict(alpha=.99, eps=1e-5)))
    model.policy.mlp_extractor.predictor.load_state_dict(predictor.encoder.state_dict())
    model.predictor_identity = identity
    model.bind(env)
    return model


def contract(env, identity):
    return dict(schema='myo.acceleration_calm.v1', physical=env.physical.contract(), predictor_identity=identity,
        observation_order='state12; phase_s/2; phase_rate-1; acceleration101/.1',
        state_names=env.physical.contract()['state_names']+['previous_excitation/upper', 'previous_excitation/lower'],
        reference_times_s=REFERENCE_TIMES.tolist(), action_mapping=['upper', 'lower'],
        phase_semantics='canonical seconds; a_desired=a_profile(phase); phase advances at commanded rate',
        anticipation='phase and constant commanded rate; first experiment rate fixed per episode; .2s pre-roll',
        acceleration='interval mean delta_velocity/actual_dt; label is mean profile over SAME physical interval',
        evaluation='90% intervals error<=.05m/s2 and active RMSE/reference RMS<=.75; active abs(a_ref)>=.02; exclude first.2s',
        discriminator='causal acceleration3/.1, phase_start3/2, rate3-1, valid_mask3; code8; no q or v',
        gradient_routing='encoder actor PPO + sphere regularizer; critic/D detached code; physical predictor frozen',
        reward='min(20,2*softplus(D)); failure -10; no direct tracking or effort',
        value='output-preserving normalization from first rollout; raw V in GAE',
        episode_seconds=EPISODE_SECONDS, source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), Path(__file__).with_name('vertical_motion.py'),
             Path(__file__).with_name('vertical_motion_ppo.py'), Path(__file__).with_name('vertical_calm_value.py'),
             Path(__file__).with_name('vertical_calm.py'), Path(__file__).with_name('policy_beta.py'),
             Path(__file__).with_name('vertical_calm_exploration.py'))},
        dataset={s: [asdict(k) for k in skills(s)] for s in ('train', 'validation', 'test')},
        contexts={s: contexts(s) for s in ('train', 'validation', 'test')})


def save(model, env, path):
    path = Path(path)
    vec = model.get_env(); wrapper = vec.envs[0]
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'), dict(contract=model.acceleration_contract,
        trained_steps=model.num_timesteps, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)))


def load(path, *, resume=False):
    import json
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    env = AccelerationEnv()
    # JSON converts tuples to lists; canonicalize both contracts consistently.
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Acceleration checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = AccelerationPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected):
        raise ValueError('Acceleration checkpoint identity mismatch')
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
    env = AccelerationEnv(split, broad); model.bind(env)
    cases = []
    try:
        for skill in skills(split):
            for context in contexts(split, broad):
                obs, _ = env.reset(options=dict(skill=asdict(skill), context=context))
                rows = []
                while not env.done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, failed, _, info = env.step(action)
                    rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                                 info['acceleration_m_s2'], info['target_acceleration_m_s2'], *action])
                a = np.array(rows); scored = a[:, 0] >= .2-1e-9
                error = a[:, 3]-a[:, 4]
                fraction = float((abs(error[scored]) <= .05).mean()) if scored.any() else 0.
                active = scored & (abs(a[:, 4]) >= .02)
                active_rmse = float(np.sqrt(np.mean(error[active]**2))) if active.any() else None
                active_nrmse = active_rmse/float(np.sqrt(np.mean(a[active, 4]**2))) if active.any() else None
                case = dict(skill=asdict(skill), context=context, failed=failed,
                    passed=bool(not failed and fraction >= .9 and (active_nrmse is None or active_nrmse <= .75)), fraction=fraction,
                    acceleration_rmse_m_s2=float(np.sqrt(np.mean(error[scored]**2))) if scored.any() else 1e6,
                    active_rmse_m_s2=active_rmse, active_nrmse=active_nrmse,
                    velocity_impulse_error_m_s=float(np.sum(error)*DT),
                    position_span_m=float(np.ptp(a[:, 1])), final_velocity_m_s=float(a[-1, 2]))
                if samples:
                    case['samples'] = rows
                cases.append(case)
    finally:
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        model.policy.set_training_mode(mode)
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases),
        failures=sum(c['failed'] for c in cases),
        acceleration_rmse_m_s2=float(np.mean([c['acceleration_rmse_m_s2'] for c in cases])), cases=cases)
