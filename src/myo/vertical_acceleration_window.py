"""ACC-WINDOW-01: causal window-conditioned PPO on the unchanged native plant."""
import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import RolloutBufferSamples
from stable_baselines3.common.utils import explained_variance

from . import vertical_acceleration_native_single as native
from . import vertical_acceleration_protocol as baseline
from .policy_beta import BetaExcitationPolicy, BetaExcitationDistribution
from .shared_vertical import mlp
from .train_vertical_hierarchy import backoff_rejected_rollout
from .train_vertical_ppo import write_json
from .vertical_calm import SphereEncoder
from .vertical_calm_value import ValueHead, ValueSettings
from .vertical_motion import VerticalMotionEnv
from .vertical_motion_ppo import MotionPPO, beta64, parameter_hash
from .vertical_muscles import VerticalConfig, VerticalMuscles

SCHEMA = 'myo.acceleration_window.v1'
HISTORY, OBS_SIZE, DT, ACC_SCALE = 15, 143, .02, .1
BOOTSTRAP = Path('runs/acceleration_time_alignment/ACC-TA01-checked/physical_trajectories.json')
PROTOCOL = copy.deepcopy(baseline.PROTOCOL)
PROTOCOL.update(study='ACC-WINDOW-01', version='1.0', run_id='ACC-WIN01',
    goal='phase-free distribution of ordered 300ms acceleration windows',
    episode_seconds=1.2, history=15, observation_size=143,
    precision='float32 parameters; float64 forward arithmetic/actions/Beta likelihood',
    success='M<=.5 and coverage>=.7, no physical failure; two regular confirmations',
    selection='physical failures then symmetric window M; earliest tie',
    discriminator='LS/R1=5/L2=.01; real11; physical fake7/8 + equilibrium1/8',
    discriminator_minimum_fit=1024, discriminator_check=128,
    discriminator_patience=6, discriminator_progress=.005,
    bootstrap_minimum_windows=128, bootstrap_motor_budget=8192)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def reference():
    return np.diff(native.witness()['velocities'])[5:]/DT


def windows(accelerations):
    a = np.asarray(accelerations, float)
    if len(a) < HISTORY:
        return np.empty((0, HISTORY), dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(a, HISTORY).copy()


def window_metrics(actual):
    x, y = windows(actual), windows(reference())
    if not len(x):
        return dict(m=None, coverage=0., window_count=0, success=False)
    scale = np.mean(reference()**2)
    distance = np.mean((x[:, None]-y[None])**2, axis=-1)/scale
    zero_distance = np.mean(y**2, axis=-1)/scale
    zero_cost = .5*(zero_distance.min()+zero_distance.mean())
    cost = .5*(distance.min(1).mean()+distance.min(0).mean())
    m, coverage = float(cost/zero_cost), float(np.mean(distance.min(0) <= .5))
    a = np.asarray(actual)
    signs = np.sign(a[np.abs(a) > .02])
    return dict(m=m, coverage=coverage, window_count=len(x), success=m<=.5 and coverage>=.7,
        acceleration_mean_m_s2=float(a.mean()), acceleration_std_m_s2=float(a.std()),
        acceleration_rms_m_s2=float(np.sqrt(np.mean(a*a))), impulse_m_s=float(a.sum()*DT),
        sign_changes=int(np.sum(signs[1:] != signs[:-1])),
        nearest_reference_window=distance.argmin(1).tolist(),
        reference_nearest_error=distance.min(0).tolist())


class WindowEnv(gym.Env):
    """No reference clock; an administrative time limit has raw-value bootstrap."""
    state_observation = VerticalMotionEnv.state_observation

    def __init__(self):
        super().__init__()
        self.physical = VerticalMuscles(VerticalConfig(variant=4))
        self.action_space = spaces.Box(0., 1., (2,), dtype=np.float64)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)
        self.reward_evaluator = None
        self.episode = -1
        self.reset(seed=0)
        self.done = True

    def observation(self):
        return np.r_[self.state_observation(), self.history, self.valid,
                     native.skills()[0].features()].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError('One pinned initial condition')
        gym.Env.reset(self, seed=seed)
        self.physical.reset(0.)
        self.previous = self.physical.excitation.copy()
        self.history = np.zeros(HISTORY, np.float32)
        self.valid = np.zeros(HISTORY, np.float32)
        self.done = False
        self.episode += 1
        return self.observation(), {}

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the completed window episode')
        velocity, started = self.physical.velocity, self.physical.time
        failed = False
        try:
            self.physical.step(action)
        except RuntimeError as exc:
            if 'left the benchmark workspace' not in str(exc):
                raise
            failed = True
        elapsed = self.physical.time-started
        acceleration = (self.physical.velocity-velocity)/elapsed
        self.history[:-1] = self.history[1:]
        self.valid[:-1] = self.valid[1:]
        self.history[-1] = acceleration/ACC_SCALE
        self.valid[-1] = float(elapsed >= DT-1e-9)
        self.previous = np.asarray(action).copy()
        scored = bool(self.valid.all())
        if scored and self.reward_evaluator is None:
            raise RuntimeError('Attach the frozen window reward')
        style = self.reward_evaluator(self.history) if scored else 0.
        truncated = not failed and self.physical.time >= PROTOCOL['episode_seconds']-1e-9
        self.done = failed or truncated
        info = dict(physical_failure=failed, reward_scored=scored, style_reward=style,
            amp_history=self.history.copy(), physical_episode_id=self.episode,
            acceleration_m_s2=acceleration, interval_dt_s=elapsed,
            physical_time_s=self.physical.time, physical_q_m=self.physical.position,
            physical_v_m_s=self.physical.velocity)
        return self.observation(), style-10.*failed, failed, truncated, info

    def snapshot(self):
        return dict(physical=self.physical.snapshot(), previous=self.previous.copy(),
            history=self.history.copy(), valid=self.valid.copy(), done=self.done,
            episode=self.episode, rng=copy.deepcopy(self.np_random.bit_generator.state))

    def restore(self, saved):
        self.physical.restore(saved['physical'])
        for key in ('previous','history','valid','done','episode'):
            setattr(self, key, copy.deepcopy(saved[key]))
        self.np_random.bit_generator.state = copy.deepcopy(saved['rng'])


class ComputeLinear(nn.Linear):
    """Keep parameter/optimizer dtype; avoid batch-dependent float32 logits."""
    def forward(self, x):
        return F.linear(x.double(), self.weight.double(), self.bias.double() if self.bias is not None else None)


def precise_mlp(input_size, sizes):
    layers = []
    for size in sizes:
        layers.extend((ComputeLinear(input_size, size), nn.SiLU()))
        input_size = size
    return nn.Sequential(*layers)


def precise_linear(original):
    result = ComputeLinear(original.in_features, original.out_features)
    result.load_state_dict(original.state_dict())
    return result


class WindowExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SphereEncoder(precise_mlp(101, (128,128)), ComputeLinear(128,8))
        self.predictor = precise_mlp(8, (128,)*4).requires_grad_(False)
        self.actor_private = precise_mlp(50, (128,128))
        self.critic_private = precise_mlp(50, (128,128))
        self.policy_net = precise_mlp(256, (128,128))
        self.value_net = precise_mlp(256, (128,128))
        self.latent_dim_pi = self.latent_dim_vf = 128

    def encode(self, x):
        return self.encoder(x[:, 42:])

    def forward_actor(self, x):
        with torch.no_grad():
            body = self.predictor(x[:, :8])
        own = self.actor_private(torch.cat((x[:, :42], self.encode(x)), -1))
        return self.policy_net(torch.cat((own, body), -1))

    def forward_critic(self, x):
        with torch.no_grad():
            body, z = self.predictor(x[:, :8]), self.encode(x)
        own = self.critic_private(torch.cat((x[:, :42], z), -1))
        return self.value_net(torch.cat((own, body), -1))

    def forward(self, x):
        return self.forward_actor(x), self.forward_critic(x)


class PreciseBeta(BetaExcitationDistribution):
    def __init__(self, multiplier=1.):
        super().__init__(2)
        self.multiplier = multiplier

    def proba_distribution(self, parameters):
        alpha, beta = (F.softplus(parameters.double())+.05).chunk(2, -1)
        self.distribution = torch.distributions.Beta(alpha*self.multiplier, beta*self.multiplier)
        return self


class WindowPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != OBS_SIZE:
            raise ValueError('Window observation contract mismatch')
        self.mlp_extractor = WindowExtractor().to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = precise_linear(self.action_net)
        self.value_net = ValueHead(precise_linear(self.value_net), ValueSettings(normalized=True))
        with torch.no_grad():
            self.mlp_extractor.encoder[-1].bias[0] = .1
        self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
            lr=lr_schedule(1), **self.optimizer_kwargs)
        self.action_dist = PreciseBeta()


class PreciseBuffer(RolloutBuffer):
    def reset(self):
        super().reset()
        self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float64)

    def _get_samples(self, indices, env=None):
        return RolloutBufferSamples(*map(self.to_torch, (
            self.observations[indices], self.actions[indices], self.values[indices].flatten(),
            self.log_probs[indices].flatten(), self.advantages[indices].flatten(), self.returns[indices].flatten())))


class WindowDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.code = mlp(8, (128,32))
        self.motion = mlp(HISTORY+32, (128,128))
        self.logit = nn.Linear(128,1)

    def forward(self, history, code):
        return self.logit(self.motion(torch.cat((history.float(), self.code(code.float())), -1))).flatten()


def bootstrap_data():
    rows = json.loads(BOOTSTRAP.read_text())
    selected = [r for r in rows if r['name'] in ('equilibrium','best_mean','last_mean')]
    assert len(selected) == 3
    result = {}
    for record in selected:
        a = np.diff(record['velocities_m_s'])/np.diff(record['times_s'])
        result[record['name']] = (windows(a)/ACC_SCALE).astype(np.float32)
    return result


def draw_episodes(groups, rng, count):
    ids = rng.randint(len(groups), size=count)
    return np.stack([groups[i][rng.randint(len(groups[i]))] for i in ids])


class WindowPPO(MotionPPO):
    def _setup_model(self):
        super()._setup_model()
        self.discriminator = WindowDiscriminator().to(self.device)
        self.disc_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=3e-4)
        self.concentration = getattr(self, 'concentration', 1.)
        self.install_exploration()
        self.reward_discriminator = copy.deepcopy(self.discriminator).requires_grad_(False)
        self.reward_encoder = copy.deepcopy(self.policy.mlp_extractor.encoder).requires_grad_(False)
        if not hasattr(self, 'replay'):
            self.replay, self.valid_windows_seen = [], 0
            self.discriminator_rng = np.random.RandomState(10000)
            self.total_d_updates, self.d_fit = 0, None

    def install_exploration(self):
        self.policy.action_dist = PreciseBeta(self.concentration)

    def _get_torch_save_params(self):
        return ['policy','policy.optimizer','discriminator','disc_optimizer',
                'reward_discriminator','reward_encoder'], []

    def bind(self, env):
        env.reward_evaluator = self.style_reward

    def freeze_reward(self):
        self.reward_discriminator.load_state_dict(self.discriminator.state_dict())
        self.reward_encoder.load_state_dict(self.policy.mlp_extractor.encoder.state_dict())

    @torch.no_grad()
    def style_reward(self, history):
        ref = torch.tensor(native.skills()[0].features()[None])
        score = self.reward_discriminator(torch.tensor(history[None]), self.reward_encoder(ref))
        return float((2*F.softplus(score/20)).clamp(max=20))

    def record(self, info):
        if info['reward_scored']:
            self.replay.append(dict(episode=info['physical_episode_id'], h=info['amp_history'].copy()))
            self.replay = self.replay[-8192:]
            self.valid_windows_seen += 1

    def fake_groups(self):
        expected = getattr(self,'study',{}).get('bootstrap_identity')
        if expected is not None and sha256(BOOTSTRAP)!=expected:
            raise ValueError('Pinned bootstrap dataset changed')
        boot = bootstrap_data()
        if self.valid_windows_seen < 128:
            return list(boot.values()), boot['equilibrium']
        groups = {}
        for row in self.replay:
            groups.setdefault(row['episode'], []).append(row['h'])
        return [np.asarray(v) for v in groups.values()], boot['equilibrium']

    @torch.no_grad()
    def quality(self):
        real = torch.tensor(windows(reference())/ACC_SCALE, dtype=torch.float32)
        z = self.policy.mlp_extractor.encoder(torch.tensor(native.skills()[0].features()[None])).expand(len(real),-1)
        scores = self.discriminator(real,z)
        zero = self.discriminator(torch.zeros_like(real),z)
        reward = lambda s: (2*F.softplus(s/20)).clamp(max=20)
        rank = float((reward(scores)>reward(zero)).float().mean())
        margin = float((reward(scores)-reward(zero)).median())
        score = min(rank/.9, margin/.02)
        return dict(passed=rank>=.9 and margin>=.02, score=score,
                    mean_score=float(np.minimum([rank/.9, margin/.02], 1.1).mean()),
                    rank_zero=rank, margin=margin)

    def d_objective(self, real, fake, *, gradient):
        real = real.detach().requires_grad_(gradient)
        with torch.no_grad():
            z = self.policy.mlp_extractor.encoder(torch.tensor(native.skills()[0].features()[None]))
        positive = self.discriminator(real,z.expand(len(real),-1))
        negative = self.discriminator(fake,z.expand(len(fake),-1))
        classification = .5*((positive-1).square().mean()+(negative+1).square().mean())
        derivative = torch.autograd.grad(positive.sum(),real,create_graph=gradient)[0]
        return classification+5*derivative.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()

    def fit_discriminator(self, budget, checkpoint=None):
        before = parameter_hash(self.policy)
        groups, equilibrium = self.fake_groups()
        target = (windows(reference())/ACC_SCALE).astype(np.float32)

        def batch(rng, size=128):
            real = target[rng.randint(len(target),size=size)]
            fake = np.concatenate((equilibrium[rng.randint(len(equilibrium), size=size//8)],
                                   draw_episodes(groups,rng,size-size//8)))
            return torch.tensor(real), torch.tensor(fake)

        if self.d_fit is None:
            monitor_rng = np.random.RandomState(20000)
            self.d_fit = dict(updates=0, anchor=None, stale=0, best_j=None, best=None,
                monitor=[batch(monitor_rng) for _ in range(8)], trace=[],
                policy_hash=before, phase='fitting')
        fit = self.d_fit
        assert fit['policy_hash']==before
        initial = self.total_d_updates
        reason = 'maximum_updates'
        while fit['updates'] < 32768 and self.total_d_updates-initial < budget:
            real, fake = batch(self.discriminator_rng)
            objective = self.d_objective(real, fake, gradient=True)
            if not torch.isfinite(objective):
                raise FloatingPointError('Nonfinite discriminator objective')
            self.disc_optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(),5.)
            self.disc_optimizer.step()
            fit['updates'] += 1
            self.total_d_updates += 1
            if fit['updates'] % 128 == 0:
                j = float(np.mean([float(self.d_objective(a,b,gradient=True).detach()) for a,b in fit['monitor']]))
                q = self.quality()
                progress = fit['anchor'] is None or j < fit['anchor']*.995
                if progress:
                    fit['anchor'],fit['stale'] = j,0
                else:
                    fit['stale'] += 1
                fit['trace'].append(dict(updates=fit['updates'], objective=j, **q))
                if q['passed'] and (fit['best_j'] is None or j<fit['best_j']):
                    fit['best_j'] = j
                    fit['best'] = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                if fit['updates']>=1024 and fit['stale']>=6 and q['passed']:
                    reason = 'ready'; break
                if fit['updates'] % 1024 == 0:
                    print('D',self.num_timesteps,fit['updates'],'J',round(j,6),
                          'margin',round(q['margin'],5),'stale',fit['stale'],flush=True)
                    if checkpoint:
                        checkpoint()
        if fit['best'] is not None:
            self.discriminator.load_state_dict(fit['best'][0])
            self.disc_optimizer.load_state_dict(fit['best'][1])
        q = self.quality()
        q['objective'] = fit['best_j'] if fit['best_j'] is not None else fit['trace'][-1]['objective']
        result = dict(updates=self.total_d_updates-initial, fit_updates=fit['updates'],
                      stop_reason=reason, quality=q, trace=fit['trace'])
        self.d_fit = None
        assert before==parameter_hash(self.policy)
        return result

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        buffer = self.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1,OBS_SIZE))
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(observations).distribution)
            log_prob = self.policy.evaluate_actions(observations,torch.tensor(buffer.actions.reshape(-1,2)))[1]
            ratio_error = float(((log_prob-torch.tensor(buffer.log_probs.reshape(-1))).exp()-1).abs().max())
        if ratio_error > 1e-8:
            raise FloatingPointError(f'Unchanged-policy likelihood mismatch: {ratio_error}')
        head = self.policy.value_net
        head.update(buffer.returns,self.policy)
        scale = float(head.scale)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        divergences, rejected, losses = [], [], []
        proceed = True
        for _ in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations,batch.actions)
                a = batch.advantages
                a = (a-a.mean())/(a.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor_loss = -torch.minimum(a*ratio,a*ratio.clamp(1-clip,1+clip)).mean()
                value_loss = (values.flatten()-batch.returns).square().mean()/scale**2
                loss = actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted, kl, _, _ = self.guarded_step(loss,observations,old)
                if not accepted:
                    rejected.append(kl if np.isfinite(kl) else None)
                    proceed=False; break
                divergences.append(kl)
                losses.append([float(actor_loss.detach()),float(value_loss.detach()),float(entropy.mean().detach())])
            self._n_updates+=1
            if not proceed:
                break
        with torch.no_grad():
            distribution = self.policy.get_distribution(observations).distribution
            values = self.policy.predict_values(observations).flatten().numpy()
        ev = float(explained_variance(values,buffer.returns.flatten()))
        self.last_audit = dict(accepted_steps=self.accepted_steps-before, rejected_kl=rejected,
            max_accepted_kl=max(divergences,default=0.), ratio_recompute_max_error=ratio_error,
            action_mean=distribution.mean.mean(0).numpy().tolist(), action_std=distribution.stddev.mean(0).numpy().tolist(),
            reward_mean=float(buffer.rewards.mean()), critic_explained_variance=ev if np.isfinite(ev) else None,
            value_mean=float(head.mean), value_scale=scale, value_count=float(head.count),
            losses=np.mean(losses,axis=0).tolist() if losses else None)
        self.logger.record('train/exact_kl', self.last_audit['max_accepted_kl'])


class Capture(BaseCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model,self.model.study)

    def _on_step(self):
        info = self.locals['infos'][0]
        assert np.array_equal(self.locals['actions'], self.locals['clipped_actions'])
        self.model.record(info)
        return True


@dataclass
class MotorMonitor(baseline.Monitor):
    def observe(self,steps,panel):
        # An absent valid window is not progress against an absent initial record.
        if not np.isfinite(self.anchor):
            self.anchor = np.finfo(float).max
        return super().observe(steps,dict(mean_profile_mse=panel['mean_m'] if panel['mean_m'] is not None else float('inf'),
            successes=panel['successes'], total=panel['total'],failures=panel['failures']))


def make_model(predictor, identity, *, n_steps=1024,n_epochs=10):
    env = WindowEnv()
    model = WindowPPO(WindowPolicy,env,device='cpu',seed=0,learning_rate=3e-4,
        n_steps=n_steps,batch_size=128,n_epochs=n_epochs,gamma=.99,gae_lambda=.95,
        clip_range=.2,ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,
        rollout_buffer_class=PreciseBuffer,policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    model.policy.mlp_extractor.predictor.load_state_dict(predictor.encoder.state_dict())
    with torch.no_grad():
        mean = env.physical.activation.copy()
        model.policy.action_net.bias.copy_(torch.tensor(np.log(np.expm1(np.r_[10*mean,10*(1-mean)]-.05)),dtype=torch.float32))
    model.predictor_identity = identity
    model.initialization = dict(mean=mean.tolist(),base_concentration=10.,seed=0)
    model.freeze_reward(); model.bind(env)
    return model,env


def evaluate(model, *, deterministic=True, seeds=(0,)):
    outer = random.getstate(),np.random.get_state(),torch.get_rng_state()
    env = WindowEnv(); model.bind(env)
    cases=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            obs,_=env.reset(); rows=[]; accelerations=[]; failed=False
            while not env.done:
                action,_=model.predict(obs,deterministic=deterministic)
                obs,reward,terminated,truncated,info=env.step(action)
                failed |= info['physical_failure']
                if info['interval_dt_s']>=DT-1e-9:
                    accelerations.append(info['acceleration_m_s2'])
                rows.append([env.physical.time,env.physical.position,env.physical.velocity,
                             info['acceleration_m_s2'],*action,reward])
            metric=window_metrics(accelerations)
            metric['success'] &= not failed
            cases.append(dict(seed=seed,failed=failed,**metric,samples=rows))
    finally:
        random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    valid=[c['m'] for c in cases if c['m'] is not None]
    return dict(mean_m=float(np.mean(valid)) if len(valid)==len(cases) else None,
        mean_coverage=float(np.mean([c['coverage'] for c in cases])),
        failures=sum(c['failed'] for c in cases),successes=sum(c['success'] for c in cases),total=len(cases),cases=cases)


def contract(env,identity):
    result=native.contract(native.AccelerationEnv('direct'),identity)
    result.update(schema=SCHEMA,training_protocol=PROTOCOL,physical=env.physical.contract(),
        observation_order='state12; acceleration_history15/.1; validity15; reference101/.1',
        reference_a25_sha256=hashlib.sha256(reference().tobytes()).hexdigest(),
        bootstrap_sha256=sha256(BOOTSTRAP),reward='valid15: min(20,2 softplus(D/20)); otherwise0; failure-10',
        reward_kind='discriminator',phase_semantics='none; ordered causal acceleration windows only',
        contexts=dict(position_m=0.,velocity_m_s=0.),episode_seconds=1.2,
        evaluation='symmetric nearest-window cost relative to zero; reference window coverage; no q/v goals',
        termination='physical failure terminal;1.2s administrative time limit bootstrap; never reference phase')
    for path in (Path(__file__),Path(__file__).parents[2]/'scripts/train_acceleration_window.py'):
        result['source_hashes'][path.name]=sha256(path)
    return result


def save(model,env,path):
    path=Path(path);vec=model.get_env();wrapper=vec.envs[0]
    model.window_contract=contract(env,model.predictor_identity)
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(wrapper.rewards),seeds=vec._seeds,options=vec._options)
    temporary=path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    meta=dict(contract=model.window_contract,trained_steps=model.num_timesteps,
        checkpoint_sha256=sha256(temporary),policy_sha256=parameter_hash(model.policy),
        discriminator_sha256=parameter_hash(model.discriminator),
        reward_discriminator_sha256=parameter_hash(model.reward_discriminator),
        reward_encoder_sha256=parameter_hash(model.reward_encoder))
    temp_sidecar=Path(str(temporary)+'.metadata.json')
    write_json(temp_sidecar,meta)
    os.replace(temporary,path);os.replace(temp_sidecar,Path(str(path)+'.metadata.json'))


def load(path, *, resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract']['schema']!=SCHEMA or sha256(path)!=meta['checkpoint_sha256']:
        raise ValueError('Window checkpoint schema/hash mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=WindowEnv();expected=json.loads(json.dumps(contract(env,meta['contract']['predictor_identity'])))
    if expected!=meta['contract']:
        raise ValueError('Window physical/source/observation contract mismatch')
    model=WindowPPO.load(path,env=env,device='cpu',force_reset=False)
    for name in ('policy','discriminator','reward_discriminator','reward_encoder'):
        if parameter_hash(getattr(model,name))!=meta[name+'_sha256']:
            raise ValueError('Window network identity mismatch')
    if model.num_timesteps!=meta['trained_steps'] or json.loads(json.dumps(model.window_contract))!=expected:
        raise ValueError('Window counters/contract mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
