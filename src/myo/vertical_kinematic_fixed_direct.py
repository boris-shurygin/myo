"""One fixed motion code with direct time-aligned q/v rewards."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_kinematic_ready_d as baseline

old = baseline.old
ROOT, sha256, parameter_hash = baseline.ROOT, baseline.sha256, baseline.parameter_hash
ServoDataset, load_lower = baseline.ServoDataset, baseline.load_lower
Monitor, configure_phase = baseline.Monitor, baseline.configure_phase
WarmupFailure, DiscriminatorFailure = baseline.WarmupFailure, baseline.DiscriminatorFailure
RewardGateFailure = baseline.RewardGateFailure
REFERENCE, CAP = baseline.REFERENCE, baseline.CAP
TARGET_CENTER, TARGET_SCALE = baseline.TARGET_CENTER, baseline.TARGET_SCALE
reference_data, cycle_metrics = baseline.reference_data, baseline.cycle_metrics
D_PARENT, E_PARENT, QA_DATA = baseline.D_PARENT, baseline.E_PARENT, baseline.QA_DATA
ORACLE_DATA, INHERITED_D, HOLD_NAMES = baseline.ORACLE_DATA, baseline.INHERITED_D, baseline.HOLD_NAMES
far_histories, objective = baseline.far_histories, baseline.objective
SCHEMA = 'myo.kinematic_fixed_direct.v1.0'
PROTOCOL = ROOT/'docs/fixed-code-direct-protocol.md'
EVAL_STEPS, CYCLE_BEGIN = old.EVAL_STEPS, old.CYCLE_BEGIN
previous = old.previous
REWARD = dict(q_scale_m=.005, v_scale_m_s=.05, cost_clip=25., failure_penalty=10.)


class SkillEnv(old.SkillEnv):
    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        goal = self.cycle_pairs[(self.frame-CYCLE_BEGIN) % len(self.cycle_pairs)].astype(np.float64)
        cost = float(.5*((info['q_m']-goal[0])/REWARD['q_scale_m'])**2
                     +.5*((info['v_m_s']-goal[1])/REWARD['v_scale_m_s'])**2)
        # The unscored prefix remains outside PPO, GAE and D replay.
        motor = (0. if self.steps <= old.BURNIN_STEPS else
                 1-min(cost, REWARD['cost_clip'])-REWARD['failure_penalty']*info['physical_failure'])
        info.update(q_ref_m=float(goal[0]), v_ref_m_s=float(goal[1]),
                    tracking_reward_cost=cost, tracking_reward=float(motor))
        return obs, float(motor), terminated, truncated, info


class SkillPPO(baseline.SkillPPO):
    """The same PPO, frozen encoder and observer-D fitting as KRD01."""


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
    result = baseline.contract(dataset, identity, reference)
    result.update(schema=SCHEMA, study='KS-FIXED-DIRECT-01', version='1.0',
        motor_reward=dict(source='direct time-aligned C50', **REWARD,
                          target='cycle[(post_step_frame-140)%140]'),
        observer_discriminator=True)
    for path in (Path(__file__), ROOT/'scripts/train_kinematic_fixed_direct.py', PROTOCOL):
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
        raise ValueError('Fixed-direct checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.skill_contract != expected or model.num_timesteps != meta['steps']
            or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or parameter_hash(model.policy.mlp_extractor.encoder) != model.frozen_encoder_sha):
        raise ValueError('Fixed-direct checkpoint identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.bind(env); model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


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
