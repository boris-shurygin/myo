"""Frozen reward, GAE and local-update diagnosis of the completed ACC-WIN03."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from myo.vertical_calm_value import critic_parameter
from scripts.audit_acceleration_window_bootstrap import Recorder, actor_hash, comparison, gae64, values
from scripts.audit_acceleration_window_continuous import actor_gradient

PARENT = Path('runs/acceleration_window/ACC-WIN03')
PROTOCOL = Path('docs/acceleration-window-amp-debug.md')
GAINS = (0., .25, .5, .75, .9, .95, 1., 1.05, 1.1, 1.25, 1.5, 2.)
FORK_INDICES = tuple(range(64, 961, 128))
HORIZON = 40


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def describe(x):
    x = np.asarray(x, float)
    return dict(count=x.size, mean=float(x.mean()), std=float(x.std()),
                minimum=float(x.min()), maximum=float(x.max()))


def cost(histories):
    target = e.windows(e.reference()) / e.ACC_SCALE
    scale = np.mean((e.reference() / e.ACC_SCALE)**2)
    return np.mean((np.asarray(histories)[:, None] - target[None])**2, axis=-1).min(1) / scale


def ranking(errors, scores):
    errors, scores = np.asarray(errors), np.asarray(scores)
    pairs = [(i, j) for i in range(len(errors)) for j in range(i)
             if abs(errors[i] - errors[j]) > 1e-10]
    products = np.array([(errors[i] - errors[j]) * (scores[i] - scores[j]) for i, j in pairs])
    return dict(pairs=len(pairs), correct=int(np.sum(products < 0)),
                inverted=int(np.sum(products > 0)), tied=int(np.sum(products == 0)),
                accuracy_with_half_ties=float(np.mean((products < 0) + .5*(products == 0))) if len(pairs) else None)


@torch.no_grad()
def scores(model, histories):
    ref = torch.tensor(e.native.skills()[0].features()[None])
    code = model.reward_encoder(ref)
    return model.reward_discriminator(torch.tensor(np.asarray(histories), dtype=torch.float32),
                                      code.expand(len(histories), -1)).numpy()


def network_hashes(model):
    return [e.parameter_hash(net) for net in
            (model.policy, model.discriminator, model.reward_discriminator, model.reward_encoder)]


def execute(commands):
    env = e.WindowEnv()
    env.reward_evaluator = lambda history: 0.
    env.reset()
    acceleration, velocity, states = [], [], []
    for action in commands:
        _, _, terminated, truncated, info = env.step(action)
        assert not terminated and not truncated
        acceleration.append(info['acceleration_m_s2'])
        velocity.append(env.physical.velocity)
        states.append(env.physical.state().tolist())
    return dict(acceleration=acceleration, velocity=velocity, states=states)


def physical_controls(out):
    native = e.native.witness()
    base = native['baseline']
    tape = np.tile(base, (60, 1))
    tape[:len(native['commands'])] = native['commands']
    controls = []
    for gain in GAINS:
        command = base + gain*(tape-base)
        row = dict(name=f'gain_{gain:g}', family='gain', gain=gain, commands=command.tolist(),
                   **execute(command))
        if gain == 1:
            np.testing.assert_allclose(row['velocity'][:30], native['velocities'][1:], rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.array(row['acceleration'])[5:30], e.reference(), rtol=0, atol=1e-9)
        controls.append(row)
    error = 0.
    for archived in json.loads(e.BOOTSTRAP.read_text()):
        command = np.array([sample['command'] for sample in archived['samples']])
        row = dict(name=archived['name'], family='archive', commands=command.tolist(), **execute(command))
        difference = float(np.max(abs(np.array(row['velocity'])-np.array(archived['velocities_m_s'][1:]))))
        error = max(error, difference)
        assert difference < 1e-9
        controls.append(row)
    write(out/'physical_controls.json', controls)
    return controls, error


def discriminator_panel(out):
    controls, replay_error = physical_controls(out)
    panels = {}
    for label, filename in (
        ('ready', 'ready.zip'), ('discovery_end', 'discovery_end.zip'), ('best', 'best.zip'),
        ('consolidation_end', 'consolidation_end.zip'), ('acquisition_end', 'acquisition_end.zip'),
        ('refinement_end', 'refinement_end.zip'), ('last', 'last.zip'),
    ):
        model, _, meta = e.load(PARENT/filename)
        original = network_hashes(model)
        real = e.windows(e.reference())/e.ACC_SCALE
        real_score = scores(model, real)
        rows = []
        for control in controls:
            a = np.array(control['acceleration'])
            h = e.windows(a/e.ACC_SCALE)
            score = scores(model, h)
            reward = e.amp_reward(torch.tensor(score)).numpy()
            aligned = e.windows(a[5:30]/e.ACC_SCALE)
            aligned_score = scores(model, aligned)
            aligned_reward = e.amp_reward(torch.tensor(aligned_score)).numpy()
            rows.append(dict(name=control['name'], family=control['family'], gain=control.get('gain'),
                physical_m=e.window_metrics(a)['m'], nearest_cost=describe(cost(h)),
                score=describe(score), reward=describe(reward), zero_fraction=float(np.mean(reward == 0)),
                aligned_error=describe(cost(aligned)), aligned_score=describe(aligned_score),
                aligned_reward=describe(aligned_reward), aligned_zero_fraction=float(np.mean(aligned_reward == 0)),
                aligned_scores=aligned_score.tolist(), aligned_rewards=aligned_reward.tolist()))
        gains = [r for r in rows if r['family'] == 'gain']
        errors = [r['aligned_error']['mean'] for r in gains]
        panels[label] = dict(parent_steps=meta['trained_steps'], reference_score=describe(real_score),
            reference_reward=describe(e.amp_reward(torch.tensor(real_score)).numpy()), controls=rows,
            gain_rank_raw=ranking(errors, [r['aligned_score']['mean'] for r in gains]),
            gain_rank_amp=ranking(errors, [r['aligned_reward']['mean'] for r in gains]))
        assert network_hashes(model) == original
        write(out/'discriminator.json', panels)
        print('D_PANEL', label, panels[label]['gain_rank_raw'], panels[label]['gain_rank_amp'], flush=True)
        model.get_env().close()
    return dict(physical_replay_velocity_max_error=replay_error, panels=panels)


class PhysicalRecorder(Recorder):
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.snapshots = {}
        self.histories = []
        self.accelerations = []

    def _on_step(self):
        super()._on_step()
        info = self.locals['infos'][0]
        self.histories.append(info['amp_history'].copy())
        self.accelerations.append(info['acceleration_m_s2'])
        if len(self.rows) in FORK_INDICES:
            # After command i-1, this is the state before command i.
            self.snapshots[len(self.rows)] = self.env.snapshot()
        return True


def discounted(rewards, dones, gamma):
    result = np.empty(len(rewards))
    carry = 0.
    for i in reversed(range(len(rewards))):
        carry = rewards[i] + gamma*(not dones[i])*carry
        result[i] = carry
    return result


def cosine(a, b):
    return float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.std() == 0 or b.std() == 0:
        return dict(centered_sign_disagreement=float(np.mean(np.sign(a-a.mean()) != np.sign(b-b.mean()))),
            centered_correlation=None, rms_difference=float(np.sqrt(np.mean((a-b)**2))),
            relative_rms_difference=float(np.sqrt(np.mean((a-b)**2))/(a.std()+1e-30)))
    return comparison(a, b)


def gradient_components(model, data):
    # Match the native normalization change, then restore the frozen collector.
    saved = copy.deepcopy(model.policy.state_dict()), copy.deepcopy(model.policy.optimizer.state_dict())
    model.policy.value_net.update(data['native_returns'], model.policy)
    obs = torch.tensor(data['observations'][:128, 0])
    actions = torch.tensor(data['actions'][:128, 0])
    value, logp, entropy = model.policy.evaluate_actions(obs, actions)
    advantage = torch.tensor(data['native_advantages'][:128])
    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
    actor = -(advantage*(logp-torch.tensor(data['log_probs'][:128, 0])).exp()).mean()
    critic = model.vf_coef*(value.flatten()-torch.tensor(data['native_returns'][:128])).square().mean()/float(model.policy.value_net.scale)**2
    exploration = -model.ent_coef*entropy.mean()
    groups = [(name, p) for name, p in model.policy.named_parameters() if p.requires_grad]
    result = {}
    for name, loss in (('actor', actor), ('critic', critic), ('entropy', exploration)):
        grads = torch.autograd.grad(loss, [p for _, p in groups], retain_graph=True, allow_unused=True)
        result[name] = dict(loss=float(loss.detach()))
        for group, test in (('actor', lambda n: not critic_parameter(n)), ('critic', critic_parameter)):
            norm = sum(float(g.detach().square().sum()) for (n, _), g in zip(groups, grads) if g is not None and test(n))
            result[name][group+'_gradient_norm'] = float(np.sqrt(norm))
    result['value_scale_after_native_normalization'] = float(model.policy.value_net.scale)
    model.policy.load_state_dict(saved[0])
    model.policy.optimizer.load_state_dict(saved[1])
    return result


def collect(path, out):
    model, env, meta = e.load(path, resume=True)
    before = network_hashes(model)
    np.testing.assert_array_equal(model._last_obs[0], env.observation())
    recorder = PhysicalRecorder(env)
    _, callback = model._setup_learn(1024, callback=recorder, reset_num_timesteps=False)
    callback.on_training_start({}, {})
    assert model.collect_rollouts(model.get_env(), callback, model.rollout_buffer, 1024)
    callback.on_training_end()
    buffer = model.rollout_buffer
    raw = np.array([r['raw_reward'] for r in recorder.rows])
    dones = np.array([r['done'] for r in recorder.rows])
    assert not dones.any() and not any(r['timeout'] for r in recorder.rows)
    next_obs = np.stack([r['next_obs'] for r in recorder.rows])
    v = np.array([r['value'] for r in recorder.rows])
    next_v = np.r_[v[1:], values(model, next_obs[-1:])[0]]
    replica = copy.deepcopy(buffer)
    replica.compute_returns_and_advantage(torch.tensor(next_v[-1:]), dones[-1:])
    np.testing.assert_array_equal(replica.advantages, buffer.advantages)
    np.testing.assert_array_equal(raw.astype(np.float32), buffer.rewards[:, 0])
    h = np.array(recorder.histories)
    d_score = scores(model, h)
    reward_replica = e.amp_reward(torch.tensor(d_score)).numpy()
    np.testing.assert_allclose(raw, reward_replica, rtol=0, atol=5e-7)
    native = gae64(raw, v, next_v, dones)
    residual = gae64(raw-raw.mean(), np.zeros(1024), np.zeros(1024), dones)
    value_component = native-residual
    data = dict(observations=buffer.observations.copy(), actions=buffer.actions.copy(),
        episode_starts=buffer.episode_starts.copy(), log_probs=buffer.log_probs.copy(),
        raw_rewards=raw, dones=dones, next_obs=next_obs, raw_values=v, next_values=next_v,
        native_advantages=buffer.advantages[:, 0].copy(), native_returns=buffer.returns[:, 0].copy(),
        histories=h, scores=d_score, reward_residual_gae=residual,
        accelerations=np.array(recorder.accelerations))
    all_rewards, all_dones, all_cost = list(raw), list(dones), list(-cost(h))
    obs = env.observation()
    for _ in range(2048):
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, terminated, truncated, info = env.step(action)
        assert not truncated and not terminated
        all_rewards.append(reward)
        all_dones.append(terminated)
        all_cost.append(-cost(info['amp_history'][None])[0])
    mc = discounted(all_rewards, all_dones, model.gamma)[:1024]
    physical_mc = discounted(all_cost, all_dones, model.gamma)[:1024]
    data.update(mc_targets=mc, physical_mc=physical_mc)
    np.savez_compressed(out/'rollout.npz', **data)
    torch.save(recorder.snapshots, out/'physical_snapshots.pt')
    vectors = dict(native=actor_gradient(model, data, data['native_advantages']),
        residual=actor_gradient(model, data, residual), mc_constant=actor_gradient(model, data, mc),
        mc_value=actor_gradient(model, data, mc-v), physical_mc=actor_gradient(model, data, physical_mc))
    components = gradient_components(model, data)
    result = dict(parent_steps=meta['trained_steps'], commands=3072, motor_updates=0, d_updates=0,
        failures=0, timeouts=0, sb3_gae_exact=True, gae32_vs64=compare(native, data['native_advantages']),
        reward=describe(raw), score=describe(d_score), zero_fraction=float(np.mean(raw == 0)),
        actual_reward_replay_max_error=float(np.max(abs(raw-reward_replica))),
        value=dict(**describe(v), mc_mean=float(mc.mean()), mc_rmse=float(np.sqrt(np.mean((v-mc)**2))),
            missing_tail_lower=-1000*model.gamma**2049, missing_tail_upper=100*model.gamma**2049,
            value_scale=float(model.policy.value_net.scale)),
        gae=dict(native_std=float(native.std()), reward_residual_std=float(residual.std()),
            value_component_std=float(value_component.std()), native_vs_residual=compare(native, residual),
            native_vs_mc_value=compare(native, mc-v), native_vs_mc_constant=compare(native, mc)),
        actor_gradients=dict(norm={k:float(np.linalg.norm(g)) for k, g in vectors.items()},
            cosine={a+'_vs_'+b:cosine(vectors[a], vectors[b]) for a, b in
                    (('native','residual'), ('native','mc_constant'), ('native','mc_value'),
                     ('mc_constant','physical_mc'), ('native','physical_mc'))}),
        first128_gradient_components=components)
    assert before == network_hashes(model)
    write(out/'dataflow.json', result)
    model.get_env().close()
    return result, data, recorder.snapshots


def calibration(out):
    model, env, _ = e.load(PARENT/'last.zip', resume=True)
    before = network_hashes(model)
    saved = env.snapshot()
    obs0 = env.observation()
    prediction = float(values(model, obs0[None])[0])
    rows = []
    for seed in range(9101, 9105):
        torch.manual_seed(seed)
        env.restore(saved)
        obs, total, failed, count = obs0.copy(), 0., False, 0
        for i in range(2048):
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, _ = env.step(action)
            assert not truncated
            total += model.gamma**i*reward
            count += 1
            if terminated:
                failed = True
                break
        rows.append(dict(seed=seed, discounted_return=total, commands=count, failed=failed,
            tail_lower=0. if failed else -1000*model.gamma**count,
            tail_upper=0. if failed else 100*model.gamma**count))
    result = dict(raw_value=prediction, observed=describe([r['discounted_return'] for r in rows]), cases=rows)
    assert before == network_hashes(model)
    write(out/'calibration.json', result)
    model.get_env().close()
    return result


def make_buffer(model, data):
    buffer = copy.deepcopy(model.rollout_buffer)
    buffer.reset()
    for key in ('observations', 'actions', 'episode_starts', 'log_probs'):
        setattr(buffer, key, data[key].copy())
    for target, source in (('values', 'raw_values'), ('advantages', 'native_advantages'), ('returns', 'native_returns')):
        setattr(buffer, target, np.asarray(data[source], np.float32)[:, None].copy())
    buffer.rewards = data['raw_rewards'].astype(np.float32)[:, None].copy()
    buffer.full = True
    buffer.pos = buffer.buffer_size
    np.testing.assert_array_equal(buffer.advantages[:, 0], data['native_advantages'])
    assert buffer.advantages.std() > 0., 'Offline PPO must restore actual advantages'
    return buffer


def physical_forks(model, env, data, snapshots):
    observations, actions, rows = [], [], []
    with torch.no_grad():
        sigma = model.policy.get_distribution(torch.tensor(data['observations'][:, 0])).distribution.stddev.numpy()
    for index in FORK_INDICES:
        original = data['actions'][index, 0]
        candidates = [original.copy()]
        names = ['sampled']
        for muscle in range(2):
            for direction in (-1, 1):
                action = original.copy()
                action[muscle] += direction*sigma[index, muscle]
                candidates.append(np.clip(action, 1e-10, 1-1e-10))
                names.append(f'muscle{muscle}_{direction:+d}sigma')
        for name, action in zip(names, candidates):
            env.restore(snapshots[index])
            np.testing.assert_array_equal(env.observation(), data['observations'][index, 0])
            rewards, errors, acceleration = [], [], []
            for step in range(HORIZON):
                command = action if step == 0 else data['actions'][index+step, 0]
                _, reward, terminated, truncated, info = env.step(command)
                assert not terminated and not truncated
                rewards.append(reward)
                errors.append(cost(info['amp_history'][None])[0])
                acceleration.append(info['acceleration_m_s2'])
            weight = model.gamma**np.arange(HORIZON)
            rows.append(dict(index=index, variant=name, command=action.tolist(),
                discounted_reward=float(np.dot(weight, rewards)),
                discounted_physical_cost=float(np.dot(weight, errors)),
                accelerations=acceleration))
            observations.append(data['observations'][index, 0])
            actions.append(action)
        base = np.array(rows[-5]['accelerations'])
        for row in rows[-4:]:
            changes = np.flatnonzero(abs(np.array(row['accelerations'])-base) > 1e-10)
            row['first_effect_interval_ms'] = (
                [int(changes[0])*20, (int(changes[0])+1)*20] if len(changes) else None)
    return rows, np.array(observations), np.array(actions)


def local_update(path, data, snapshots, out):
    model, env, _ = e.load(path, resume=True)
    frozen = network_hashes(model)[1:]
    rows, obs, candidates = physical_forks(model, env, data, snapshots)
    with torch.no_grad():
        before_logp = model.policy.evaluate_actions(torch.tensor(obs), torch.tensor(candidates))[1].numpy()
    old_weights = {name:p.detach().clone() for name, p in model.policy.named_parameters() if p.requires_grad}
    old_actor = actor_hash(model)
    model._setup_learn(1024, reset_num_timesteps=False)
    model.rollout_buffer = make_buffer(model, data)
    model.collection_audit = dict(offline=True)
    np.random.seed(16000)
    model.train()
    with torch.no_grad():
        after_logp = model.policy.evaluate_actions(torch.tensor(obs), torch.tensor(candidates))[1].numpy()
    delta = {}
    for label, test in (('actor', lambda n:not critic_parameter(n)), ('critic', critic_parameter)):
        delta[label] = float(np.sqrt(sum(float((p.detach()-old_weights[name]).square().sum())
            for name, p in model.policy.named_parameters() if name in old_weights and test(name))))
    for row, before, after in zip(rows, before_logp, after_logp):
        row.update(log_prob_before=float(before), log_prob_after=float(after), log_prob_delta=float(after-before))
    per_state = []
    for index in FORK_INDICES:
        cases = [r for r in rows if r['index'] == index]
        physical_error = [r['discounted_physical_cost'] for r in cases]
        per_state.append(dict(index=index,
            reward_rank=ranking(physical_error, [r['discounted_reward'] for r in cases]),
            update_vs_physical=ranking(physical_error, [r['log_prob_delta'] for r in cases]),
            update_vs_reward=ranking([-r['discounted_reward'] for r in cases], [r['log_prob_delta'] for r in cases])))
    result = dict(learning_rate=float(model.learning_rate), concentration=model.concentration,
        native_audit=model.last_audit, parameter_delta_l2=delta,
        actor_hash_changed=old_actor != actor_hash(model), frozen_reward_unchanged=frozen == network_hashes(model)[1:],
        first_effect_intervals_ms=[r['first_effect_interval_ms'] for r in rows if r['variant'] != 'sampled'],
        per_state=per_state, branches=rows)
    assert result['frozen_reward_unchanged']
    write(out/'local_update.json', result)
    model.get_env().close()
    return result


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    source = output/'sources'
    source.mkdir()
    torch.set_num_threads(1)
    started = time.monotonic()
    originals = {}
    for filename in ('ready.zip', 'discovery_end.zip', 'best.zip', 'consolidation_end.zip',
                     'acquisition_end.zip', 'refinement_end.zip', 'last.zip'):
        for path in (PARENT/filename, Path(str(PARENT/filename)+'.metadata.json')):
            originals[str(path)] = e.sha256(path)
    manifest = dict(study='ACC-WIN03-DEBUG-01', version='1.0', base='PPO-MUSCLE-1.0',
        parent='ACC-WINDOW-03 v1.0', originals=originals, sources={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0), threads=1),
        environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
        plan=dict(gains=GAINS, collection_steps=1024, future_steps=2048, calibration_seeds=list(range(9101,9105)),
            fork_indices=FORK_INDICES, fork_commands=HORIZON, native_ppo_rounds=2, d_updates=0))
    for path in (Path(__file__), Path('scripts/audit_acceleration_window_bootstrap.py'),
                 Path('scripts/audit_acceleration_window_continuous.py'), PROTOCOL, Path('docs/training-protocol.md')):
        shutil.copy2(path, source/path.name)
        manifest['sources'][str(path)] = e.sha256(path)
    write(output/'protocol.json', manifest)
    result = dict(status='running', discriminator={}, transitions={}, local_update={})
    write(output/'summary.json', result)
    result['discriminator'] = discriminator_panel(output)
    write(output/'summary.json', result)
    for label, filename in (('best', 'best.zip'), ('last', 'last.zip')):
        directory = output/label
        directory.mkdir()
        metrics, data, snapshots = collect(PARENT/filename, directory)
        result['transitions'][label] = metrics
        print('DATAFLOW', label, metrics, flush=True)
        result['local_update'][label] = local_update(PARENT/filename, data, snapshots, directory)
        print('LOCAL_UPDATE', label, result['local_update'][label]['native_audit'], flush=True)
        write(output/'summary.json', result)
    result['calibration'] = calibration(output)
    assert all(e.sha256(Path(path)) == digest for path, digest in originals.items())
    assert all(e.sha256(Path(path)) == digest for path, digest in manifest['sources'].items())
    result.update(status='complete', elapsed_s=time.monotonic()-started,
                  original_checkpoints_and_sources_unchanged=True, d_updates=0)
    write(output/'summary.json', result)
    print('CALIBRATION', result['calibration'], flush=True)
    print('COMPLETE', result['elapsed_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
