"""Separate checkpoint selection, conditional reward, code use and native mechanics.

Read-only diagnostics. No optimizer step, changed plant, teacher torque or
future outcome in policy inputs. Local gradients are not a PPO training run.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_calm_lower_clips import evaluate_clips
from train_calm_staged import load as load_staged
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES, HISTORY_TIMES, SCALES, features
from myo.vertical_calm_quality import incompatible_pairs
from myo.vertical_calm_tempo import tempo_bank
from myo.vertical_calm_value import critic_parameter
from myo.vertical_motion_ppo import parameter_hash


ROOT = Path('runs/calm_staged_normalized_extended/seed0/controller')
CHECKPOINTS = dict(selected=ROOT/'best.zip', fast_end=ROOT/'fast_end_155648.zip',
                   wider=ROOT/'fast_probe_end_163840.zip', last=ROOT/'last.zip')
COLUMNS = ['time_s', 'position_m', 'velocity_m_s', 'excitation_upper', 'excitation_lower',
    'delivered_upper', 'delivered_lower', 'activation_upper', 'activation_lower',
    'applied_force_upper_N', 'applied_force_lower_N', 'sampled_force_upper_N',
    'sampled_force_lower_N', 'acceleration_m_s2', 'style_reward',
    'fiber_length_upper_m', 'fiber_length_lower_m']


def save_json(path, value):
    write_json(path, json.loads(json.dumps(value, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())))


def unchanged(model):
    return (parameter_hash(model.policy), parameter_hash(model.discriminator),
            copy.deepcopy(model.policy.optimizer.state_dict()), copy.deepcopy(model.disc_optimizer.state_dict()))


def assert_unchanged(model, before):
    assert before[:2] == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    torch.testing.assert_close(before[2], model.policy.optimizer.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(before[3], model.disc_optimizer.state_dict(), rtol=0, atol=0)


def reset(env, task, *, start=None, seed=151000):
    env.reset(seed=seed)
    env.motion = task
    env.physical.reset(task.start_m if start is None else start)
    env.previous = env.physical.excitation.copy()
    env.history[:] = np.array([env.physical.position, env.physical.velocity])/SCALES
    env.condition = features(task, CLIP_TIMES)
    env.next_switch = 100000
    env.done = False
    return env.observation()


@torch.no_grad()
def reward(model, histories, code):
    h = torch.as_tensor(histories, dtype=torch.float32)
    z = torch.as_tensor(code, dtype=torch.float32)
    if z.ndim == 1:
        z = z.expand(len(h), -1)
    return (2*F.softplus(model.discriminator(h, z))).clamp(max=20).numpy()


@torch.no_grad()
def code_action(model, state, code):
    ex = model.policy.mlp_extractor
    x = torch.as_tensor(state, dtype=torch.float32).reshape(1, -1)
    z = torch.as_tensor(code, dtype=torch.float32).reshape(1, -1)
    latent = ex.policy_net(torch.cat((ex.actor_private(torch.cat((x[:, :12], z), -1)),
                                     ex.predictor(x[:, :8])), -1))
    return model.policy._get_action_dist_from_latent(latent).mode().numpy()[0]


@torch.no_grad()
def discriminate(model, split):
    bank = tempo_bank(0, split)
    codes = model.policy.mlp_extractor.encoder(torch.tensor(bank['clips'])).numpy()
    result = []
    for normal, fast in ((3, 7), (5, 8)):
        ordinary, quick = bank['tasks'][normal], bank['tasks'][fast]
        hn, hf = bank['histories'][normal], bank['histories'][fast]
        # Uniform offset distribution used by the actual D positive sampler.
        offsets = np.arange(91)*.02
        dynamic_n = offsets < ordinary.duration_s-1e-9
        dynamic_f = offsets < quick.duration_s-1e-9
        rf = reward(model, hf, codes[fast]); rn = reward(model, hn, codes[fast])
        good = torch.tensor(hf); wrong = torch.tensor(bank['clips'][normal]).expand(len(hf), -1)
        negative = incompatible_pairs(good, wrong, model.reward_quality).numpy()
        # Equal progress, not equal time: distinguish pace rather than position.
        progress = np.linspace(.1, .9, 17)
        aligned_f = np.stack([features(quick, p*quick.duration_s-.18+HISTORY_TIMES) for p in progress])
        aligned_n = np.stack([features(ordinary, p*ordinary.duration_s-.18+HISTORY_TIMES) for p in progress])
        qf = reward(model, aligned_f, codes[fast]); qn = reward(model, aligned_n, codes[fast])
        at_end = np.tile(np.array([quick.end_m, 0.])/SCALES, 10)[None]
        at_start = np.tile(np.array([quick.start_m, 0.])/SCALES, 10)[None]
        # Direct reward formula must agree with the environment's evaluator.
        scalar_reward = model.style_reward(hf[0], bank['clips'][fast])
        # Batched and scalar float32 GEMMs use different accumulation orders.
        assert np.isclose(float(rf[0]), scalar_reward, rtol=2e-6, atol=2e-6)
        result.append(dict(direction='up' if normal == 3 else 'down',
            normal=asdict(ordinary), fast=asdict(quick),
            stationary_offset_fraction_normal=float((~dynamic_n).mean()),
            stationary_offset_fraction_fast=float((~dynamic_f).mean()),
            reward_fast_all=float(rf.mean()), reward_ordinary_under_fast_all=float(rn.mean()),
            reward_fast_dynamic=float(rf[dynamic_f].mean()),
            reward_ordinary_dynamic_under_fast=float(rn[dynamic_n].mean()),
            reward_endpoint=float(reward(model, at_end, codes[fast])[0]),
            reward_start_hold=float(reward(model, at_start, codes[fast])[0]),
            equal_progress_fast_reward=qf, equal_progress_ordinary_reward=qn,
            equal_progress_fast_wins=float((qf > qn).mean()),
            fast_windows_rejected_under_ordinary=float(negative.mean()),
            fast_dynamic_rejected_under_ordinary=float(negative[dynamic_f].mean()),
            fast_code_preferred_on_fast_dynamic=float((rf[dynamic_f] > reward(model, hf[dynamic_f], codes[normal])).mean()),
            cosine=float(np.dot(codes[normal], codes[fast])),
            scalar_batch_reward_delta=float(rf[0])-scalar_reward,
            code_l2=float(np.linalg.norm(codes[normal]-codes[fast]))))
    return dict(codes=codes, pairs=result)


def clip_metrics(task, a):
    sign = np.sign(task.end_m-task.start_m)
    reached = sign*(a[:, 1]-task.start_m) >= .9*abs(task.end_m-task.start_m)
    return dict(t90_s=float(a[reached, 0][0]) if reached.any() else None,
        peak_mm_s=float(np.max(sign*a[:, 2])*1000),
        overshoot_mm=float(max(0., np.max(sign*(a[:, 1]-task.end_m))))*1000,
        mean_reward=float(a[:, 5].mean()), dynamic_reward=float(a[a[:, 0] <= task.duration_s, 5].mean()))


def profiles(args):
    report, traces = {}, {}
    for name, path in CHECKPOINTS.items():
        started = time.monotonic()
        model, env, state = load_staged(path)
        model.policy.eval(); before = unchanged(model)
        item = dict(path=str(path), steps=model.num_timesteps, phase=state['phase'],
                    policy_sha256=before[0], discriminator_sha256=before[1])
        for split in ('train', 'validation'):
            bank = tempo_bank(0, split)
            result, native = evaluate_clips(model, split, bank=bank)
            item[split] = dict(passed=result['passed'], total=result['total'],
                common_passed=sum(c['phase_free_passed'] for c in result['cases'][:7]),
                fast_passed=sum(c['phase_free_passed'] for c in result['cases'][7:]),
                rmse_mm=result['mean_position_rmse_mm'], failures=result['failures'], tempo=[])
            for ordinary, fast in ((3, 7), (5, 8)):
                pair = dict(direction='up' if ordinary == 3 else 'down')
                for label, index in (('ordinary', ordinary), ('fast', fast)):
                    key = f'{split}_True_{index}_0'
                    pair[label] = clip_metrics(bank['tasks'][index], native[key])
                    traces[f'{name}_{key}'] = native[key]
                item[split]['tempo'].append(pair)
            item[split]['discriminator'] = discriminate(model, split)
        # Fixed-state code effects; no different history/queue between codes.
        effects = []
        bank = tempo_bank(0, 'train')
        codes = torch.tensor(item['train']['discriminator']['codes'])
        for start in (-.006, 0., .006):
            obs = reset(env, bank['tasks'][5], start=start)
            actions = [code_action(model, obs[:12], z) for z in codes]
            expected, _ = model.predict(obs, deterministic=True)
            np.testing.assert_allclose(actions[5], expected, rtol=1e-6, atol=1e-7)
            effects.append(dict(start_m=start, ordinary_down=actions[5], fast_down=actions[8],
                delta_fast_minus_ordinary=actions[8]-actions[5],
                ordinary_up=actions[3], fast_up=actions[7]))
        item['fixed_state_actions'] = effects
        assert_unchanged(model, before)
        item.update(weights_and_optimizers_unchanged=True, elapsed_s=time.monotonic()-started)
        report[name] = item
        save_json(args.output/'profiles.json', report)
        np.savez_compressed(args.output/'profiles.npz', **traces)
        print(name, model.num_timesteps, {s:(item[s]['passed'], item[s]['tempo']) for s in ('train', 'validation')}, flush=True)
        model.get_env().close()
    # Verify the selected model is exactly the entry to fast training.
    for label, path in (('fast_initial', ROOT/'fast_initial.zip'), ('acquire_end', ROOT/'acquire_end_122880.zip')):
        model, env, _ = load_staged(path)
        report[label] = dict(steps=model.num_timesteps, policy_sha256=parameter_hash(model.policy),
            discriminator_sha256=parameter_hash(model.discriminator),
            same_policy_as_selected=parameter_hash(model.policy)==report['selected']['policy_sha256'])
        model.get_env().close()
    save_json(args.output/'profiles.json', report)


@torch.no_grad()
def simulate(model, env, count, command=None):
    rows, histories = [], []
    for _ in range(count):
        if command is None:
            action, _ = model.predict(env.observation(), deterministic=True)
        else:
            action = command(env)
        _, _, failed, done, info = env.step(action)
        p = env.physical
        expected = (p.applied_forces[0]-p.applied_forces[1])/p.config.mass_kg-9.81
        assert np.isclose(p.data.qacc[0], expected, rtol=1e-9, atol=1e-9)
        rows.append([p.time, p.position, p.velocity, *action, *p.delivered, *p.activation,
                     *p.applied_forces, *p.forces(), p.data.qacc[0], info['style_reward'], *p.fiber_lengths()])
        histories.append(info['amp_history'])
        if failed or done:
            return np.asarray(rows), np.asarray(histories), bool(failed)
    return np.asarray(rows), np.asarray(histories), False


def native_metrics(rows, start, target):
    sign = np.sign(target-start)
    moving = abs(target-start) > 1e-8
    reached = sign*(rows[:, 1]-start) >= .9*abs(target-start)
    return dict(t90_s=float(rows[reached, 0][0]-rows[0, 0]+.02) if moving and reached.any() else None,
        peak_mm_s=float(np.max(sign*rows[:, 2])*1000) if moving else None,
        final_position_mm=float(rows[-1, 1]*1000),
        endpoint_error_mm=float(abs(rows[-1, 1]-target)*1000),
        overshoot_mm=float(max(0., np.max(sign*(rows[:, 1]-target))))*1000 if moving else None,
        mean_excitation=rows[:, 3:5].mean(0), mean_activation=rows[:, 7:9].mean(0),
        opposed_force_proxy_N=float(np.minimum(rows[:, 9], rows[:, 10]).mean()),
        mean_net_muscle_force_N=float((rows[:, 9]-rows[:, 10]).mean()),
        mean_reward=float(rows[:, 14].mean()), initial_force_upper_lower_N=rows[0, 9:11],
        first_200ms_force_N=rows[:10, 9:11].mean(0))


def teacher(task, gain):
    def command(env):
        p = env.physical; preview = .065
        q, v = task.reference(p.time+preview)
        _, left = task.reference(p.time+preview-.001)
        _, right = task.reference(p.time+preview+.001)
        feedforward = (right-left)/.002
        acceleration = feedforward+gain*(q-p.position-preview*p.velocity)+2*np.sqrt(gain)*(v-p.velocity)
        return p.command_for_force(p.config.mass_kg*(9.81+float(acceleration)), 5.)
    return command


def mechanisms(args):
    model, env, _ = load_staged(CHECKPOINTS['selected'])
    model.policy.eval(); before = unchanged(model)
    report, traces = dict(columns=COLUMNS, initial_states=[], teachers=[], physical_forks=[]), {}
    bank = tempo_bank(0, 'train')
    states = []
    for start in (-.008, -.004, 0., .004, .008):
        reset(env, bank['tasks'][1], start=start)
        states.append((f'equilibrium_{start:g}', env.snapshot()))
    for index in (3, 5):
        reset(env, bank['tasks'][index])
        simulate(model, env, 20)
        states.append((f'after400ms_code{index}', env.snapshot()))
    for name, snapshot in states:
        for index in (1, 5, 8):
            env.restore(snapshot); env.condition = bank['clips'][index].copy()
            start = env.physical.position
            rows, histories, failed = simulate(model, env, 50)
            item = dict(state=name, code=index, start_m=start, failed=failed,
                **native_metrics(rows, start, bank['tasks'][index].end_m),
                early={str(n):dict(displacement_mm=float((rows[n-1, 1]-start)*1000),
                                  velocity_mm_s=float(rows[n-1, 2]*1000)) for n in (5, 10, 20, 50) if len(rows)>=n})
            report['initial_states'].append(item); traces[f'{name}_code{index}'] = rows
    for split in ('train', 'validation'):
        tasks = tempo_bank(0, split)['tasks']
        for index in (7, 8):
            task = tasks[index]
            for gain in (100., 300., 600.):
                reset(env, task)
                rows, h, failed = simulate(model, env, 100, teacher(task, gain))
                report['teachers'].append(dict(split=split, code=index, gain=gain,
                    duration_s=task.duration_s, failed=failed, **native_metrics(rows, task.start_m, task.end_m)))
                traces[f'teacher_{split}_{index}_{gain:g}'] = rows
            reset(env, task)
            rows, h, failed = simulate(model, env, 100)
            report['teachers'].append(dict(split=split, code=index, gain=None,
                duration_s=task.duration_s, failed=failed, **native_metrics(rows, task.start_m, task.end_m)))
            traces[f'learned_{split}_{index}'] = rows
    # Same native equilibrium, full delay/activation/elastic state in each fork.
    reset(env, bank['tasks'][8]); snapshot = env.snapshot()
    for label, command in (('all_relaxed', [0., 0.]), ('max_lower', [0., 1.]),
                           ('max_upper', [1., 0.]), ('balanced', env.previous.copy())):
        env.restore(snapshot)
        rows, _, failed = simulate(model, env, 5, lambda e, a=np.asarray(command): a)
        report['physical_forks'].append(dict(command=label, excitation=command, failed=failed,
            position_100ms_mm=float(rows[-1, 1]*1000), velocity_100ms_mm_s=float(rows[-1, 2]*1000),
            activation_100ms=rows[-1, 7:9], force_100ms_N=rows[-1, 9:11]))
    assert_unchanged(model, before)
    report['weights_and_optimizers_unchanged'] = True
    save_json(args.output/'mechanisms.json', report)
    np.savez_compressed(args.output/'mechanisms.npz', **traces)
    model.get_env().close()
    print('mechanisms', len(report['initial_states']), len(report['teachers']), report['physical_forks'], flush=True)


def vector_gradient(loss, parameters):
    grads = torch.autograd.grad(loss, parameters, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten() for p, g in zip(parameters, grads, strict=True)])


def cosine(a, b):
    return float(torch.dot(a, b)/(a.norm()*b.norm()).clamp_min(1e-20))


def gradients(args):
    model, env, _ = load_staged(CHECKPOINTS['selected'])
    model.policy.eval(); before = unchanged(model)
    bank = tempo_bank(0, 'train')
    observations, actions, values, advantages, returns, labels, phases = [], [], [], [], [], [], []
    episodes = []
    torch.manual_seed(161000)
    for repetition in range(2):
        for index, task in enumerate(bank['tasks']):
            obs = reset(env, task, seed=161000+repetition*9+index)
            ox, ax, vx, rx = [], [], [], []
            failed = False
            for _ in range(100):
                with torch.no_grad():
                    action, value, _ = model.policy(torch.tensor(obs[None]))
                ox.append(obs.copy()); ax.append(action.numpy()[0]); vx.append(float(value.item()))
                obs, r, failed, done, _ = env.step(ax[-1]); rx.append(r)
                if done:break
            # SB3 timeout handling: bootstrap final V into reward, then terminal GAE.
            with torch.no_grad():
                bootstrap = 0. if failed else float(model.policy.predict_values(torch.tensor(obs[None])).item())
            effective = np.asarray(rx).copy(); effective[-1] += model.gamma*bootstrap
            gae = np.zeros(len(rx)); carry = 0.
            for t in reversed(range(len(rx))):
                next_value = vx[t+1] if t+1<len(rx) else 0.
                carry = effective[t]+model.gamma*next_value-vx[t]+model.gamma*model.gae_lambda*carry
                gae[t] = carry
            observations.extend(ox); actions.extend(ax); values.extend(vx)
            advantages.extend(gae); returns.extend(gae+vx)
            labels.extend([index]*len(rx)); phases.extend([t*.02 < task.duration_s for t in range(len(rx))])
            episodes.append(dict(code=index, repetition=repetition, failed=bool(failed),
                reward_mean=float(np.mean(rx)), first_value=vx[0],
                bootstrapped_return=float(np.dot(model.gamma**np.arange(len(rx)), rx)+model.gamma**len(rx)*bootstrap)))
    x = torch.tensor(np.asarray(observations)); a = torch.tensor(np.asarray(actions))
    advantage = torch.tensor(np.asarray(advantages), dtype=torch.float32)
    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
    label = np.asarray(labels); dynamic = np.asarray(phases)
    parameters = [p for n, p in model.policy.named_parameters() if p.requires_grad and not critic_parameter(n)]
    groups = dict(ordinary=label<7, fast=label>=7, ordinary_down=label==5, fast_down=label==8,
                  ordinary_down_moving=(label==5)&dynamic, fast_down_moving=(label==8)&dynamic)
    grads, metrics = {}, {}
    for name, mask in groups.items():
        _, lp, _ = model.policy.evaluate_actions(x[mask], a[mask])
        loss = -(advantage[mask]*lp).mean()
        grads[name] = vector_gradient(loss, parameters)
        metrics[name] = dict(samples=int(mask.sum()), gradient_norm=float(grads[name].norm()),
            mean_raw_gae=float(np.mean(np.asarray(advantages)[mask])),
            mean_normalized_gae=float(advantage[mask].mean()),
            mean_value=float(np.mean(np.asarray(values)[mask])), mean_target=float(np.mean(np.asarray(returns)[mask])))
    pairs = [('ordinary', 'fast'), ('ordinary_down', 'fast_down'), ('ordinary_down_moving', 'fast_down_moving')]
    result = dict(groups=metrics, cosines={f'{a}/{b}':cosine(grads[a], grads[b]) for a,b in pairs},
        episodes=episodes, transitions=len(x), failures=sum(e['failed'] for e in episodes),
        interpretation='fixed on-policy balanced18 episodes; global advantage normalization; score gradient at old policy; '
                       'not actual sequential clipped RMSprop updates, no D fit or optimizer step')
    history = json.loads((ROOT/'summary.json').read_text())['history']
    result['historical_phases'] = {}
    for phase in sorted({r['phase'] for r in history}):
        rows = [r for r in history if r['phase']==phase]
        drift = [r['ppo']['encoder_code_drift_mean'] for r in rows if 'encoder_code_drift_mean' in r['ppo']]
        result['historical_phases'][phase] = dict(rollouts=len(rows),
            median_encoder_drift=float(np.median(drift)) if drift else None,
            mean_encoder_drift=float(np.mean(drift)) if drift else None,
            min_pre_d_ranking=min(r['ppo'].get('quality_after_ppo_before_d', {}).get('ranking_accuracy', 1.) for r in rows))
    assert_unchanged(model, before); result['weights_and_optimizers_unchanged'] = True
    save_json(args.output/'gradients.json', result)
    np.savez_compressed(args.output/'gradient_rollout.npz', observations=x.numpy(), actions=a.numpy(),
        values=values, advantages=advantages, returns=returns, labels=labels, dynamic=phases)
    model.get_env().close()
    print('gradients', result['cosines'], metrics, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('profiles', 'mechanisms', 'gradients'))
    p.add_argument('--output', type=Path, default=Path('runs/calm_fast_hypotheses'))
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    globals()[args.phase](args)
    save_json(args.output/f'{args.phase}_run.json', dict(elapsed_s=time.monotonic()-started,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), optimizer_updates=0))


if __name__ == '__main__':
    main()
