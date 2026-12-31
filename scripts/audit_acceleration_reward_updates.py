"""Matched on-policy reward/gradient/actual-update audit, ACC-REWARD-UPDATE-01."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_least_squares as parent
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import beta64, parameter_hash
from scripts.audit_acceleration_transitions import Trace, corr, group

SCHEMA = 'myo.acceleration_reward_update_diagnostic.v1'
PROTOCOL = dict(study='ACC-REWARD-UPDATE-01', version='1.0', base='PPO-MUSCLE-1.0',
    blocks=[0, 1, 2, 3], parents=['best', 'last'], rollout=1024, epochs=10,
    batch=128, gamma=.99, entropy=.001, clip=.2, max_grad_norm=.5, kl_limit=.03,
    evaluation_seeds=list(range(801, 817)), permutation_seed=30000, shuffle_seed=19000,
    arms=['d_mc', 'physical_mc', 'shuffled_mc', 'native_ppo'], discriminator_updates=0,
    reward='frozen D/E min(20,2*softplus(D/20)); physical control -valid window MSE; failure -10',
    estimator='finite MC; leave-one-episode-out baseline at same episode step',
    stop='diagnostic_budget_complete', likelihood='original float32 Beta, unchanged')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32)


class FrozenReward:
    def __init__(self, model):
        self.encoder = copy.deepcopy(model.policy.mlp_extractor.encoder).eval().requires_grad_(False)
        self.discriminator = copy.deepcopy(model.discriminator).eval().requires_grad_(False)
        self.identity = dict(encoder=parameter_hash(self.encoder),
                             discriminator=parameter_hash(self.discriminator))

    @torch.no_grad()
    def __call__(self, history, reference):
        z = self.encoder(tensor(np.asarray(reference)[None]))
        d = self.discriminator(tensor(np.asarray(history)[None]), z)
        return float((2*F.softplus(d/20)).clamp(max=20)[0])

    def install(self, model, env):
        model.style_reward = self
        model.bind(env)


class PhysicalTrace(Trace):
    def _on_step(self):
        result = super()._on_step()
        info = self.locals['infos'][0]
        self.rows[-1].update(physical_failure=info['physical_failure'],
            interval_dt_s=info['interval_dt_s'])
        return result


def physical_rewards(rows):
    h = tensor([r['history'] for r in rows])
    refs = tensor(np.repeat(parent.native.skills()[0].features()[None], len(h), axis=0))
    target = parent.native.expected_history(h, refs)
    valid = h[:, 9:] > 0
    error = (((h[:, :3]-target[:, :3]).square()*valid).sum(-1)/valid.sum(-1)).numpy()
    scored = np.array([r['scored'] for r in rows])
    failed = np.array([r['physical_failure'] for r in rows])
    return -error*scored-10.*failed, failed


def mc_panel(rewards, dones, gamma=.99):
    """Exclude a trailing partial episode; never carry credit across a reset."""
    rewards, dones = np.asarray(rewards, float), np.asarray(dones, bool)
    returns = np.full(len(rewards), np.nan)
    phases = np.full(len(rewards), -1, int)
    episodes = np.full(len(rewards), -1, int)
    start = 0
    for episode, end in enumerate(np.flatnonzero(dones)):
        running = 0.
        for i in range(end, start-1, -1):
            running = rewards[i]+gamma*running
            returns[i] = running
        phases[start:end+1] = np.arange(end+1-start)
        episodes[start:end+1] = episode
        start = end+1
    advantages = np.full(len(rewards), np.nan)
    for phase in np.unique(phases[phases >= 0]):
        indices = np.flatnonzero(phases == phase)
        if len(indices) >= 2:
            # Other episodes only: no own action leaks into its baseline.
            advantages[indices] = returns[indices]-(returns[indices].sum()-returns[indices])/(len(indices)-1)
    return dict(returns=returns, advantages=advantages, phases=phases, episodes=episodes)


def shuffle_advantages(advantages, phases, mask, block):
    result = advantages.copy()
    rng = np.random.default_rng(PROTOCOL['shuffle_seed']+block)
    for phase in np.unique(phases[mask]):
        indices = np.flatnonzero(mask & (phases == phase))
        result[indices] = advantages[rng.permutation(indices)]
    return result


def normalized(values):
    # Same unbiased std as the production minibatch PPO normalization.
    return (values-values.mean())/(values.std()+1e-8)


def actor_gradient(model, observations, actions, advantages):
    distribution = model.policy.get_distribution(tensor(observations))
    logp = distribution.log_prob(tensor(actions))
    loss = -(normalized(tensor(advantages))*logp).mean()
    named = [(n, p) for n, p in model.policy.named_parameters()
             if p.requires_grad and group(n) in ('actor', 'encoder')]
    gradient = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten().double()
                      for (_, p), g in zip(named, gradient)]).numpy()


def cosine(a, b):
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denominator) if denominator > 1e-30 else None


def signal_summary(a, b):
    a, b = np.asarray(a), np.asarray(b)
    weight = abs(a*b)
    return dict(correlation=corr(a, b), sign_agreement=float(np.mean(a*b > 0)),
        product_weighted_sign_agreement=float(weight[a*b > 0].sum()/max(weight.sum(), 1e-30)),
        dot=float(a@b), std=[float(a.std()), float(b.std())])


def matched_update(model, data, advantage, mask, block):
    """Diagnostic actor-only PPO: keep source trainer, critic and D untouched."""
    obs = tensor(data['observations'][mask, 0]); actions = tensor(data['actions'][mask, 0])
    advantage = tensor(advantage[mask]); logp_old = tensor(data['log_probs'][mask, 0])
    old = beta64(model.policy.get_distribution(obs).distribution)
    model.policy.set_training_mode(True)
    rng = np.random.RandomState(PROTOCOL['permutation_seed']+block)
    accepted, rejected, kls = 0, [], []
    for epoch in range(PROTOCOL['epochs']):
        indices = rng.permutation(len(obs))
        proceed = True
        for start in range(0, len(obs), PROTOCOL['batch']):
            index = indices[start:start+PROTOCOL['batch']]
            distribution = model.policy.get_distribution(obs[index])
            logp = distribution.log_prob(actions[index])
            ratio = (logp-logp_old[index]).exp()
            adv = normalized(advantage[index])
            loss = -torch.minimum(adv*ratio, adv*ratio.clamp(.8, 1.2)).mean()
            loss -= model.ent_coef*distribution.entropy().mean()
            ok, kl, _, _ = model.guarded_step(loss, obs, old)
            if not ok:
                rejected.append(kl); proceed = False; break
            accepted += 1; kls.append(kl)
        if not proceed:
            break
    return dict(accepted_steps=accepted, rejected_kl=rejected, epochs_attempted=epoch+1,
                max_accepted_kl=max(kls, default=0.))


def collect(model, env, block):
    seed(block)
    model._last_obs = None  # Deliberately start each diagnostic copy at reset.
    _, callback = model._setup_learn(PROTOCOL['rollout'], reset_num_timesteps=False, callback=PhysicalTrace())
    callback.on_training_start(locals(), globals())
    if not model.collect_rollouts(model.get_env(), callback, model.rollout_buffer, PROTOCOL['rollout']):
        raise RuntimeError('Diagnostic rollout interrupted')
    callback.on_training_end()
    return callback


def evaluation(model):
    result = {}
    for name, deterministic, seeds in (('mean', True, (0,)),
            ('sampled', False, tuple(PROTOCOL['evaluation_seeds']))):
        panel = parent.native.evaluate(model, deterministic=deterministic, seeds=seeds)
        matched = []
        for case in panel['cases']:
            samples = np.asarray(case['samples'])
            # q/v and commands are telemetry only. Window target is regenerated
            # using the actual interval phase, exactly like D's input history.
            actual = samples[:, 3]/parent.native.ACC_SCALE
            starts = np.r_[0., samples[:-1, 0]]
            elapsed = samples[:, 0]-starts
            phase = (starts-parent.native.PRE_ROLL_S)/parent.native.DURATION_S
            history = parent.native.histories(np.zeros(len(samples)), phase,
                         np.full(len(samples), 2.), np.minimum(np.arange(len(samples))+1, 3))
            for i in range(len(history)):
                n = min(i+1, 3)
                history[i, :3] = 0.
                history[i, 3-n:3] = actual[i-n+1:i+1]
                history[i, 3:6] = 0.
                history[i, 6:9] = 0.
                history[i, 9:] = 0.
                history[i, 6-n:6] = phase[i-n+1:i+1]
                history[i, 9-n:9] = 2.
                history[i, 12-n:12] = np.minimum(elapsed[i-n+1:i+1]/.02, 1.)
            ref = np.repeat(parent.native.skills()[0].features()[None], len(history), axis=0)
            target = parent.native.expected_history(tensor(history), tensor(ref)).numpy()
            valid = history[:, 9:] > 0
            error = (((history[:, :3]-target[:, :3])**2*valid).sum(-1)/valid.sum(-1))
            scored = starts >= .099999999
            matched.append(float(error[scored].mean()) if scored.any() else None)
        result[name] = {k: v for k, v in panel.items() if k != 'cases'}
        result[name]['matched_window_mse'] = float(np.mean([x for x in matched if x is not None]))
        result[name]['mean_frozen_d_return'] = float(np.mean([c['discounted_return'] for c in panel['cases']]))
        result[name]['cases'] = panel['cases']
    return result


def compact(panel):
    return {name: {k: v for k, v in metrics.items() if k != 'cases'}
            for name, metrics in panel.items()}


def summarize_rows(rows):
    output = []
    for label in PROTOCOL['parents']:
        for arm in PROTOCOL['arms']:
            selected = [r for r in rows if r['parent'] == label and r['arm'] == arm]
            if not selected:
                continue
            output.append(dict(parent=label, arm=arm, n=len(selected),
                mean_delta_profile_mse=float(np.mean([r['delta_mean_mse'] for r in selected])),
                sampled_delta_profile_mse=float(np.mean([r['delta_sampled_mse'] for r in selected])),
                mean_improved=sum(r['delta_mean_mse'] < 0 for r in selected),
                sampled_improved=sum(r['delta_sampled_mse'] < 0 for r in selected),
                mean_gradient_cosine_physical=(float(np.mean([r['gradient_cosine_physical'] for r in selected]))
                    if all(r['gradient_cosine_physical'] is not None for r in selected) else None)))
    return output


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); started = time.monotonic()
    sources = args.output/'sources'; sources.mkdir()
    for source in (Path(__file__), Path('docs/acceleration-reward-update-audit.md')):
        shutil.copy2(source, sources/source.name)
    source_identity = {p.name: sha(p) for p in sources.iterdir()}
    write_json(args.output/'protocol.json', dict(**PROTOCOL, source_hashes=source_identity,
        cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0),
        torch_version=torch.__version__, numpy_version=np.__version__, threads=torch.get_num_threads()))
    summary = dict(schema=SCHEMA, protocol=PROTOCOL, status='running', blocks=[], rows=[])
    for label in PROTOCOL['parents']:
        path = args.parent/(label+'.zip')
        reference, env, metadata = parent.load(path)
        parent.verify_training_configuration(reference)
        fixed = FrozenReward(reference); fixed.install(reference, env)
        baseline = evaluation(reference)
        write_json(args.output/(label+'_before.json'), baseline)
        frozen_predictor = parameter_hash(reference.policy.mlp_extractor.predictor)
        frozen_d = parameter_hash(reference.discriminator)
        reference.get_env().close()
        for block in PROTOCOL['blocks']:
            directory = args.output/(label+f'_block{block}'); directory.mkdir()
            model, env, _ = parent.load(path)
            fixed.install(model, env)
            trace = collect(model, env, block)
            data = trace.arrays
            physical, failed = physical_rewards(trace.rows)
            # Trace may precede the terminal reset; explicitly audit actual labels.
            dones = np.array([r['done'] for r in trace.rows])
            d_mc = mc_panel(data['rewards'][:, 0], dones)
            p_mc = mc_panel(physical, dones)
            mask = np.isfinite(d_mc['advantages']) & np.isfinite(p_mc['advantages'])
            shuffled = shuffle_advantages(d_mc['advantages'], d_mc['phases'], mask, block)
            advantages = dict(d_mc=d_mc['advantages'], physical_mc=p_mc['advantages'],
                              shuffled_mc=shuffled, native_ppo=data['advantages'][:, 0])
            observations, actions = data['observations'][:, 0], data['actions'][:, 0]
            gradients = {arm: actor_gradient(model, observations[mask], actions[mask], adv[mask])
                         for arm, adv in advantages.items()}
            with torch.no_grad():
                logp = model.policy.get_distribution(tensor(observations)).log_prob(tensor(actions)).numpy()
            diagnostic = dict(parent=label, block=block, parent_sha256=metadata['checkpoint_sha256'],
                frozen_reward=fixed.identity, n_steps=len(mask), complete_steps=int(mask.sum()),
                complete_episodes=int(dones.sum()), failures=int(failed.sum()),
                log_probability_recompute_max_error=float(abs(logp-data['log_probs'][:, 0]).max()),
                false_ratio_max_error=float(abs(np.exp(logp-data['log_probs'][:, 0])-1).max()),
                rewards=signal_summary(data['rewards'][mask, 0], physical[mask]),
                mc_advantages=signal_summary(d_mc['advantages'][mask], p_mc['advantages'][mask]),
                gae_vs_d_mc=signal_summary(data['advantages'][mask, 0], d_mc['advantages'][mask]),
                gae_vs_physical_mc=signal_summary(data['advantages'][mask, 0], p_mc['advantages'][mask]),
                gradient_norms={k: float(np.linalg.norm(v)) for k, v in gradients.items()},
                gradient_cosines={a: {b: cosine(x, y) for b, y in gradients.items()}
                                  for a, x in gradients.items()})
            np.savez_compressed(directory/'rollout.npz', **data, physical_rewards=physical,
                mc_d_returns=d_mc['returns'], mc_physical_returns=p_mc['returns'],
                mc_d_advantages=d_mc['advantages'], mc_physical_advantages=p_mc['advantages'],
                shuffled_advantages=shuffled, complete_mask=mask, phases=d_mc['phases'])
            write_json(directory/'transitions.json', trace.rows)
            torch.save(dict(schema=SCHEMA, parent=str(path.resolve()), parent_sha256=sha(path),
                protocol=PROTOCOL, source_hashes=source_identity, rows=trace.rows,
                buffer=copy.deepcopy(model.rollout_buffer), frozen_reward=fixed.identity,
                numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state()), directory/'panel.pt')
            write_json(directory/'signals.json', diagnostic)
            for arm in PROTOCOL['arms']:
                branch, branch_env, _ = parent.load(path)
                fixed.install(branch, branch_env)
                branch._setup_learn(PROTOCOL['rollout'], reset_num_timesteps=False)
                branch.rollout_buffer = copy.deepcopy(model.rollout_buffer)
                before = {n: p.detach().clone() for n, p in branch.policy.named_parameters()}
                if arm == 'native_ppo':
                    seed(PROTOCOL['permutation_seed']+block)
                    branch.train(); update = branch.last_audit
                else:
                    update = matched_update(branch, data, advantages[arm], mask, block)
                with torch.no_grad():
                    new_logp = branch.policy.get_distribution(tensor(observations)).log_prob(tensor(actions)).numpy()
                delta = torch.cat([(p.detach()-before[n]).flatten().double()
                    for n, p in branch.policy.named_parameters()
                    if p.requires_grad and group(n) in ('actor', 'encoder')]).numpy()
                panel = evaluation(branch)
                if parameter_hash(branch.discriminator) != frozen_d:
                    raise AssertionError('Diagnostic changed D')
                if parameter_hash(branch.policy.mlp_extractor.predictor) != frozen_predictor:
                    raise AssertionError('Diagnostic changed frozen predictor')
                if arm != 'native_ppo':
                    for n, p in branch.policy.named_parameters():
                        if group(n) == 'critic' and not torch.equal(p, before[n]):
                            raise AssertionError('Actor-only update changed critic')
                row = dict(parent=label, block=block, arm=arm, update=update,
                    evaluation=compact(panel),
                    gradient_cosine_physical=diagnostic['gradient_cosines'][arm]['physical_mc'],
                    weight_delta_norm=float(np.linalg.norm(delta)),
                    descent_alignment_physical=cosine(delta, -gradients['physical_mc']),
                    logp_change_vs_own_advantage=signal_summary(new_logp[mask]-logp[mask], advantages[arm][mask]),
                    logp_change_vs_physical_advantage=signal_summary(new_logp[mask]-logp[mask], p_mc['advantages'][mask]),
                    delta_mean_mse=panel['mean']['mean_profile_mse']-baseline['mean']['mean_profile_mse'],
                    delta_sampled_mse=panel['sampled']['mean_profile_mse']-baseline['sampled']['mean_profile_mse'])
                write_json(directory/(arm+'_evaluation.json'), panel)
                torch.save(dict(schema=SCHEMA, parent=str(path.resolve()), parent_sha256=sha(path),
                    protocol=PROTOCOL, source_hashes=source_identity, frozen_reward=fixed.identity,
                    block=block, arm=arm, policy=branch.policy.state_dict(),
                    optimizer=branch.policy.optimizer.state_dict(), parent_steps=branch.num_timesteps,
                    diagnostic_rollout_steps=PROTOCOL['rollout'], update=update), directory/(arm+'.pt'))
                write_json(directory/(arm+'_update.json'), row)
                summary['rows'].append(row)
                write_json(args.output/'summary.json', summary)
                print(label, block, arm, 'gradient', round(row['gradient_cosine_physical'], 4),
                    'mean delta', round(row['delta_mean_mse'], 6),
                    'sampled delta', round(row['delta_sampled_mse'], 6), flush=True)
                branch.get_env().close()
            summary['blocks'].append(diagnostic)
            model.get_env().close()
    summary.update(status='complete', stop_reason=PROTOCOL['stop'], elapsed_s=time.monotonic()-started,
        collected_motor_steps=8192, discriminator_updates=0, comparisons=summarize_rows(summary['rows']))
    write_json(args.output/'summary.json', summary)
    with (args.output/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary['comparisons'][0]))
        writer.writeheader(); writer.writerows(summary['comparisons'])
    print('COMPLETE', round(summary['elapsed_s'], 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path('runs/acceleration_least_squares/ACC-LS01'))
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
