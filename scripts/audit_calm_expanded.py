"""Read-only code sensitivity and D rewards on selected native trajectories."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES, SCALES, features
from myo.vertical_calm_expanded import ExpandedEnv, Skill, bank, load
from myo.vertical_calm_quality import incompatible_pairs, RewardQuality
from myo.vertical_motion_ppo import parameter_hash


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def training_diagnostics(root):
    path = root/'updates.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    phases = {}
    for phase in sorted({r['phase'] for r in rows}):
        entries = [r['ppo'] for r in rows if r['phase'] == phase]
        phases[phase] = dict(rollouts=len(entries), accepted_updates=sum(r['accepted_steps'] for r in entries))
        for field in ('critic_explained_variance', 'critic_post_explained_variance',
                      'target_std', 'value_running_std'):
            values = [r[field] for r in entries if r.get(field) is not None]
            phases[phase][field+'_median'] = float(np.median(values)) if values else None
    path = root/'summary.json'; retention = {}
    if path.exists():
        summary = json.loads(path.read_text())
        for split in ('train', 'validation'):
            panels = [r['panel'][split] for r in summary['history']]
            observed = {c['skill']['name'] for p in panels for c in p['cases'] if c['passed']}
            retention[split] = dict(observed_ever_passed=len(observed),
                maximum_simultaneously_passed=max((p['passed'] for p in panels), default=0),
                warning='union over recorded checks is not one executable repertoire')
    return dict(phases=phases, retention=retention,
                log_coverage=dict(rollouts=len(rows),
                    first_recorded_steps=rows[0]['steps'] if rows else None,
                    last_recorded_steps=rows[-1]['steps'] if rows else None,
                    note='statistics cover these saved logs; earlier migrated parent updates may be in a separate archive'),
                warning='critic EV is on bootstrapped training rollout targets; not held-out reward prediction')


@torch.no_grad()
def native_static_reward_profiles(model, runtime):
    env = runtime.ExpandedEnv('canonical'); encoder = model.policy.mlp_extractor.encoder
    profiles = []
    try:
        for task in runtime.bank()['tasks']:
            if task.family != 'hold':
                continue
            z = encoder(torch.tensor(features(task, CLIP_TIMES)[None]))
            rows = []
            for offset in np.linspace(-.01, .01, 21):
                q = task.end_m+offset
                env.reset(options={'skill': asdict(runtime.Skill('static_probe', 'hold', q, q))})
                command = env.physical.excitation.copy(); observed = []
                # Existing native equilibrium preload, then legitimate constant
                # commands. No torque override, post-step q/v reset or payload change.
                for _ in range(10):
                    env.physical.step(command)
                    observed.append([env.physical.position, env.physical.velocity])
                observed = np.asarray(observed)
                h = torch.tensor((observed/SCALES).ravel()[None], dtype=torch.float32)
                reward = float((2*torch.nn.functional.softplus(model.discriminator(h, z))).clamp(max=20).item())
                rows.append(dict(offset_m=float(offset), actual_mean_q_m=float(observed[:, 0].mean()),
                    max_position_drift_m=float(abs(observed[:, 0]-q).max()),
                    max_speed_m_s=float(abs(observed[:, 1]).max()), style_reward=reward))
            distance = abs(np.array([r['actual_mean_q_m']-task.end_m for r in rows]))
            rewards = np.array([r['style_reward'] for r in rows])
            closer, farther = np.where(distance[:, None]+.0005 < distance[None, :])
            delta = rewards[closer]-rewards[farther]
            peak = int(rewards.argmax())
            profiles.append(dict(skill=task.name, target_q_m=task.end_m,
                peak_offset_m=float(rows[peak]['actual_mean_q_m']-task.end_m),
                strict_closer_rank=float((delta > 1e-6).mean()),
                tied_pairs=float((abs(delta) <= 1e-6).mean()), rows=rows))
    finally:
        env.close()
    return dict(profiles=profiles,
        meaning='same hold code, different native near-static physical trajectories; balance drift/speed reported',
        warning='a local task-alignment diagnostic, not a claim that a discriminator estimates geometric distance')


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    # Each experiment keeps its own source-pinned runtime and window semantics.
    metadata = json.loads(Path(str(args.checkpoint)+'.metadata.json').read_text())
    if metadata['contract']['environment']['schema'] == 'myo.vertical_calm_covered.v1':
        from myo import vertical_calm_covered as runtime
    elif metadata['contract']['environment']['schema'] == 'myo.vertical_calm_balanced.v1':
        from myo import vertical_calm_balanced as runtime
    elif metadata['contract']['environment']['schema'] == 'myo.vertical_calm_uniform.v1':
        from myo import vertical_calm_uniform as runtime
    else:
        from myo import vertical_calm_expanded as runtime
    load, bank, ExpandedEnv, Skill = runtime.load, runtime.bank, runtime.ExpandedEnv, runtime.Skill
    incompatible_pairs = runtime.incompatible_pairs
    model, original, _ = load(args.checkpoint)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    encoder = model.policy.mlp_extractor.encoder
    codes = encoder(torch.tensor(bank()['clips'])).numpy()
    distances = np.linalg.norm(codes[:, None]-codes[None, :], axis=-1)
    pairs = distances[np.triu_indices(50, k=1)]
    response = []
    env = ExpandedEnv('canonical')
    for q in (-.006, 0., .006):
        for v in (-.012, 0., .012):
            actions = []
            for task in bank()['tasks']:
                initial = Skill('probe', 'move', q, q, initial_velocity_m_s=v)
                env.reset(options={'skill': asdict(initial)})
                env.condition = features(task, CLIP_TIMES)
                action, _ = model.predict(env.observation(), deterministic=True)
                actions.append(action)
            a = np.asarray(actions)
            response.append(dict(q_m=q, v_m_s=v, action_std_across_codes=a.std(0).tolist(),
                                 action_range_across_codes=np.ptp(a, axis=0).tolist()))
    env.close()
    evaluation = json.loads(args.evaluation.read_text())
    result = {}
    for split, panel in evaluation.items():
        cases = []
        for case in panel['cases']:
            task = Skill(**case['skill']); samples = np.asarray(case['samples'])
            history = np.tile(np.array(task.reference(0.))/SCALES, (10, 1))
            histories = []
            for row in samples:
                history[:-1] = history[1:]; history[-1] = row[1:3]/SCALES
                histories.append(history.ravel().copy())
            h = torch.tensor(np.asarray(histories), dtype=torch.float32)
            reference = torch.tensor(features(task, CLIP_TIMES)[None])
            z = encoder(reference).expand(len(h), -1)
            rewards = (2*torch.nn.functional.softplus(model.discriminator(h, z))).clamp(max=20).numpy()
            compatible = ~incompatible_pairs(h, reference.expand(len(h), -1),
                RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)).numpy()
            valid = samples[:, 0] >= .2
            error = abs(samples[:, 1]-samples[:, 3]); ve = abs(samples[:, 2]-samples[:, 4])
            cases.append(dict(name=task.name, family=task.family, passed=case['passed'],
                              compatibility=case['compatibility'], position_rmse_m=case['position_rmse_m'],
                              style_reward_mean=float(rewards.mean()), style_return=float((.99**np.arange(len(rewards)))@rewards),
                              step_reward_vs_phase_free_compatibility=correlation(rewards[valid], compatible[valid]),
                              reward_when_compatible=float(rewards[valid & compatible].mean()) if (valid & compatible).any() else None,
                              reward_when_incompatible=float(rewards[valid & ~compatible].mean()) if (valid & ~compatible).any() else None,
                              step_reward_vs_negative_position_error=correlation(rewards, -error),
                              step_reward_vs_negative_velocity_error=correlation(rewards, -ve)))
        result[split] = dict(cases=cases,
            return_vs_compatibility=correlation([c['style_return'] for c in cases], [c['compatibility'] for c in cases]),
            return_vs_negative_rmse=correlation([c['style_return'] for c in cases],
                                               [-c['position_rmse_m'] for c in cases]),
            warning='diagnostic correlations of different conditional tasks, not a causal ranking test')
    static_profiles = native_static_reward_profiles(model, runtime)
    after = parameter_hash(model.policy), parameter_hash(model.discriminator)
    if after != before:
        raise RuntimeError('Read-only audit changed learned weights')
    write_json(args.output, dict(checkpoint=str(args.checkpoint), steps=model.num_timesteps,
        training_diagnostics=training_diagnostics(args.checkpoint.parent),
        parameter_counts=dict(policy_total=sum(p.numel() for p in model.policy.parameters()),
                              policy_trainable=sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
                              discriminator=sum(p.numel() for p in model.discriminator.parameters())),
        native_static_reward_profiles=static_profiles,
        frozen_verified=True, code_pair_distance=dict(minimum=float(pairs.min()), median=float(np.median(pairs)),
        maximum=float(pairs.max())), centered_code_singular_values=np.linalg.svd(codes-codes.mean(0), compute_uv=False).tolist(),
        state_matched_network_responses=response, native_trajectories=result,
        meaning='code-conditioned commands at fixed real initial states; D rewards on actual selected evaluation trajectories'))
    model.get_env().close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
