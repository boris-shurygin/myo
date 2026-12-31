"""Frozen MD01 skill-loss audit: physical traces and identical-input policies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import motion_similarity_discovery as c


OUT = c.OUT / "skill_loss_audit"
SPEEDS = (0., 5., -5., 12., -12.)


def identity(case):
    return f"{case['split']}:{case['skill']}:{case['context']}"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace(case):
    data = np.asarray(case['burnin'] + case['samples'], dtype=float)
    np.testing.assert_array_equal(data[:, 13], np.arange(1, 46))
    before_q = np.r_[case['q0_mm'] / 1000, data[:-1, 1]]
    return data, (data[:, 3] - before_q) * 1000


def metrics(case):
    data, delta_q = trace(case)
    selected = data[:, 13] > 20
    part = data[selected]
    result = {key: case[key] for key in ('passed', 'M', 'v_mean_mm_s', 'v_rmse_mm_s',
                                        'gain', 'window_score', 'clipped_commands')}
    result.update(mean_q_offset_mm=float(delta_q[selected].mean()),
                  mean_v_target_mm_s=float(part[:, 4].mean() * 1000),
                  mean_excitation_percent=(part[:, 5:7].mean(0) * 100).tolist(),
                  mean_activation_percent=(part[:, 7:9].mean(0) * 100).tolist(),
                  velocity_at_400_420_660_900_mm_s=[float(data[data[:, 13] == t, 2][0] * 1000)
                                                  for t in (20, 21, 33, 45)],
                  velocity_std_mm_s=float(part[:, 2].std() * 1000))
    return result


def plot_profiles(records, panels, best_step, filename):
    fig, axes = plt.subplots(6, len(records), figsize=(5 * len(records), 14),
                             sharex=True, squeeze=False, constrained_layout=True)
    colors = ('#2274a5', '#8659a5', '#e69f00', '#d1495b')
    labels = ('Velocity, mm/s', 'Issued q* minus pre-step q, mm', 'Issued v*, mm/s',
              'Upper activation, %', 'Lower activation, %', 'Local S (300ms)')
    for column, record in enumerate(records):
        key = record['case_id']
        steps = (best_step, record['comparison_step'], record['first_loss'], panels[-1]['steps'])
        # If best is also the preceding passing panel, show the distinct trajectories once.
        chosen = list(dict.fromkeys(steps))
        for st in chosen:
            case = next(case for panel in panels if panel['steps'] == st
                        for case in panel['cases'] if identity(case) == key)
            data, delta_q = trace(case)
            t = data[:, 13] * 20
            values = (data[:, 2] * 1000, delta_q, data[:, 4] * 1000,
                      data[:, 7] * 100, data[:, 8] * 100, data[:, 9] * 25)
            color = colors[steps.index(st)]
            for row, value in enumerate(values):
                mask = data[:, 13] > 20 if row == 5 else np.ones(len(t), dtype=bool)
                axes[row, column].plot(t[mask], value[mask], color=color,
                                      ls='--' if st == panels[-1]['steps'] else '-',
                                      label=f"{st:,}: {'pass' if case['passed'] else 'fail'}")
        axes[0, column].axhline(SPEEDS[record['skill']], color='black', ls=':', label='Skill target')
        axes[1, column].axhline(0, color='black', ls=':', lw=.7)
        axes[0, column].set_title(f"{record['name']} {record['split']}\nq0={record['q0_mm']:+.2f} mm")
        axes[0, column].legend(fontsize=8)
        for row, label in enumerate(labels):
            ax = axes[row, column]
            ax.set_ylabel(label)
            ax.axvspan(0, 100, color='grey', alpha=.1)
            ax.axvspan(400, 900, color='green', alpha=.04)
            ax.axvline(400, color='grey', ls=':', lw=.6)
            ax.set_xlim(0, 900)
            ax.grid(alpha=.2)
        axes[-1, column].set_xlabel('Episode time, ms')
    fig.suptitle('MD01 mean policies: best, recovery / preceding pass, first loss, final\n'
                 'Grey: excluded warmup. Green: scored interval. Targets plotted at interval end; q offset uses pre-step q.', fontsize=12)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'{filename}.{ext}', dpi=140)
    plt.close(fig)


def plot_velocity_summary(records, panels, best_step):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, skill in zip(axes, (2, 3, 4)):
        record = next(r for r in records if r['skill'] == skill and r['split'] == 'train')
        stages = ((best_step, 'best', '#2274a5'),
                  (record['comparison_step'], 'recovery / preceding pass', '#8659a5'),
                  (record['first_loss'], 'first loss', '#e69f00'),
                  (panels[-1]['steps'], 'final', '#d1495b'))
        for st, label, color in stages:
            case = next(case for p in panels if p['steps'] == st
                        for case in p['cases'] if identity(case) == record['case_id'])
            a, _ = trace(case)
            ax.plot(a[:, 13] * 20, a[:, 2] * 1000, color=color,
                    ls='--' if label == 'final' else '-', label=f'{st:,} {label}')
        ax.axhline(SPEEDS[skill], color='black', ls=':', label='Skill target')
        ax.axvspan(400, 900, color='green', alpha=.05)
        ax.set(title=f"{record['name']}, q0={record['q0_mm']:+.2f} mm",
               xlabel='Episode time, ms', ylabel='Velocity, mm/s', xlim=(0, 900))
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'velocity_summary.{ext}', dpi=150)
    plt.close(fig)


@torch.no_grad()
def identical_inputs():
    lower, lower_id = c.native.load_lower()
    models, environments = {}, []
    for name in ('best', 'last'):
        model, env, _ = c.load(c.OUT / f'{name}.zip', lower, lower_id)
        model.policy.set_training_mode(False)
        models[name] = model
        environments.append(env)
    parameters = {name: c.native.parameter_hash(model.policy) for name, model in models.items()}
    result = {}
    for step in (models['best'].num_timesteps, models['last'].num_timesteps):
        with np.load(c.OUT / f'rollout_{step:07d}.npz') as buffer:
            obs, rows = buffer['observations'], buffer['rows']
        actions = {name: model.predict(obs, deterministic=True)[0] for name, model in models.items()}
        targets = {}
        for name, action in actions.items():
            q = obs[:, 0].astype(float) * .05
            q_goal = np.clip(q + (2 * action[:, 0] - 1) * .010, -.0181, .0451)
            targets[name] = np.c_[(q_goal - q) * 1000, (.0035 + (2 * action[:, 1] - 1) * .0185) * 1000]
        # Deterministic Beta inference is its mean, invariant to concentration k.
        for name, model in models.items():
            saved_concentration = model.concentration
            model.concentration = 1.
            model.install_exploration()
            np.testing.assert_allclose(model.predict(obs, deterministic=True)[0], actions[name], rtol=0, atol=1e-14)
            model.concentration = saved_concentration
            model.install_exploration()
        skills = {}
        for skill, name in enumerate(c.native.NAMES):
            mask = (rows[:, 6] == skill) & rows[:, 13].astype(bool)
            delta = targets['last'][mask] - targets['best'][mask]
            skills[name] = dict(count=int(mask.sum()),
                best_mean_q_offset_and_v_target=targets['best'][mask].mean(0).tolist(),
                last_mean_q_offset_and_v_target=targets['last'][mask].mean(0).tolist(),
                mean_last_minus_best=delta.mean(0).tolist(),
                rms_last_minus_best=np.sqrt(np.mean(delta ** 2, axis=0)).tolist())
        result[str(step)] = dict(observations=len(obs), scored_skills=skills)
    for name, model in models.items():
        assert c.native.parameter_hash(model.policy) == parameters[name]
    assert c.native.parameter_hash(lower.policy) == lower_id['policy_sha256']
    for env in environments:
        env.close()
    result['limits'] = ('Actual sampled rollout inputs, pooled over starts/RSI at each skill, not the mean-policy traces. '
                        'Both models receive identical full observations. No physical counterfactual continuation. '
                        'Changing concentration alone leaves deterministic commands identical.')
    return result


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    OUT.mkdir(exist_ok=True)
    inputs = [c.OUT / 'evaluations.jsonl', c.OUT / 'best.zip', c.OUT / 'last.zip',
              c.OUT / 'rollout_0139264.npz', c.OUT / 'rollout_0393216.npz']
    manifest = {str(p): sha(p) for p in inputs}
    panels = [json.loads(line) for line in (c.OUT / 'evaluations.jsonl').read_text().splitlines()]
    best = min(panels, key=lambda p: (p['failures'], -p['successes'], p['mean_profile_mse']))
    minimum = min(panels, key=lambda p: p['mean_profile_mse'])
    later = [p for p in panels if p['steps'] > best['steps']]
    records = []
    for baseline in best['cases']:
        if not baseline['passed']:
            continue
        key = identity(baseline)
        cases = [(p['steps'], next(case for case in p['cases'] if identity(case) == key)) for p in later]
        losses = [(st, case) for st, case in cases if not case['passed']]
        if not losses:
            continue
        first = losses[0][0]
        previous = max(p['steps'] for p in panels if best['steps'] <= p['steps'] < first)
        record = {field: baseline[field] for field in ('name', 'skill', 'split', 'context', 'q0_mm')}
        record.update(case_id=key, first_loss=first, last_pass_before_first_loss=previous,
                      comparison_step=minimum['steps'] if previous == best['steps'] else previous,
                      failed_panels=len(losses), final_passed=cases[-1][1]['passed'],
                      best=metrics(baseline),
                      evolution=[dict(steps=st, **metrics(case)) for st, case in cases])
        records.append(record)
    records.sort(key=lambda r: (r['skill'], r['q0_mm']))
    lost_ids = {r['case_id'] for r in records}
    assert all(case['clipped_commands'] == 0 for p in panels if p['steps'] >= best['steps']
               for case in p['cases'] if identity(case) in lost_ids)
    plot_profiles([r for r in records if r['skill'] == 2], panels, best['steps'], 'down_profiles')
    plot_profiles([r for r in records if r['skill'] >= 3], panels, best['steps'], 'fast_profiles')
    plot_velocity_summary(records, panels, best['steps'])
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    matrix = [[next(case for case in p['cases'] if identity(case) == r['case_id'])['passed']
               for p in panels if p['steps'] >= best['steps']] for r in records]
    steps = [p['steps'] for p in panels if p['steps'] >= best['steps']]
    ax.imshow(matrix, aspect='auto', cmap=matplotlib.colors.ListedColormap(['#d1495b', '#56a36c']), vmin=0, vmax=1)
    ax.set_yticks(range(len(records)), [f"{r['name']} {r['split']} q0={r['q0_mm']:+.2f}mm" for r in records])
    ix = list(range(0, len(steps), 4)) + [len(steps) - 1]
    ax.set_xticks(ix, [f'{steps[i]:,}' for i in ix], rotation=30, ha='right')
    ax.set(title='MD01: cases lost after best (green=pass, red=fail)', xlabel='Middle decisions')
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'case_history.{ext}', dpi=150)
    plt.close(fig)
    fixed_inputs = identical_inputs()
    assert manifest == {str(p): sha(p) for p in inputs}
    result = dict(best_step=best['steps'], final_step=panels[-1]['steps'], cases=records,
                  no_clipped_targets_for_lost_cases=True,
                  same_observations=fixed_inputs, unchanged_inputs=manifest,
                  limits='Intermediate policy weights were not saved; traces are sampled every 20ms, '
                         'evaluations every 8192 decisions. Excitation and activation are not force. '
                         'No simulation, optimizer updates, source pin or protocol changes.')
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(lost_ever=len(records), lost_final=sum(not r['final_passed'] for r in records),
                          identical_input_sources=list(fixed_inputs), inputs_unchanged=True)), flush=True)


if __name__ == '__main__':
    main()
