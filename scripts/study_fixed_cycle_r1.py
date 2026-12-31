"""Registered stationary R1 sweep with unchanged motor networks and locked tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts import audit_fixed_cycle_discriminator as audit
from myo import vertical_kinematic_fixed_cycle as c

ROOT = c.ROOT
OUTPUT = ROOT / 'runs/kinematic_fixed_cycle/KR01'
KD = ROOT / 'runs/kinematic_fixed_cycle/KD01'
PARENT = audit.PARENT / 'last.zip'
PROTOCOL = ROOT / 'docs/fixed-cycle-r1-sweep-protocol.md'
COEFFICIENTS = (0., .05, .5, 5.)
SEEDS = (20261217, 20261218, 20261219)
CAP, MINIMUM, INTERVAL, PATIENCE = 32768, 4096, 256, 16
HOLD_NAMES = ('center', 'minimum', 'maximum')
NEGATIVES = ('replay', 'policy_external') + tuple('hold_dev_' + k for k in HOLD_NAMES)
NOISE_GROUPS = ('real_dev', 'oracle') + tuple('hold_dev_' + k for k in HOLD_NAMES)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def noise_data(groups, names, seed=46021):
    rng = np.random.default_rng(seed)
    return {key: (groups[key][None] + rng.uniform(-.002, .002,
                (4,) + groups[key].shape).astype(np.float32)).reshape(-1, 32)
            for key in names}


def noise_report(d, z, scores, noisy, groups):
    result = {}
    for key, x in noisy.items():
        pred = audit.raw_scores(d, z, x).reshape(4, len(groups[key]))
        clean = scores[key][None]
        delta = np.abs(audit.reward(pred) - audit.reward(clean))
        result[key] = dict(sign_flip_fraction=float(((pred > 0) != (clean > 0)).mean()),
                           reward_delta_p95=float(np.quantile(delta, .95)),
                           D_delta_p95=float(np.quantile(np.abs(pred - clean), .95)))
    return result


def readiness(report, robustness, negatives=NEGATIVES):
    return bool(report['real_dev']['positive_fraction'] >= .9
        and report['oracle']['positive_fraction'] >= .9
        and report['oracle']['reward_mean'] >= .65
        and all(report[key]['negative_fraction'] >= .9
                and report[key]['real_minus_fake_reward'] >= .1 for key in negatives)
        and all(r['sign_flip_fraction'] <= .05 and r['reward_delta_p95'] <= .05
                for r in robustness.values()))


def stable(rows):
    return len(rows) >= 8 and all(r['QA'] for r in rows[-3:]) and sum(r['QA'] for r in rows[-8:]) >= 6


def score_report(scores):
    result = {}
    for key, values in scores.items():
        result[key] = dict(count=len(values), D_mean=float(values.mean()),
            D_std=float(values.std()), D_q05=float(np.quantile(values, .05)),
            D_median=float(np.median(values)), D_q95=float(np.quantile(values, .95)),
            positive_fraction=float((values > 0).mean()), negative_fraction=float((values < 0).mean()),
            reward_mean=float(audit.reward(values).mean()))
        if not key.startswith('real') and key != 'oracle':
            result[key].update(auc_real_vs_fake=audit.auc(scores['real_dev'], values),
                balanced_sign_accuracy=float(.5 * ((scores['real_dev'] > 0).mean() + (values < 0).mean())),
                real_minus_fake_reward=float(audit.reward(scores['real_dev']).mean() - audit.reward(values).mean()))
    return result


def evaluate(d, z, groups, noisy):
    scores = {key: audit.raw_scores(d, z, x) for key, x in groups.items()}
    report = score_report(scores)
    robustness = noise_report(d, z, scores, noisy, groups)
    return dict(dev_LS=audit.dev_loss(scores, True), report=report,
                robustness=robustness, QA=readiness(report, robustness)), scores


def save_checkpoint(path, d, opt, update, r1, seed, rows):
    torch.save(dict(D=d.state_dict(), optimizer=opt.state_dict(), updates=update,
                    parent=c.sha256(PARENT), parent_D_updates=1208,
                    r1=r1, seed=seed, torch_rng=torch.get_rng_state(), curve=rows,
                    audit_only=True, sources=c.sha256(PROTOCOL)), path)


def run_arm(r1, seed, model, z, groups, noisy, holds):
    name = f'r1_{r1:g}_seed{seed}'
    directory = OUTPUT / name
    directory.mkdir()
    torch.manual_seed(seed)
    d = copy.deepcopy(model.discriminator)
    opt = audit.optimizer_for(d, model)
    rows, common = [], {}
    anchor, best, stale, clipped, max_norm = None, None, 0, 0, 0.
    started = time.monotonic()
    terms = None
    for update in range(CAP + 1):
        if update % INTERVAL == 0:
            row, scores = evaluate(d, z, groups, noisy)
            row.update(updates=update, cumulative_D_updates=1208 + update,
                       elapsed_s=time.monotonic() - started, last_batch_terms=terms,
                       clipping_count=clipped, max_gradient_norm=max_norm)
            rows.append(row)
            audit.append(directory / 'curve.jsonl', row)
            if best is None or row['dev_LS'] < best['dev_LS']:
                best = copy.deepcopy(row)
                save_checkpoint(directory / 'best.pt', d, opt, update, r1, seed, rows)
                np.savez_compressed(directory / 'best_scores.npz', **scores)
            if update in (1024, 4096):
                common[str(update)] = row
            if update % 1024 == 0:
                print(json.dumps(dict(run=name, update=update, LS=row['dev_LS'],
                    QA=row['QA'], stable=stable(rows),
                    real=row['report']['real_dev']['positive_fraction'],
                    oracle=row['report']['oracle']['positive_fraction'],
                    center_reward=row['report']['hold_dev_center']['reward_mean'])), flush=True)
            improved = anchor is None or row['dev_LS'] <= anchor * .995
            if improved:
                anchor = row['dev_LS']
            stale = 0 if improved else stale + 1
            if update >= MINIMUM and stable(rows):
                stop = 'D_stable_QA'
                break
            if update >= MINIMUM and stale >= PATIENCE:
                stop = 'D_fixed_data_plateau'
                break
            if update == CAP:
                stop = 'D_diagnostic_budget'
                break
        real, fake = audit.sampler(model.bank_h, model.replay_h, holds, True)
        loss, terms = audit.objective(d, z, real, fake, r1)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite D objective')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(d.parameters(), 5.))
        clipped += norm > 5.
        max_norm = max(max_norm, norm)
        opt.step()
    save_checkpoint(directory / 'last.pt', d, opt, update, r1, seed, rows)
    np.savez_compressed(directory / 'last_scores.npz', **scores)
    summary = dict(name=name, r1=r1, seed=seed, updates=update, stop_reason=stop,
                   stable_last=stable(rows), best=best, last=row, common=common,
                   tail_QA_fraction=float(np.mean([r['QA'] for r in rows[-8:]])),
                   tail_dev_LS=float(np.mean([r['dev_LS'] for r in rows[-8:]])),
                   elapsed_s=time.monotonic() - started,
                   component_gradients=audit.component_gradients(d, z, model.bank_h,
                       model.replay_h, holds, True, r1))
    write(directory / 'summary.json', summary)
    print('FINISHED ' + json.dumps({k: summary[k] for k in
        ('name', 'updates', 'stop_reason', 'stable_last', 'tail_QA_fraction', 'elapsed_s')}), flush=True)
    return summary


def locked_physical_tests(model, env, cycle):
    groups, rows = {}, []
    env.recorder = env.reward_evaluator = None
    env.scored_steps = 420
    for start in (175, 245):
        for fraction in (.25, .75):
            q = cycle[:, 0].min() + fraction * np.ptp(cycle[:, 0])
            target = np.array([q, 0.])
            unit = .5 + .5 * (target - c.TARGET_CENTER) / c.TARGET_SCALE
            assert np.all((unit >= 0) & (unit <= 1))
            env.burnin_predictor = lambda obs: unit
            env.reset(seed=0, options=dict(clip_index=env.reference_index, start_frame=start))
            histories = []
            trace = []
            for step in range(420):
                _, _, failed, _, info = env.step(unit)
                if failed:
                    raise RuntimeError('Locked physical panel failed; do not discard')
                trace.append([info['q_m'], info['v_m_s']])
                if step >= 50:
                    histories.append(info['history'].copy())
            key = f'test_hold_{int(fraction * 100)}_start{start}'
            groups[key] = np.asarray(histories)
            rows.append(dict(name=key, start=start, q_target_m=float(q),
                             trace=trace, physical_failures=0))
    write(OUTPUT / 'test_physical_traces.json', rows)
    return groups


def verify_artifacts(summaries, model, z, groups, noisy):
    checks = 0
    for item in summaries:
        for which in ('best', 'last'):
            path = OUTPUT / item['name']
            checkpoint = torch.load(path / f'{which}.pt', weights_only=False)
            d = copy.deepcopy(model.discriminator)
            d.load_state_dict(checkpoint['D'])
            result, scores = evaluate(d, z, groups, noisy)
            saved = np.load(path / f'{which}_scores.npz')
            for key in saved.files:
                np.testing.assert_array_equal(scores[key], saved[key])
                independently = np.clip(1 - ((saved[key] - 1) / 2)**2, 0, None)
                np.testing.assert_allclose(independently.mean(),
                    result['report'][key]['reward_mean'], atol=1e-12, rtol=0)
                checks += 1
            expected = item[which]
            assert result['QA'] == expected['QA']
            assert result['robustness'] == expected['robustness']
            assert result['dev_LS'] == expected['dev_LS']
    return checks


def figures(summaries, chosen):
    colors = {0.: 'tab:blue', .05: 'tab:orange', .5: 'tab:green', 5.: 'tab:red'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for item in summaries:
        rows = [json.loads(line) for line in (OUTPUT / item['name'] / 'curve.jsonl').read_text().splitlines()]
        x = [r['updates'] for r in rows]
        color = colors[item['r1']]
        label = f"R1={item['r1']:g}" if item['seed'] == SEEDS[0] else None
        for ax, values in zip(axes, (
            [r['dev_LS'] for r in rows],
            [min(r['report'][k]['real_minus_fake_reward'] for k in NEGATIVES) for r in rows],
            [min(r['report']['real_dev']['positive_fraction'], r['report']['oracle']['positive_fraction'],
                 *[r['report'][k]['negative_fraction'] for k in NEGATIVES]) for r in rows]), strict=True):
            ax.plot(x, values, color=color, alpha=.7, label=label)
    for ax, label in zip(axes, ('Общая dev LS', 'Минимальный разрыв награды real − fake',
                               'Минимальная доля правильных знаков'), strict=True):
        ax.set(xlabel='Новых D updates', ylabel=label)
        ax.grid(alpha=.2)
        ax.legend()
    axes[1].axhline(.1, color='.5', ls='--')
    axes[2].axhline(.9, color='.5', ls='--')
    fig.suptitle('Одинаковые данные и начальные веса; по три порядка minibatches')
    fig.savefig(OUTPUT / 'learning.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, seed in zip(axes, SEEDS, strict=True):
        item = next(s for s in summaries if s['r1'] == chosen and s['seed'] == seed)
        a = np.load(OUTPUT / item['name'] / 'last_scores.npz')
        for key, label in (('real_dev', 'Эталон'), ('oracle', 'Физический цикл'),
                           ('hold_dev_center', 'Удержание центра'), ('replay', 'Старый replay')):
            x = np.sort(a[key])
            ax.step(np.r_[-10, x, 10], np.r_[0, np.arange(1, len(x) + 1) / len(x), 1],
                    where='post', label=label)
        ax.axvline(0, color='.5', ls='--')
        ax.set(title=f'R1={chosen:g}, seed {seed}', xlabel='Сырой выход D',
               ylabel='Доля ответов ≤ D', xlim=(-2, 2), ylim=(-.02, 1.02))
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(OUTPUT / 'selected_cdf.png', dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    lower, identity = c.load_lower()
    model, env, meta = c.load(PARENT, lower, identity)
    frozen = dict(policy=c.parameter_hash(model.policy), lower=c.parameter_hash(lower.policy),
                  D=c.parameter_hash(model.discriminator), parent=c.sha256(PARENT))
    assert frozen['D'] == json.loads((KD / 'protocol.json').read_text())['parent_hashes']['D']
    assert model.disc_updates == 1208 and model.num_timesteps == 139264
    sources = [Path(__file__), PROTOCOL, ROOT / 'scripts/audit_fixed_cycle_discriminator.py',
               ROOT / 'docs/training-protocol.md', ROOT / 'docs/research-protocol-template.md']
    sources += [ROOT / key for key in meta['contract']['sources']]
    sources = list(dict.fromkeys(sources))
    resolved = dict(study='KF-D-R1-01', version='1.0', base='PPO-MUSCLE-1.0',
        frozen=frozen, parent_metadata=meta, data_SHA=c.sha256(KD / 'data.npz'),
        coefficients=COEFFICIENTS, seeds=SEEDS, cap=CAP, minimum=MINIMUM,
        check_interval=INTERVAL, patience=PATIENCE, progress_relative=.005,
        optimizer=copy.deepcopy(model.disc_optimizer.param_groups[0]),
        normalizers_SI=[.05, .1], h_shape=[16, 2], jitter_normalized_max=.002,
        jitter_repeats=4, python=platform.python_version(), torch=torch.__version__,
        sources={str(p.relative_to(ROOT)): c.sha256(p) for p in sources})
    resolved['optimizer'].pop('params')
    write(OUTPUT / 'protocol.json', resolved)
    for p in sources:
        dest = OUTPUT / 'sources' / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    a = np.load(KD / 'data.npz')
    groups = {key: a[key].copy() for key in a.files if key != 'z'}
    z = torch.as_tensor(a['z'].copy())
    with torch.no_grad():
        np.testing.assert_array_equal(z.numpy(), model.policy.mlp_extractor.encoder(
            torch.as_tensor(model.bank_r[:1])).numpy())
    oracle = json.loads((ROOT / 'runs/kinematic_fixed_cycle/KF01/preflight/oracle.json').read_text())
    groups['oracle'] = audit.panel_histories(dict(cases=[r for r in oracle['cases'] if r['start_frame'] in (140, 210)]))
    test_oracle = audit.panel_histories(dict(cases=[r for r in oracle['cases'] if r['start_frame'] in (175, 245)]))
    # Test data is not evaluated until the coefficient selection below is saved.
    noisy = noise_data(groups, NOISE_GROUPS)
    np.savez_compressed(OUTPUT / 'data.npz', **groups, z=z.numpy(),
                        **{'noisy_' + k: v for k, v in noisy.items()})
    holds = np.concatenate([groups['hold_train_' + k] for k in HOLD_NAMES])
    parity = audit.parity(model, z, model.bank_h, model.replay_h)
    # Independently express the first augmented objective for lambda=0/5.
    first_update_checks = []
    for value in (0., 5.):
        torch.manual_seed(SEEDS[0])
        d = copy.deepcopy(model.discriminator)
        opt = audit.optimizer_for(d, model)
        other = copy.deepcopy(d)
        other_opt = audit.optimizer_for(other, model)
        real, fake = audit.sampler(model.bank_h, model.replay_h, holds, True)
        loss, terms = audit.objective(d, z, real, fake, value)
        x = real.clone().requires_grad_(True)
        p, n = other(x, z.expand(len(x), -1)), other(fake, z.expand(len(fake), -1))
        gradient = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
        literal = .5 * ((p - 1).square().mean() + (n + 1).square().mean())
        literal = literal + value * gradient.square().sum(-1).mean()
        literal = literal + .01 * other.head.weight.square().sum()
        literal = literal + 1e-4 * sum(w.square().sum() for w in other.parameters() if w.ndim > 1)
        np.testing.assert_array_equal(float(loss.detach()), float(literal.detach()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(d.parameters(), 5.)
        opt.step()
        other_opt.zero_grad(set_to_none=True)
        literal.backward()
        torch.nn.utils.clip_grad_norm_(other.parameters(), 5.)
        other_opt.step()
        assert c.parameter_hash(d) == c.parameter_hash(other)
        for sa, sb in zip(opt.state.values(), other_opt.state.values(), strict=True):
            for key in sa:
                torch.testing.assert_close(sa[key], sb[key], rtol=0, atol=0)
        first_update_checks.append(dict(r1=value, D_hash=c.parameter_hash(d),
                                        exact_literal_loss_and_Adam=True, terms=terms))
    write(OUTPUT / 'preflight.json', dict(loss_Adam_parity=parity, first_updates=first_update_checks,
                                        frozen=frozen))
    model.policy.requires_grad_(False)
    summaries = [run_arm(value, seed, model, z, groups, noisy, holds)
                 for value in COEFFICIENTS for seed in SEEDS]
    for value, branch in ((0., 'D_no_R1_hold'), (5., 'C_hold_data')):
        old = json.loads((KD / branch / 'summary.json').read_text())['common1024']
        new = next(s for s in summaries if s['r1'] == value and s['seed'] == SEEDS[0])['common']['1024']
        assert old['dev_LS'] == new['dev_LS']
        for key in old['report']:
            if key not in ('oracle', 'diagnostic_QA', 'old_readiness'):
                assert old['report'][key] == new['report'][key]
    comparison = []
    for value in COEFFICIENTS:
        arms = [s for s in summaries if s['r1'] == value]
        comparison.append(dict(r1=value, stable_seeds=sum(s['stable_last'] for s in arms),
            mean_tail_QA=float(np.mean([s['tail_QA_fraction'] for s in arms])),
            mean_tail_dev_LS=float(np.mean([s['tail_dev_LS'] for s in arms]))))
    selected = min(comparison, key=lambda x: (-x['stable_seeds'], -x['mean_tail_QA'],
                                             x['mean_tail_dev_LS'], -x['r1']))
    write(OUTPUT / 'selection.json', dict(comparison=comparison, selected=selected,
          test_opened=False, full_dev_success=selected['stable_seeds'] == 3))
    print('SELECTION ' + json.dumps(selected), flush=True)
    # Closed panel is opened only after the immutable selection record.
    _, cycle = c.reference_data(env.dataset)
    tests = locked_physical_tests(model, env, cycle)
    extra = json.loads((audit.PARENT / 'last_evaluation.json').read_text())['extra_start_mean']
    tests['test_policy_extra'] = audit.panel_histories(extra)
    tests['oracle'] = test_oracle
    tests['real_dev'] = groups['real_dev']
    test_noise = noise_data(tests, tuple(tests), seed=46022)
    np.savez_compressed(OUTPUT / 'test_data.npz', **tests,
                        **{'noisy_' + k: v for k, v in test_noise.items()})
    test_results = []
    for item in summaries:
        if item['r1'] not in (0., selected['r1']):
            continue
        checkpoint = torch.load(OUTPUT / item['name'] / 'last.pt', weights_only=False)
        d = copy.deepcopy(model.discriminator)
        d.load_state_dict(checkpoint['D'])
        scores = {key: audit.raw_scores(d, z, h) for key, h in tests.items()}
        report = score_report(scores)
        robustness = noise_report(d, z, scores, test_noise, tests)
        passed = readiness(report, robustness, tuple(k for k in tests if k.startswith('test_')))
        record = dict(name=item['name'], r1=item['r1'], seed=item['seed'],
                      QA=passed, report=report, robustness=robustness)
        test_results.append(record)
        np.savez_compressed(OUTPUT / item['name'] / 'test_scores.npz', **scores)
    checks = verify_artifacts(summaries, model, z, groups, noisy)
    assert c.parameter_hash(model.policy) == frozen['policy']
    assert c.parameter_hash(lower.policy) == frozen['lower']
    assert c.parameter_hash(model.discriminator) == frozen['D']
    assert c.sha256(PARENT) == frozen['parent']
    assert c.sha256(KD / 'data.npz') == resolved['data_SHA']
    for name, digest in resolved['sources'].items():
        assert c.sha256(ROOT / name) == digest
    figures(summaries, selected['r1'])
    write(OUTPUT / 'summary.json', dict(runs=summaries, comparison=comparison,
          selected=selected, test=test_results, source_and_frozen_hashes_unchanged=True,
          exact_reloaded_score_arrays=checks, total_new_D_updates=sum(s['updates'] for s in summaries),
          fitting_elapsed_s=sum(s['elapsed_s'] for s in summaries), PPO_updates=0))
    hashes = {str(p.relative_to(OUTPUT)): c.sha256(p) for p in OUTPUT.rglob('*')
              if p.is_file() and p.name != 'integrity.json'}
    write(OUTPUT / 'integrity.json', dict(files=hashes, source_and_frozen_hashes_unchanged=True))
    env.close()
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
