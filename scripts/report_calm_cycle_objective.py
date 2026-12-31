"""Report native objective audit, verify runtime scores, add ideal-reference control.

Analytic histories are D-only positive controls, never physical rollouts. They
separate imperfect tracking by the reference producer from reward ambiguity.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import SCALES
from myo.vertical_calm_gate import load_gate
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash
from audit_calm_cycle_objective import (ALIGNMENTS, VARIANTS, causal_histories, score_histories,
                                         reward_stats, masks_for)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--controller', type=Path, default=Path('runs/calm_exploration/calibrated_gate_32k/last.zip'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = json.loads((args.audit/'summary.json').read_text())
    if summary['status'] != 'complete':
        raise ValueError('Audit is incomplete')
    if summary['source_sha256'] != hashlib.sha256(Path(__file__).with_name('audit_calm_cycle_objective.py').read_bytes()).hexdigest():
        raise ValueError('Audit source differs from recorded provenance')
    torch.set_num_threads(1)
    model, env, metadata = load_gate(args.controller)
    if metadata['checkpoint_sha256'] != summary['controller_sha256']:
        raise ValueError('D checkpoint differs from the audited one')
    hashes = parameter_hash(model.policy), parameter_hash(model.discriminator)
    raw = np.load(args.audit/'traces.npz')
    baselines = []; comparisons = []; runtime_errors = []; returns = []
    for i, episode in enumerate(summary['episodes']):
        task = Task(**episode['task'])
        times = raw[f'{i}_times']
        desired, masks = masks_for(task, times)
        qv = np.array([task.reference(float(t)) for t in np.r_[0., times]])
        ideal_history = (causal_histories(qv)/SCALES).reshape(-1, 20)
        for alignment in ALIGNMENTS:
            reference = raw[f'{i}_{alignment}_reference']
            codes = raw[f'{i}_{alignment}_codes']
            with torch.no_grad():
                reconstructed = model.policy.mlp_extractor.encoder(torch.tensor(reference)).numpy()
            np.testing.assert_allclose(codes, reconstructed, atol=1e-7, rtol=1e-6)
            for variant in VARIANTS:
                history = (causal_histories(raw[f'{i}_{variant}_qv'])/SCALES).reshape(-1, 20)
                reward = raw[f'{i}_{alignment}_{variant}_rewards']
                for index in (0, 9, 10, 99, 100, 299, 599):
                    runtime = model.style_reward(history[index], reference[index])
                    # float32 batched GEMM and batch-one runtime accumulate
                    # differently. Bound and report absolute score error.
                    runtime_errors.append(abs(float(reward[index])-runtime))
            logits, rewards = score_histories(model, ideal_history, codes)
            row = dict(task=task.name, split=episode['split'], alignment=alignment,
                regions={region:reward_stats(rewards, logits, mask) for region, mask in masks.items()},
                discounted_return=float(np.sum(rewards*.99**np.arange(len(rewards)))))
            baselines.append(row)
    for alignment in ALIGNMENTS:
        for region in ('complete_cycles', 'active', 'allowed_pause', 'braking'):
            for variant in ('full', 'half', 'hold_center'):
                good = np.array([b['regions'][region]['reward_mean'] for b in baselines if b['alignment'] == alignment])
                observed = np.array([e['scores'][alignment][variant]['regions'][region]['reward_mean'] for e in summary['episodes']])
                comparisons.append(dict(alignment=alignment, region=region, native_variant=variant,
                    tasks=len(good), ideal_above_native=int(np.sum(good > observed+1e-6)),
                    ideal_mean=float(good.mean()), native_mean=float(observed.mean()),
                    reward_margin_mean=float((good-observed).mean())))
        for region in ('all', 'complete_cycles', 'first_cycle', 'second_cycle'):
            for variant in VARIANTS[1:]:
                full_returns, other_returns = [], []
                for i in range(len(summary['episodes'])):
                    mask = raw[f'{i}_mask_{region}']
                    ticks = np.flatnonzero(mask)
                    # Keep physical time in the discount, never compress out
                    # selected-off frames or restart discount every active run.
                    weights = .99**(ticks-ticks[0])
                    full_returns.append(float(np.sum(raw[f'{i}_{alignment}_full_rewards'][mask]*weights)))
                    other_returns.append(float(np.sum(raw[f'{i}_{alignment}_{variant}_rewards'][mask]*weights)))
                good, bad = np.array(full_returns), np.array(other_returns)
                returns.append(dict(alignment=alignment, region=region, variant=variant,
                    full_above_variant=int(np.sum(good > bad+1e-6)), tasks=len(good),
                    full_return_mean=float(good.mean()), variant_return_mean=float(bad.mean()),
                    paired_return_margin_mean=float((good-bad).mean())))
    assert hashes == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    if max(runtime_errors) > 1e-4:
        raise AssertionError(f'Batched/runtime reward mismatch: {max(runtime_errors)}')
    args.output.mkdir(parents=True)
    for filename, rows in (('paired_rewards.csv', summary['aggregate']), ('ideal_comparison.csv', comparisons),
                           ('discounted_returns.csv', returns)):
        with (args.output/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    write_json(args.output/'report.json', dict(controller_sha256=metadata['checkpoint_sha256'],
        trace_sha256=hashlib.sha256((args.audit/'traces.npz').read_bytes()).hexdigest(),
        runtime_score_checks=len(runtime_errors), runtime_score_max_abs_error=max(runtime_errors),
        runtime_score_mean_abs_error=float(np.mean(runtime_errors)),
        reconstructed_codes_match=True, weights_unchanged=True,
        ideal_baselines=baselines, ideal_comparisons=comparisons,
        discounted_returns=returns,
        note='Ideal controls are analytic q/v inputs for D only, not physical counterfactuals or training data'))
    print(json.dumps(dict(runtime_score_checks=len(runtime_errors), runtime_score_max_abs_error=max(runtime_errors), weights_unchanged=True,
                          ideal_active=[r for r in comparisons if r['region'] == 'active'])), flush=True)
    raw.close(); model.get_env().close()


if __name__ == '__main__':
    main()
