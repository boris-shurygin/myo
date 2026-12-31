"""Audit stored common trajectories and matched optimizer budgets offline."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from myo.vertical_joint_ppo import sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path('runs/vertical_joint_ppo'))
    p.add_argument('--reference',type=Path,default=Path(
        'runs/vertical_consistent_narrow_start/consistent_annealed/initial/metadata.json'))
    args = p.parse_args()
    root = args.directory
    plan = json.loads((root/'plan.json').read_text())
    assert plan['sources'] == sources()
    assert hashlib.sha256((root/'runner.py').read_bytes()).hexdigest() == plan['runner_sha256']
    summaries, firsts = {}, {}
    parent = json.loads(args.reference.read_text())
    for branch in plan['branches']:
        directory = root/branch
        summary = json.loads((directory/'summary.json').read_text())
        assert summary['status'] == 'complete_budget' and summary['reload_exact'] == {'mean':True,'sample':True}
        assert summary['sources'] == plan['sources']
        heads = {}
        for level in ('lower','upper'):
            assert summary['initial_hashes'][level] == parent[f'{level}_policy_sha256']
            weights = []
            for checkpoint in ('initial','last'):
                with zipfile.ZipFile(directory/checkpoint/f'{level}.zip') as archive:
                    state = torch.load(io.BytesIO(archive.read('policy.pth')),
                                       map_location='cpu',weights_only=True)
                weights.append(torch.cat([v.flatten() for k,v in state.items() if k.startswith('action_net.')]))
            delta = weights[1]-weights[0]
            assert torch.any(delta != 0)
            heads[level] = dict(weight_delta_rms=float(delta.square().mean().sqrt()),
                                weight_delta_max=float(delta.abs().max()))
        rows = [json.loads(s) for s in (directory/'updates.jsonl').read_text().splitlines()]
        assert len(rows) == 24 and sum(r['native_steps'] for r in rows) == 30720
        updates = dict(lower=0,upper=0)
        rejected = dict(lower=0,upper=0)
        backoffs, checked, timeout_count = 0, 0, 0
        max_log_error = 0.
        exposure = {}
        physical_rows = []
        for row in rows:
            data = dict(np.load(directory/f"rollout_{row['native_total']}.npz"))
            if row['native_total'] == 1280:
                firsts[branch] = data
            traces = data['traces']
            physical_rows.append(traces)
            np.testing.assert_array_equal(traces[:,7:9],data['lower_actions'][:,0])
            raw = traces[:,9].reshape(-1,5)
            expected = raw@(.99**np.arange(5))
            low_reward = traces[:,9]+traces[:,10]
            np.testing.assert_allclose(data['lower_rewards'][:,0],low_reward,atol=2e-7)
            for boot in row['terminal_bootstraps']:
                assert boot['truncated'] and not boot['failed']
                expected[boot['interval']] += boot['upper']
                timeout_count += 1
            np.testing.assert_allclose(data['upper_rewards'][:,0],expected,atol=2e-7)
            for name in ('lower','upper'):
                # Recheck every internal GAE recurrence, including resets.
                rewards = data[f'{name}_rewards'][:,0]
                values = data[f'{name}_values'][:,0]
                adv = data[f'{name}_advantages'][:,0]
                starts = data[f'{name}_episode_starts'][:,0]
                gamma = .99 if name == 'lower' else .99**5
                nonterminal = 1-starts[1:]
                delta = rewards[:-1]+gamma*values[1:]*nonterminal-values[:-1]
                gae = delta+gamma*.95*nonterminal*adv[1:]
                np.testing.assert_allclose(adv[:-1],gae,atol=3e-6,rtol=2e-5)
                np.testing.assert_allclose(data[f'{name}_returns'],
                    data[f'{name}_advantages']+data[f'{name}_values'],atol=0,rtol=0)
                # Every native code stays constant throughout its upper interval.
                max_log_error = max(max_log_error,row['likelihood'][name]['max_log_error'])
                if name in row['updates']:
                    update = row['updates'][name]
                    updates[name] += update['accepted_steps']
                    rejected[name] += len(update['rejected_kl'])
                    backoffs += int('backoff_to' in update)
                    assert update['max_accepted_kl'] <= .03
                else:
                    assert row['policy_after'][name] == row['hashes'][name]
            codes = data['lower_observations'][:,0,12:20].reshape(-1,5,8)
            np.testing.assert_array_equal(codes,np.repeat(codes[:,:1],5,axis=1))
            for task,count in row['exposure'].items():
                exposure[task] = exposure.get(task,0)+count
            checked += len(traces)
        assert updates == summary['accepted_updates']
        # Consecutive whole 6-s train episodes, including across PPO cutoffs.
        traces = np.concatenate(physical_rows)
        episodes = []
        for i in range(len(traces)//300):
            a = traces[i*300:(i+1)*300]
            assert abs(a[0,2]-.02) < 1e-8 and abs(a[-1,2]-6.) < 1e-8
            case = i % 8
            valid = a[:,2] >= (1.4 if case >= 4 else .4)
            good = (abs(a[:,3]-a[:,5]) <= .002) & (abs(a[:,4]-a[:,6]) <= .01)
            fraction = float(good[valid].mean())
            episodes.append(dict(case=case,passed=fraction >= .9,fraction=fraction))
        outcomes = {str(k):dict(passed=sum(e['passed'] for e in episodes if e['case'] == k),
            total=sum(e['case'] == k for e in episodes),
            best_fraction=max(e['fraction'] for e in episodes if e['case'] == k)) for k in range(8)}
        summaries[branch] = dict(checked_native_steps=checked,accepted_updates=updates,
            rejected_updates=rejected,backoffs=backoffs,physical_timeouts=timeout_count,
            max_log_error=max_log_error,exposure=exposure,actor_head_changes=heads,
            initial_hashes=summary['initial_hashes'],training_case_outcomes=outcomes)
    branches = plan['branches']
    reference = firsts[branches[0]]
    for branch in branches[1:]:
        assert summaries[branch]['initial_hashes'] == summaries[branches[0]]['initial_hashes']
        for name in reference:
            np.testing.assert_array_equal(reference[name],firsts[branch][name])
    result = dict(branches=summaries,first_rollout_identical=True,reference_initial_identical=True,
        note='Internal GAE recurrences checked; cutoff bootstrap is covered by runtime regression tests')
    (root/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
