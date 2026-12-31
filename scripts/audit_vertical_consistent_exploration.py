"""Read-only provenance, actual motor width, and matched-rollout checks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo.vertical_consistent_exploration import evaluate, load_pair, prior_distribution
from myo.vertical_motion_ppo import parameter_hash


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SampledUpper:
    """Evaluation-only adapter: explicitly sample the unchanged upper Beta."""
    def __init__(self, upper):
        self.upper = upper
        self.executor_bundle = upper.executor_bundle

    def predict(self, observations, deterministic=True):
        return self.upper.predict(observations, deterministic=False)


def main(args):
    torch.set_num_threads(1)
    plan = json.loads((args.root/'plan.json').read_text())
    assert sha(args.root/'runner.py') == plan['runner_sha256']
    assert sha(args.data/'dataset.npz') == plan['data_sha256']
    assert sha(args.data/'critic_warm.pt') == plan['critic_sha256']
    for name, digest in plan['sources'].items():
        assert sha(Path('src/myo')/name) == digest
    x = torch.tensor(np.load(args.data/'dataset.npz')['observations'][::7])
    output = dict(plan=plan, audit_sha256=sha(__file__), policies={})
    native_steps = 0
    first_hash = None
    reference = None
    for branch in plan['branches']:
        directory = args.root/branch
        summary = json.loads((directory/'summary.json').read_text())
        assert summary['status'] == 'complete_budget' and all(summary['reload_exact'].values())
        assert summary['native_steps'] == plan['budget_native_per_branch']
        native_steps += summary['native_steps']
        if first_hash is None:
            first_hash = summary['first_lower_hashes']
        assert first_hash == summary['first_lower_hashes']
        snapshots = {}
        for snapshot in ('initial', 'stage1_upper', 'stage2_upper', 'stage3_upper'):
            upper, lower, env = load_pair(directory/snapshot)
            before = parameter_hash(lower.policy), parameter_hash(upper.policy)
            with torch.no_grad():
                dist = lower.policy.get_distribution(x).distribution
                prior = prior_distribution(lower, x)
                if reference is None:
                    reference = torch.distributions.Beta(prior.concentration1.clone(), prior.concentration0.clone())
                snapshots[snapshot] = dict(concentration=lower.policy.concentration,
                    mean=dist.mean.mean(0).tolist(), std=dist.stddev.mean(0).tolist(),
                    mean_abs_change=float((dist.mean-reference.mean).abs().mean()),
                    prior_kl=float(torch.distributions.kl_divergence(reference, prior).sum(-1).mean()))
            assert before == (parameter_hash(lower.policy), parameter_hash(upper.policy))
            env.close()
        rows = [json.loads(line) for line in (directory/'updates.jsonl').read_text().splitlines()]
        accepted = {phase:sum(r['accepted_steps'] for r in rows if r['phase']==phase)
                    for phase in ('lower', 'upper')}
        exposure = {phase:{} for phase in ('lower','upper')}
        for line in (directory/'task_exposure.jsonl').read_text().splitlines():
            r = json.loads(line)
            for task, steps in r['native_by_task'].items():
                exposure[r['phase']][task] = exposure[r['phase']].get(task,0)+steps
        assert sum(exposure['lower'].values()) == 10240
        assert sum(exposure['upper'].values()) == 20480
        output['policies'][branch] = dict(snapshots=snapshots, accepted=accepted,
            backoffs=[r for r in rows if 'backoff_to' in r], exposure=exposure,
            final={k:{a:b for a,b in v.items() if a!='cases'} for k,v in summary['final'].items()},
            old9_mean_rmse_m=summary['old9_mean']['position_rmse_m'])
        print('audit',branch,'complete',flush=True)
    first = args.root/plan['branches'][0]
    keys = ('observations','actions','rewards','values','advantages','returns','log_probs','episode_starts')
    for step in (1024,2048,3072,4096):
        with np.load(first/f'lower_{step}.npz') as ref:
            for branch in plan['branches'][1:]:
                with np.load(args.root/branch/f'lower_{step}.npz') as other:
                    for key in keys:
                        assert np.array_equal(ref[key], other[key]), (branch, step, key)
    a = args.root/'consistent_constant'
    b = args.root/'consistent_annealed'
    if a.exists() and b.exists():
        aa = json.loads((a/'stage1_upper/metadata.json').read_text())
        bb = json.loads((b/'stage1_upper/metadata.json').read_text())
        for key in ('upper_policy_sha256','lower_policy_sha256'):
            assert aa[key] == bb[key]
        for step in (123904,124928):
            with np.load(a/f'upper_{step}.npz') as ref, np.load(b/f'upper_{step}.npz') as other:
                for key in keys:
                    assert np.array_equal(ref[key],other[key]), ('stage1 upper',step,key)
        output['consistent_first_stage_identical'] = True
    output.update(first_four_rollouts_identical=True if len(plan['branches'])>1 else None, total_native_steps=native_steps,
                  no_weight_changes=True)
    if args.upper_sampling:
        output['sampled_upper_probe'] = {}
        for name,path in [('initial',first/'initial'),
                          ('annealed',args.root/'consistent_annealed/last')]:
            upper,lower,env = load_pair(path)
            before = parameter_hash(upper.policy),parameter_hash(lower.policy)
            output['sampled_upper_probe'][name] = {}
            for sampled in (False,True):
                result = evaluate(SampledUpper(upper),lower,sampled=sampled,seeds=(33000,33001,33002))
                result['sampled_upper'] = True
                output['sampled_upper_probe'][name]['sample_lower' if sampled else 'mean_lower'] = result
            assert before == (parameter_hash(upper.policy),parameter_hash(lower.policy))
            env.close()
            print('sampled upper',name,{k:{a:b for a,b in v.items() if a!='cases'}
                  for k,v in output['sampled_upper_probe'][name].items()},flush=True)
    (args.root/'audit.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('Verified',len(plan['branches']),'branches,',native_steps,'native steps; matched prefix',
          output['first_four_rollouts_identical'])
    for branch,r in output['policies'].items():
        print(branch, 'std', [s['std'] for s in r['snapshots'].values()], 'accepted',r['accepted'],
              'backoffs',len(r['backoffs']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/vertical_consistent_exploration'))
    p.add_argument('--data', type=Path, default=Path('runs/vertical_adaptation_study'))
    p.add_argument('--upper-sampling', action='store_true')
    main(p.parse_args())
