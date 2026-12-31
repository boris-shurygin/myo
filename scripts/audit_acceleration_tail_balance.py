"""Read-only phase balance of recorded native rewards; no PPO or physics updates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def paired_summary(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    se = float(values.std(ddof=1)/np.sqrt(len(values)))
    return dict(mean=mean, standard_error=se,
                interval95=[mean-1.96*se, mean+1.96*se])


def phase_masks(times, *, start_s=.2, end_s=.7):
    # Rows describe intervals ENDING at times. The interval ending at .2 s
    # belongs to preparation, not to the subsequent acceleration profile.
    return dict(pre=times <= start_s+1e-8,
                movement=(times > start_s+1e-8)&(times <= end_s+1e-8),
                tail=times > end_s+1e-8)


def run(args):
    source = json.loads(args.trajectories.read_text())
    if hashlib.sha256(Path(source['checkpoint']).read_bytes()).hexdigest() != source['sha256']:
        raise ValueError('Recorded checkpoint identity does not match the saved archive')
    arrays = {}
    for name, candidate in source['candidates'].items():
        if any(case['failed'] for case in candidate['cases']):
            raise ValueError('Duration comparison requires full successful physical episodes')
        arrays[name] = np.asarray([case['samples'] for case in candidate['cases']], dtype=float)
    times = arrays['policy'][0, :, 0]
    if not np.allclose(times, .02*np.arange(1, 101), atol=1e-10, rtol=0):
        raise ValueError('Expected the original 100 intervals of 20 ms')
    for values in arrays.values():
        if values.shape != arrays['policy'].shape:
            raise ValueError('Unmatched episode panels')
        np.testing.assert_allclose(values[:, :, 0], np.broadcast_to(times, values.shape[:2]),
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(values[:, :, 4], arrays['policy'][:, :, 4], atol=1e-10, rtol=0)
    masks = phase_masks(times)
    np.testing.assert_equal(sum(masks.values()), np.ones(len(times), dtype=int))
    discount = args.gamma**np.arange(len(times))
    balanced = np.ones(len(times))
    # Preserve pre-roll and total undiscounted weight. Movement and tail each
    # receive half of the remaining mass; discounting is applied afterwards.
    for phase in ('movement', 'tail'):
        balanced[masks[phase]] = (1-masks['pre'].mean())/2/masks[phase].mean()
    candidates = {}
    rewards = {}
    for name, rows in arrays.items():
        rewards[name] = rows[:, :, -1]
        native_return = (rewards[name]*discount).sum(axis=1)
        np.testing.assert_allclose(native_return,
            [case['discounted_return'] for case in source['candidates'][name]['cases']],
            atol=1e-4, rtol=0)
        candidates[name] = dict(
            discounted_return=paired_summary(native_return),
            mean_episode_active_nrmse=float(np.mean([
                case['active_nrmse'] for case in source['candidates'][name]['cases']])),
            phases={phase: dict(
                mean_reward=float(rewards[name][:, mask].mean()),
                discounted_return=paired_summary((rewards[name][:, mask]*discount[mask]).sum(axis=1)),
                acceleration_rmse_m_s2=float(np.sqrt(np.mean(
                    (rows[:, mask, 3]-rows[:, mask, 4])**2))))
                for phase, mask in masks.items()})
    comparisons = {}
    for left, right in (('teacher_1', 'policy'), ('teacher_1', 'teacher_0.5'),
                        ('teacher_0.5', 'policy'), ('teacher_1', 'preload')):
        delta = (rewards[left]-rewards[right])*discount
        before_tail = float(delta[:, ~masks['tail']].sum(axis=1).mean())
        tail = float(delta[:, masks['tail']].sum(axis=1).mean())
        crossing = None if tail == 0 else -before_tail/tail
        comparisons[left+'-minus-'+right] = dict(
            native=paired_summary(delta.sum(axis=1)),
            equal_movement_tail_mass=paired_summary((delta*balanced).sum(axis=1)),
            phases={phase: paired_summary(delta[:, mask].sum(axis=1))
                    for phase, mask in masks.items()},
            tail_multiplier={str(weight): paired_summary(
                delta[:, ~masks['tail']].sum(axis=1)+weight*delta[:, masks['tail']].sum(axis=1))
                for weight in (0., .25, .5, 1.)},
            mean_gap_zero_tail_multiplier=crossing,
            nonnegative_tail_multiplier_can_reverse_mean=crossing is not None and crossing >= 0,
            prefix={str(end): paired_summary(delta[:, times <= end+1e-8].sum(axis=1))
                    for end in (.7, 1., 1.3, 1.5, 2.)})
    result = dict(
        trajectories=str(args.trajectories),
        trajectories_sha256=hashlib.sha256(args.trajectories.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoint=source['checkpoint'], checkpoint_sha256=source['sha256'],
        seed_start=source['seed_start'], episodes_per_candidate=source['seeds'], gamma=args.gamma,
        phase_intervals={name: int(mask.sum()) for name, mask in masks.items()},
        phase_duration_s={name: float(mask.sum()*.02) for name, mask in masks.items()},
        balanced_phase_weights={name: float(balanced[mask][0]) for name, mask in masks.items()},
        candidates=candidates, comparisons=comparisons,
        note='Offline reward reweighting on fixed trajectories, without critic bootstrap, '
             'new rollouts, network updates or q/v target metrics. Approximate paired '
             '95% intervals describe this seed panel, not variability between training runs.')
    with args.output.open('x') as file:
        file.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output), phases=result['phase_duration_s'],
                         comparisons=comparisons), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectories', type=Path, default=Path(
        'runs/acceleration_single/full_seed0/reward_holdout_final_seed801.json'))
    parser.add_argument('--gamma', type=float, default=.99)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
