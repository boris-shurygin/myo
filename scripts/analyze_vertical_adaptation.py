"""Read-only communication, credit and native counterfactual diagnostics."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from myo.compact_velocity_reward import load_velocity_compact
from myo.vertical_adaptation_study import StudySettings, StudyPPO, make_study
from myo.vertical_calm_value import critic_parameter
from myo.vertical_alternating import make_lower
from myo.vertical_calm_compact import compact_tasks
from myo.vertical_motion_ppo import parameter_hash


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def main(args):
    data = dict(np.load(args.root/'dataset.npz'))
    mask = data['split'] == 'train'
    x = data['observations'].astype(float)
    # q in state12 is divided by.1; desired q by.05.
    y = x[:, 20]*.05-x[:, 0]*.1
    communication = {}
    for size in (12, 20):
        z = x[:, :size]
        mean, scale = z[mask].mean(0), np.maximum(z[mask].std(0), 1e-5)
        z = np.c_[(z-mean)/scale, np.ones(len(z))]
        weight = np.linalg.solve(z[mask].T@z[mask]+1e-3*np.eye(size+1), z[mask].T@y[mask])
        error = z[~mask]@weight-y[~mask]
        communication[str(size)] = dict(rmse_mm=float(np.sqrt(np.mean(error**2))*1000),
            r2=float(1-np.mean(error**2)/np.var(y[~mask])))
    # The first actor rollout must be identical across calibrated critics.
    # Only timeout bootstrap additions to rewards are allowed to differ.
    credit = {}
    for name in ('constant', 'warm', 'fast_critic'):
        a = dict(np.load(args.root/'screen/cold/lower_1024.npz'))
        b = dict(np.load(args.root/f'screen/{name}/lower_1024.npz'))
        start = a['episode_starts'].ravel()
        ordinary = ~np.r_[start[1:].astype(bool), False]
        adv_a, adv_b = a['advantages'].ravel(), b['advantages'].ravel()
        na = (adv_a-adv_a.mean())/adv_a.std()
        nb = (adv_b-adv_b.mean())/adv_b.std()
        credit[name] = dict(actions_identical=bool(np.array_equal(a['actions'], b['actions'])),
            observations_identical=bool(np.array_equal(a['observations'], b['observations'])),
            ordinary_rewards_identical=bool(np.array_equal(a['rewards'].ravel()[ordinary], b['rewards'].ravel()[ordinary])),
            raw_adv_mean=[float(adv_a.mean()), float(adv_b.mean())],
            raw_adv_std=[float(adv_a.std()), float(adv_b.std())],
            centered_sign_agreement=float(np.mean((na>0)==(nb>0))),
            rank_correlation=float(np.corrcoef(rank(na), rank(nb))[0, 1]),
            old_value_mean=[float(a['values'].mean()), float(b['values'].mean())])
    write(args.root/'communication_credit.json', dict(communication=communication, credit=credit))
    gradient_terms = {}
    for name in ('cold', 'constant', 'warm'):
        b = dict(np.load(args.root/f'screen/{name}/lower_1024.npz'))
        x = torch.tensor(b['observations'].reshape(-1, 23))
        action = torch.tensor(b['actions'].reshape(-1, 2))
        advantage = torch.tensor(b['advantages'].ravel())
        old_log = torch.tensor(b['log_probs'].ravel())
        target = torch.tensor(b['returns'].ravel())
        index = np.random.RandomState(90000).permutation(len(x))[:128]
        rows = []
        for term in ('actor', 'entropy', 'actor_entropy', 'full', 'value'):
            model = StudyPPO.load(args.root/f'screen/{name}/initial/lower.zip', device='cpu')
            model.policy.value_net.update(b['returns'], model.policy)
            with torch.no_grad():
                before = model.policy.get_distribution(x[::7]).mode().clone()
            values, lp, entropy = model.policy.evaluate_actions(x[index], action[index])
            adv = advantage[index]
            adv = (adv-adv.mean())/(adv.std()+1e-8)
            actor_loss = -(adv*(lp-old_log[index]).exp()).mean()
            value_loss = model.vf_coef*((values.flatten()-target[index])/float(model.policy.value_net.scale)).square().mean()
            entropy_loss = -model.ent_coef*entropy.mean()
            losses = dict(actor=actor_loss, entropy=entropy_loss, actor_entropy=actor_loss+entropy_loss,
                          value=value_loss, full=actor_loss+entropy_loss+value_loss)
            model.policy.optimizer.zero_grad(set_to_none=True)
            losses[term].backward()
            grouped = {'actor': 0., 'critic': 0.}
            for key, p in model.policy.named_parameters():
                if p.grad is not None:
                    grouped['critic' if critic_parameter(key) else 'actor'] += float(p.grad.square().sum())
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), .5)
            model.policy.optimizer.step()
            with torch.no_grad():
                after = model.policy.get_distribution(x[::7]).mode()
            rows.append(dict(term=term, actor_grad_norm=grouped['actor']**.5,
                critic_grad_norm=grouped['critic']**.5,
                mean_excitation_change=(after-before).mean(0).tolist()))
        gradient_terms[name] = rows
    write(args.root/'gradient_terms.json', dict(results=gradient_terms,
        scope='Initial local first-minibatch optimizer probes, not full training ablations; no exact-KL acceptance claim'))
    if args.skip_native:
        return
    upper, original, _ = load_velocity_compact(args.parent)
    lower, env = make_lower(upper.executor_bundle, upper.policy)
    warm, warm_env = make_study(upper.executor_bundle, upper.policy, StudySettings(calibration='warm'), data)
    weights = warm.policy.state_dict()
    weights.update(torch.load(args.root/'critic_warm.pt', weights_only=True))
    warm.policy.load_state_dict(weights)
    frozen = parameter_hash(upper.policy), parameter_hash(lower.policy), parameter_hash(warm.policy)
    bank = compact_tasks('train')
    cases = [(bank[7], .42), (bank[7], .8), (bank[5], .6), (bank[4], .6),
             (bank[1], 2.), (bank[6], .8)]
    results = []
    for task, time_s in cases:
        obs, _ = env.reset(options={'task': asdict(task)})
        while env.rig.physical.time < time_s-1e-9:
            action, _ = lower.predict(obs, deterministic=True)
            obs, _, _, _, _ = env.step(action)
        saved = copy.deepcopy(env.rig.snapshot()), env.code.copy(), env.remaining
        with torch.no_grad():
            d = lower.policy.get_distribution(torch.tensor(obs[None])).distribution
            mean, std = d.mean.numpy()[0], d.stddev.numpy()[0]
        candidates = {'mean': mean, 'top_plus': mean+std*np.array([3., 0.]),
            'top_minus': mean-std*np.array([3., 0.]), 'bottom_plus': mean+std*np.array([0., 3.]),
            'bottom_minus': mean-std*np.array([0., 3.]),
            'opposed_up': mean+std*np.array([3., -3.]),
            'opposed_down': mean+std*np.array([-3., 3.])}
        for burst in (1, 5):
            probes = []
            for name, first in candidates.items():
                env.rig.restore(copy.deepcopy(saved[0])); env.code = saved[1].copy(); env.remaining = saved[2]
                obs = np.r_[env.rig.state_observation(), env.code,
                    np.array(task.reference(env.rig.physical.time))/np.array([.05,.1]), env.remaining/5].astype(np.float32)
                rewards, states, qv = [], [obs], []
                parts = []
                for step in range(100):
                    action = np.clip(first, 0., 1.) if step < burst else lower.predict(obs, deterministic=True)[0]
                    obs, r, failed, _, info = env.step(action)
                    if failed:
                        raise RuntimeError('Counterfactual left workspace')
                    rewards.append(r); states.append(obs); qv.append([env.rig.physical.position,env.rig.physical.velocity])
                    parts.append([info['reward_components'][key] for key in ('position','velocity','effort','command_change')])
                with torch.no_grad():
                    values = warm.policy.predict_values(torch.tensor(np.asarray(states))).flatten().numpy()
                def gae(v):
                    result = 0.
                    for i in range(len(rewards)-1, -1, -1):
                        result = rewards[i]+.99*v[i+1]-v[i]+.99*.95*result
                    return float(result)
                discount = .99**np.arange(len(rewards))
                probes.append(dict(candidate=name, excitation=first.tolist(),
                    finite_return=float(np.dot(discount, rewards)),
                    discounted_parts=(discount@np.asarray(parts)*.1).tolist(),
                    cold_gae=gae(np.zeros(len(states))), warm_gae=gae(values),
                    qv_first_two=qv[:2], final_error_m=float(env.rig.physical.position-task.reference(env.rig.physical.time)[0])))
            # The transport delay preserves the first40ms physical motion.
            for probe in probes[1:]:
                np.testing.assert_array_equal(probe['qv_first_two'], probes[0]['qv_first_two'])
            r = np.array([p['finite_return'] for p in probes])
            results.append(dict(task=asdict(task), time_s=time_s, burst_steps=burst, probes=probes,
                return_range=float(np.ptp(r)),
                cold_rank=float(np.corrcoef(rank(r),rank([p['cold_gae'] for p in probes]))[0,1]),
                warm_rank=float(np.corrcoef(rank(r),rank([p['warm_gae'] for p in probes]))[0,1])))
        print('counterfactual', task.name, time_s, flush=True)
    assert frozen == (parameter_hash(upper.policy), parameter_hash(lower.policy), parameter_hash(warm.policy))
    write(args.root/'native_credit.json', dict(cases=results, native_steps=12*7*100,
        scope='Finite2s return, not an exact infinite-horizon Q; frozen feedback after first1 or5 actions'))
    original.close(); env.close(); warm_env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/vertical_adaptation_study'))
    p.add_argument('--parent', type=Path, default=Path('runs/calm_staged_upper/position_focused_lr/best.zip'))
    p.add_argument('--skip-native', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    main(args)
