"""Native lambda intervention, GAE recurrence and exact next-update resume checks."""
from dataclasses import asdict, is_dataclass
import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch

from myo import vertical_kinematic_lambda as n
from myo.kinematic_reward_audit import rollout_gae
from train_kinematic_lambda import check_initial


def digest(value):
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            visit(x.detach().cpu().numpy())
        elif isinstance(x, np.ndarray):
            h.update(str((x.dtype, x.shape)).encode()); h.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                visit(k); visit(x[k])
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        elif is_dataclass(x):
            visit(asdict(x))
        elif hasattr(x, '__dict__'):
            h.update(type(x).__qualname__.encode()); visit(vars(x))
        else:
            h.update(repr(x).encode())
        h.update(b'\0')
    visit(value)
    return h.hexdigest()


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    out = n.ROOT/'runs/kinematic_lambda/KL01/preflight'
    out.mkdir(parents=True, exist_ok=True)
    lower, identity = n.load_lower()
    results, initial_fingerprints, physical_rollouts = {}, [], []
    for variant, lam in n.VARIANTS.items():
        model, env, _ = n.parent.load(n.PARENT, lower, identity, resume=True)
        fingerprints = dict(policy=n.parameter_hash(model.policy), D=n.parameter_hash(model.discriminator),
            optimizer=digest(model.policy.optimizer.state_dict()), D_optimizer=digest(model.disc_optimizer.state_dict()),
            V=digest(model.policy.value_net.state_dict()),
            physical=digest(env.snapshot()), rng=digest((torch.get_rng_state(), np.random.get_state())))
        n.configure_lambda(model, variant)
        assert digest(model.policy.optimizer.state_dict()) == fingerprints['optimizer']
        initial = n.evaluate_monitor(model, env.dataset, lower, identity)
        check_initial(initial)
        initial_fingerprints.append(fingerprints)
        checkpoint = out/f'{variant}.zip'
        n.save(model, env, checkpoint)
        captured = {}
        original_compute = model.rollout_buffer.compute_returns_and_advantage
        def compute(last_values, dones):
            captured.update(last_v=float(last_values.flatten()[0]), done=bool(dones[0]))
            return original_compute(last_values, dones)
        with patch.object(model.rollout_buffer, 'compute_returns_and_advantage', side_effect=compute):
            model.learn(1024, reset_num_timesteps=False)
        b = model.rollout_buffer
        independent = rollout_gae(b.rewards, b.values, b.episode_starts, captured['last_v'], captured['done'], gamma=.99, lam=lam)
        np.testing.assert_allclose(b.advantages.ravel(), independent, atol=3e-4, rtol=2e-5)
        max_error = float(np.max(np.abs(b.advantages.ravel()-independent)))
        telescoping_error = None
        if lam == 1:
            r, v, starts = b.rewards.ravel(), b.values.ravel(), b.episode_starts.ravel()
            errors = []
            for t in range(len(r)):
                end = next((j for j in range(t+1, len(r)) if starts[j]), len(r))
                tail = captured['last_v']*(not captured['done']) if end == len(r) else 0.
                target = sum(.99**(j-t)*float(r[j]) for j in range(t, end))+.99**(end-t)*tail-float(v[t])
                errors.append(abs(float(b.advantages.ravel()[t])-target))
            telescoping_error = max(errors)
            np.testing.assert_allclose(b.advantages.ravel(), independent, atol=3e-4, rtol=2e-5)
            assert telescoping_error < .005
        arrays = {key:getattr(b, key).copy() for key in ('observations', 'actions', 'rewards', 'advantages', 'returns', 'values', 'log_probs')}
        physical_rollouts.append({key:arrays[key] for key in ('observations', 'actions', 'rewards', 'values', 'log_probs')})
        expected = n.parameter_hash(model.policy), n.parameter_hash(model.discriminator)
        physical = env.physical.state().copy()
        optimizer = digest(model.policy.optimizer.state_dict())
        restored, other, _ = n.load(checkpoint, lower, identity, resume=True)
        assert n.parameter_hash(restored.policy) == fingerprints['policy']
        assert digest(restored.policy.optimizer.state_dict()) == fingerprints['optimizer']
        restored.learn(1024, reset_num_timesteps=False)
        assert (n.parameter_hash(restored.policy), n.parameter_hash(restored.discriminator)) == expected
        assert digest(restored.policy.optimizer.state_dict()) == optimizer
        for key, arr in arrays.items():
            np.testing.assert_array_equal(getattr(restored.rollout_buffer, key), arr)
        np.testing.assert_array_equal(other.physical.state(), physical)
        results[variant] = dict(initial_fingerprints=fingerprints, initial_M32=initial['mean_profile_mse'],
            initial_native_cases=initial['total'], independent_GAE_max_error=max_error,
            lambda1_telescoping_max_error=telescoping_error, exact_resume=True,
            next_policy_sha256=expected[0], next_D_sha256=expected[1], next_update=model.last_audit)
        print(variant, json.dumps(results[variant]), flush=True)
        env.close(); other.close()
    assert initial_fingerprints[0] == initial_fingerprints[1]
    for key in physical_rollouts[0]:
        np.testing.assert_array_equal(physical_rollouts[0][key], physical_rollouts[1][key])
    assert results['lambda095']['next_policy_sha256'] != results['lambda1']['next_policy_sha256']
    assert n.sha256(n.PARENT) == n.PARENT_SHA
    assert n.parameter_hash(lower.policy) == identity['policy_sha256']
    report = dict(variants=results, equal_initial_state=True, equal_first_native_rollout=True,
                  only_advantages_returns_and_update_differ=True, parent_lower_unchanged=True)
    (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
