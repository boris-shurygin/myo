"""Native initial-behavior and exact-resume checks before KCN01 motor training."""
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_kinematic_code_norm as n
from train_kinematic_code_normalization import check_initial


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    output = n.ROOT/'runs/kinematic_code_normalization/KCN01/preflight'
    output.mkdir(parents=True, exist_ok=True)
    lower, identity = n.load_lower()
    results = {}
    for variant in ('raw', 'standardized'):
        model, env, _ = n.parent.load(n.PARENT, lower, identity, resume=True)
        errors = n.install_normalization(model, variant)
        initial = n.evaluate_monitor(model, env.dataset, lower, identity)
        check_initial(initial)
        checkpoint = output/f'{variant}.zip'
        n.save(model, env, checkpoint)
        initial_policy, initial_D = n.parameter_hash(model.policy), n.parameter_hash(model.discriminator)
        stats = n.code_statistics(model)
        model.learn(1024, reset_num_timesteps=False)
        expected = n.parameter_hash(model.policy)
        expected_D = n.parameter_hash(model.discriminator)
        arrays = {key:getattr(model.rollout_buffer, key).copy() for key in ('observations', 'actions', 'rewards', 'advantages', 'returns', 'values', 'log_probs')}
        physical = env.physical.state().copy()
        audit = model.last_audit
        restored, other, _ = n.load(checkpoint, lower, identity, resume=True)
        assert n.parameter_hash(restored.policy) == initial_policy
        assert n.parameter_hash(restored.discriminator) == initial_D
        restored.learn(1024, reset_num_timesteps=False)
        assert n.parameter_hash(restored.policy) == expected
        assert n.parameter_hash(restored.discriminator) == expected_D
        for key, arr in arrays.items():
            np.testing.assert_array_equal(getattr(restored.rollout_buffer, key), arr)
        np.testing.assert_array_equal(other.physical.state(), physical)
        # External unit-code API must process the code exactly once.
        obs = restored._last_obs[0]
        with torch.no_grad():
            code = restored.policy.mlp_extractor.encode(torch.as_tensor(obs[None]))[0].numpy()
        unit, _ = restored.predict(obs, deterministic=True)
        np.testing.assert_array_equal(n.task_from_code(restored, obs[:18], code),
                                      n.TARGET_CENTER+(2*unit-1)*n.TARGET_SCALE)
        results[variant] = dict(initial_function_max_error=errors,
            initial_M32=initial['mean_profile_mse'], native_panel_cases=initial['total'],
            code_statistics=stats, next_policy_sha256=expected, next_D_sha256=expected_D,
            next_update=audit, exact_resume=True, external_code_api_exact=True)
        print(variant, json.dumps(results[variant]), flush=True)
        env.close(); other.close()
    assert n.sha256(n.PARENT) == n.PARENT_SHA
    assert n.parameter_hash(lower.policy) == identity['policy_sha256']
    (output/'result.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
