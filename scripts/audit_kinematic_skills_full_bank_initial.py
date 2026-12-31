"""Check native parent replay and exact next PPO/D update on disposable copies."""
import copy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_kinematic_skills_full_bank as f


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    run = f.ROOT/'runs/kinematic_skills/fullbank_preflight'
    run.mkdir(parents=True, exist_ok=True)
    path = f.ROOT/'runs/kinematic_skills/direct1/last.zip'
    lower, identity = f.load_lower()
    model, env, meta = f.parent.load(path, lower, identity, resume=True)
    initial = f.evaluate_monitor(model, env.dataset, lower, identity)
    old = json.loads((path.parent/'last_evaluation.json').read_text())
    assert initial == f.combine_panels(old['train'], old['validation'])
    f.promote_study(model, initial, meta)
    migrated = run/'initial.zip'
    f.save(model, env, migrated)
    before_monitor = asdict(f.Monitor(**model.study['monitor']))
    env.close()
    control, old_env, _ = f.parent.load(path, lower, identity, resume=True)
    control.learn(1024, reset_num_timesteps=False)
    expected = copy.deepcopy(control.rollout_buffer.__dict__)
    expected_policy = f.parameter_hash(control.policy)
    expected_d = f.parameter_hash(control.discriminator)
    new, new_env, _ = f.load(migrated, lower, identity, resume=True)
    new.learn(1024, reset_num_timesteps=False)
    assert f.parameter_hash(new.policy) == expected_policy
    assert f.parameter_hash(new.discriminator) == expected_d
    assert new.accepted_steps == control.accepted_steps
    assert new.rejected_steps == control.rejected_steps
    assert new.disc_updates == control.disc_updates
    assert new.num_timesteps == control.num_timesteps == f.PARENT_STEPS+1024
    assert not new.last_audit.get('bootstrap_only')
    for key in ('observations', 'actions', 'rewards', 'returns', 'advantages', 'log_probs', 'values'):
        np.testing.assert_array_equal(getattr(new.rollout_buffer, key), expected[key])
    np.testing.assert_array_equal(new_env.physical.state(), old_env.physical.state())
    assert f.parameter_hash(lower.policy) == identity['policy_sha256']
    assert f.sha256(path) == f.PARENT_SHA
    result = dict(initial_native_cases=initial['total'], exact_parent_replay=True,
        initial_monitor=before_monitor, initial_M=initial['mean_profile_mse'],
        exact_next_ppo_and_d_update=True, next_steps=new.num_timesteps,
        accepted_steps=new.accepted_steps, rejected_steps=new.rejected_steps,
        disc_updates=new.disc_updates, lower_unchanged=True, parent_unchanged=True,
        audit_source_sha256=f.sha256(__file__))
    (run/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    new_env.close()
    old_env.close()


if __name__ == '__main__':
    main()
