"""Verify native reward-only initialization before the direct PPO study."""
import json

import numpy as np
import torch

from myo import vertical_kinematic_skills as control
from myo import vertical_kinematic_skills_direct as direct


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    data = direct.ServoDataset()
    lower, identity = direct.load_lower()
    before = direct.parameter_hash(lower.policy)
    old, a = control.make_model(data, lower, identity)
    rng = torch.get_rng_state().clone()
    new, b = direct.make_model(data, lower, identity)
    np.testing.assert_array_equal(torch.get_rng_state(), rng)
    policy_hash = direct.parameter_hash(new.policy)
    disc_hash = direct.parameter_hash(new.discriminator)
    assert policy_hash == control.parameter_hash(old.policy)
    assert disc_hash == control.parameter_hash(old.discriminator)
    assert old.policy.optimizer.state_dict() == new.policy.optimizer.state_dict()
    assert old.disc_optimizer.state_dict() == new.disc_optimizer.state_dict()
    first = json.loads((direct.ROOT/'runs/kinematic_skills/calm1/evaluations.jsonl').read_text().splitlines()[0])
    initial = direct.evaluate(new, data, lower, identity)
    if initial != first:
        raise AssertionError('Fresh physical validation differs from the original KSC1 initial')
    for env in (a, b):
        env.split = 'validation'
        env.reset(seed=0, options=dict(clip_index=0, start_frame=90))
    for _ in range(16):
        action = np.array([.5, .5])
        x, _, _, _, _ = a.step(action)
        y, reward, _, _, info = b.step(action)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a.physical.state(), b.physical.state())
        np.testing.assert_array_equal(a.world.servos[0].env.raw_history, b.world.servos[0].env.raw_history)
        cost = .5*((info['q_m']-info['q_ref_m'])/.005)**2+.5*((info['v_m_s']-info['v_ref_m_s'])/.05)**2
        assert reward == 1-min(cost, 25.)-10*info['physical_failure']
    assert before == direct.parameter_hash(lower.policy)
    output = direct.ROOT/'runs/kinematic_skills/direct1'
    output.mkdir(exist_ok=True)
    result = dict(fresh=True, policy_sha256=policy_hash, discriminator_sha256=disc_hash,
                  control_weights_identical=True, optimizers_identical=True, torch_rng_identical=True,
                  exact_initial_validation_cases=8, matched_native_command_intervals=16,
                  lower_unchanged=True, source_sha256=direct.sha256(__file__))
    (output/'initial_match.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
    a.close()
    b.close()


if __name__ == '__main__':
    main()
