"""Prove historical full40 control compatibility before reusing its results."""
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch

from myo import vertical_length_ppo as old
from myo import vertical_length_ablation as new
from myo.vertical_motion_ppo import parameter_hash


def main():
    torch.set_num_threads(1)
    root = Path("runs/muscle_length_ablation")
    original = Path("runs/muscle_length_ppo")
    a = old.load_dataset(str((original/"dataset.pt").resolve()))
    b = new.load_dataset(str((root/"full40/dataset.pt").resolve()))
    checks = []
    for split in a["records"]:
        for x, y in zip(a["records"][split], b["records"][split]):
            assert x["name"] == y["name"]
            for key in ("samples", "commands", "histories"):
                np.testing.assert_array_equal(x[key], y[key])
            checks.append(split+"/"+x["name"]+": exact native goals/actions/history")
    # Separate compatibility audit only: discard these updates, main runs fresh.
    first, first_env, meta = old.load(original/"ML01-fresh/start.zip", resume=True)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    initial_hash = parameter_hash(first.policy)
    first.learn(1024, reset_num_timesteps=False)
    expected_hash = parameter_hash(first.policy)
    expected = copy.deepcopy(first.rollout_buffer.__dict__)
    expected_optimizer = copy.deepcopy(first.policy.optimizer.state_dict())
    second, second_env = new.make_model(root/"full40/dataset.pt")
    assert parameter_hash(second.policy) == initial_hash
    checks.append("identical initial weights and action distribution")
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    second.learn(1024, reset_num_timesteps=False)
    assert parameter_hash(second.policy) == expected_hash
    for key in ("actions", "observations", "rewards", "values", "returns", "advantages", "log_probs"):
        np.testing.assert_array_equal(getattr(second.rollout_buffer, key), expected[key])
    actual_optimizer = second.policy.optimizer.state_dict()
    for index, state in expected_optimizer["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(actual_optimizer["state"][index][name], value, atol=0, rtol=0)
    np.testing.assert_array_equal(first_env.history, second_env.history)
    np.testing.assert_array_equal(first_env.physical.data.qpos, second_env.physical.data.qpos)
    np.testing.assert_array_equal(first_env.physical.fiber_lengths(), second_env.physical.fiber_lengths())
    checks.append("identical full next 1024-step rollout, 10-epoch PPO weights/optimizer and physical state")
    result = dict(checks=checks, passed=len(checks), historical_start_sha256=meta["checkpoint_sha256"],
                  historical_dataset_sha256=old.sha256(original/"dataset.pt"),
                  new_dataset_sha256=new.sha256(root/"full40/dataset.pt"),
                  initial_policy_sha256=initial_hash, after_update_policy_sha256=expected_hash,
                  new_ppo_transitions=2048, reused_baseline="runs/muscle_length_ppo/ML01-fresh")
    (root/"compatibility.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
