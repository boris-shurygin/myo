"""Reproduce first rollout and PPO update in memory; never fit D or save weights.

Check exact native histories against saved replay. Separate the first PPO
update from changes after all updates; one-rollout runs also verify its hash.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback, SCALES
from myo.vertical_calm_exploration import load_exploration
from myo.vertical_motion_ppo import MotionPPO, parameter_hash


def audit(directory):
    summary = json.loads((directory/'summary.json').read_text())
    additional = summary['trained_steps']-summary['initial_steps']
    if not 1024 <= additional <= 8192:
        raise ValueError('Exact first-rollout comparison requires it to remain in the saved replay')
    last, other, _ = load_exploration(directory/'last.zip')
    model, env, meta = load_exploration(directory/'initial.zip', resume=True)
    hashes = parameter_hash(model.discriminator), parameter_hash(last.policy)
    files = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in
             (directory/'initial.zip', directory/'last.zip')}
    _, callback = model._setup_learn(1024, callback=CalmCallback(), reset_num_timesteps=False)
    callback.on_training_start({}, {})
    model.collect_rollouts(model.get_env(), callback, model.rollout_buffer, n_rollout_steps=1024)
    h = np.array(model.pending_history)
    r = torch.tensor(np.array(model.pending_reference))
    start = len(last.replay_history)-additional
    np.testing.assert_array_equal(h, last.replay_history[start:start+1024])
    buffer = model.rollout_buffer
    np.testing.assert_allclose(buffer.rewards.mean(), summary['history'][0]['ppo']['reward_mean'], atol=1e-7)
    obs = torch.tensor(buffer.observations.reshape(1024, 54))
    actions = torch.tensor(buffer.actions.reshape(1024, 2))
    with torch.no_grad():
        native = F.interpolate(r.reshape(-1, 21, 2).transpose(1, 2), size=101,
                               mode='linear', align_corners=True)
        windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
        delta = (windows-torch.tensor(h).reshape(-1, 1, 10, 2))*torch.tensor(SCALES/[.005, .03])
        distances = delta.square().mean((-1, -2)).min(-1).values.sqrt().numpy()
        last_log = last.policy.evaluate_actions(obs, actions)[1].numpy()
    # CoverageCalmPPO does deterministic quality/code checks before this exact
    # PPO call. Replay their SGD with the saved RNG, not another training run.
    model._update_current_progress_remaining(model.num_timesteps, model._total_timesteps)
    MotionPPO.train(model)
    if additional == 1024:
        assert parameter_hash(model.policy) == parameter_hash(last.policy)
    with torch.no_grad():
        new_log = model.policy.evaluate_actions(obs, actions)[1].numpy()
    old_log = buffer.log_probs.flatten()
    change = new_log-old_log
    advantage = buffer.advantages.flatten()
    reward = buffer.rewards.flatten()
    centered = (advantage-advantage.mean())/(advantage.std()+1e-8)
    ratio = np.exp(change)
    surrogate = np.minimum(centered*ratio, centered*np.clip(ratio, .8, 1.2)).mean()
    groups = {}
    for name, mask in (('compatible', distances <= 1.), ('outside', distances > 1.)):
        groups[name] = dict(samples=int(mask.sum()),
            mean_reward=float(reward[mask].mean()) if mask.any() else None,
            mean_raw_advantage=float(advantage[mask].mean()) if mask.any() else None,
            positive_advantage_fraction=float(np.mean(advantage[mask] > 0)) if mask.any() else None,
            positive_logprob_change_fraction=float(np.mean(change[mask] > 0)) if mask.any() else None,
            mean_logprob_change=float(change[mask].mean()) if mask.any() else None,
            mean_last_logprob_change=float((last_log-old_log)[mask].mean()) if mask.any() else None)
    assert hashes == (parameter_hash(model.discriminator), parameter_hash(last.policy))
    assert files == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result = dict(run=str(directory), initial_sha256=meta['checkpoint_sha256'],
        exact_native_replay_match=True, transitions=1024, compatible_fraction=float(np.mean(distances <= 1.)),
        reward_below_1e3_fraction=float(np.mean(reward < .001)),
        raw_advantage_mean=float(advantage.mean()), raw_advantage_std=float(advantage.std()),
        globally_normalized_clipped_surrogate_change=float(surrogate-centered.mean()),
        advantage_logprob_change_covariance=float(np.mean(centered*change)),
        groups=groups, checkpoint_files_unchanged=True,
        first_update_hash_matches_last=bool(additional == 1024) if additional == 1024 else None,
        note='phase-free compatibility diagnostic; GAE is normalized per minibatch in PPO; '
             'global surrogate is an audit proxy, not the per-minibatch training loss; '
             'in-memory first PPO replay; last log-prob may include multiple updates when additional>1024')
    model.get_env().close(); last.get_env().close()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    rows = []
    for directory in args.runs:
        row = audit(directory)
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_json(args.output, dict(rows=rows))


if __name__ == '__main__':
    main()
