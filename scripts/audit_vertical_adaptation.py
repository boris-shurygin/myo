"""Frozen physical data and independently labelled returns for task adaptation."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo.compact_velocity_reward import load_velocity_compact
from myo.vertical_alternating import make_lower
from myo.vertical_calm_compact import compact_tasks
from myo.vertical_calm_tempo import tempo_bank
from myo.vertical_calm import CLIP_TIMES, features
from myo.vertical_motion import VerticalMotionEnv
from myo.vertical_motion_ppo import parameter_hash


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def collect(root, parent):
    started = time.monotonic()
    upper, original, meta = load_velocity_compact(parent)
    lower, env = make_lower(upper.executor_bundle, upper.policy)
    frozen = parameter_hash(upper.policy), parameter_hash(lower.policy)
    obs_all, rewards_all, targets_all, episodes, partition, times, traces = [], [], [], [], [], [], []
    summaries = []
    for episode in range(24):
        task = compact_tasks('train')[episode % 8]
        label_split = 'train' if episode < 16 else 'validation'
        torch.manual_seed(70000+episode)
        env.rig.episode_seconds = 12.
        obs, _ = env.reset(options={'task': asdict(task)})
        observations, rewards, actions, rows = [], [], [], []
        while not env.rig.done:
            with torch.no_grad():
                action, _ = lower.predict(obs, deterministic=False)
            observations.append(obs.copy())
            obs, reward, failed, _, info = env.step(action)
            rewards.append(reward); actions.append(action.tolist())
            rows.append([env.rig.physical.time, env.rig.physical.position,
                         env.rig.physical.velocity, *action])
        if failed:
            raise RuntimeError('Unexpected physical failure in frozen dataset')
        # Beyond the six-second task window, continue the actual closed loop
        # for six more seconds. A stationary tail estimates the remaining
        # continuing return; it is a LABEL, never an actor/critic observation.
        tail = float(np.mean(rewards[-50:])/(1-.99))
        returns = np.empty(len(rewards)); g = tail
        for i in range(len(rewards)-1, -1, -1):
            g = rewards[i]+.99*g; returns[i] = g
        observations = np.asarray(observations)
        obs_all.extend(observations[:300]); rewards_all.extend(rewards[:300])
        targets_all.extend(returns[:300]); episodes.extend([episode]*300)
        partition.extend([label_split]*300); times.extend(np.arange(300)*.02)
        traces.extend(rows[:300])
        summaries.append(dict(episode=episode, split=label_split, task=asdict(task),
            mean_reward=float(np.mean(rewards)), tail_value=tail,
            return_mean=float(returns[:300].mean()), native_steps=len(rewards)))
        print('dataset', episode+1, '/24', 'return', round(returns[:300].mean(), 5), flush=True)
    # Native replay of original skills provides rehearsal STATES, not action
    # labels or returns from a different discriminator reward.
    rehearsal = []
    rig = VerticalMotionEnv()
    for task in tempo_bank(0)['tasks']:
        code = lower.policy.mlp_extractor.encoder(torch.tensor(features(task, CLIP_TIMES)[None])).detach().numpy()[0]
        rig.physical.reset(task.start_m); rig.previous = rig.physical.excitation.copy()
        for _ in range(100):
            x = np.r_[rig.state_observation(), code, np.zeros(3)].astype(np.float32)
            rehearsal.append(x)
            action, _ = lower.predict(x, deterministic=True)
            rig.physical.step(action); rig.previous = action.copy()
    rig.close()
    np.savez_compressed(root/'dataset.npz', observations=np.asarray(obs_all),
        rewards=np.asarray(rewards_all), targets=np.asarray(targets_all),
        episodes=np.asarray(episodes), split=np.asarray(partition), time_s=np.asarray(times),
        traces=np.asarray(traces), rehearsal=np.asarray(rehearsal))
    assert frozen == (parameter_hash(upper.policy), parameter_hash(lower.policy))
    # Counterfactual goal probes keep the actual physical state fixed. They
    # measure communication through the current code, not execution success.
    probes = []
    bank = compact_tasks('train')
    for q in [-.006, -.003, 0., .003, .006]:
        env.rig.reset(options={'task': asdict(bank[0])})
        env.rig.physical.reset(q); env.rig.previous = env.rig.physical.excitation.copy()
        for target in [-.006, -.003, 0., .003, .006]:
            obs = np.r_[env.rig.state_observation(), target/.05, 0.].astype(np.float32)
            coordinate, _ = upper.predict(obs, deterministic=True)
            probes.append(dict(q_m=q, target_m=target, coordinate=float(coordinate[0])))
    write(root/'dataset.json', dict(parent=str(parent), checkpoint_sha256=meta['checkpoint_sha256'],
        upper_sha256=frozen[0], lower_sha256=frozen[1], episodes=summaries,
        native_steps=24*600+900, predictor_labels='12s physical rollout; first6s targets; final1s stationary tail',
        tail_discount_at_last_label=float(.99**300), episode_split='16 train,8 held-out noise episodes; same8 train tasks',
        goal_probes=probes, elapsed_s=time.monotonic()-started,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    original.close(); env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, default=Path('runs/calm_staged_upper/position_focused_lr/best.zip'))
    p.add_argument('--output', type=Path, default=Path('runs/vertical_adaptation_study'))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    collect(args.output, args.parent)
