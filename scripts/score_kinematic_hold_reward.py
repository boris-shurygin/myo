"""Frozen conditional D response to synthetic stationary q/v histories."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_skills as s


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    run = s.ROOT/'runs/kinematic_skills/calm1'
    output = run/'hold_debug'
    debug = json.loads((output/'results.json').read_text())
    lower, identity = s.load_lower(debug['source_contract']['lower']['path'])
    model, env, _ = s.load(run/'best.zip', lower, identity)
    hashes = [s.parameter_hash(net) for net in (lower.policy, model.policy, model.discriminator)]
    q = np.linspace(-.025, .025, 201)
    history = np.tile(np.stack((q/.05, np.zeros_like(q)), axis=-1), (1, 16)).astype(np.float32)
    cases = []
    fig, axes = plt.subplots(5, 1, figsize=(9, 12), constrained_layout=True)
    for ax, name in zip(axes, debug['code_names']):
        clip = next(clip for clips in env.dataset.records.values() for clip in clips if clip['name'] == name)
        r = s.reference(clip, 90)
        z = model.policy.mlp_extractor.encoder(torch.as_tensor(r[None])).repeat(len(q), 1)
        d = model.discriminator(torch.as_tensor(history), z).numpy()
        reward = np.maximum(0, 1-.25*(d-1)**2)
        goal = float(clip['pairs'][0, 0])
        actual = next(row for row in debug['rows'] if row['name'] == name and row['mode'] == 'learned' and row['start'] == 0)['steady_actual'][0]
        near = int(np.argmin(abs(q-actual)))
        row = dict(name=name, reference_frame=90, target_q_m=goal, actual_q_m=actual,
                   peak_q_m=float(q[np.argmax(reward)]), peak_reward=float(reward.max()),
                   near_actual_q_m=float(q[near]), near_actual_reward=float(reward[near]),
                   reward_minus_1mm=float(reward[max(0, near-4)]),
                   reward_plus_1mm=float(reward[min(len(q)-1, near+4)]),
                   q_m=q.tolist(), discriminator=d.tolist(), reward=reward.tolist())
        cases.append(row)
        ax.plot(1000*q, reward, label='Frozen D reward')
        ax.axvline(1000*goal, color='black', ls='--', label='Reference q')
        ax.axvline(1000*actual, color='red', ls=':', label='Actual learned hold')
        ax.set(title=name, xlabel='Synthetic stationary q, mm', ylabel='Reward', ylim=(-.02, 1.02))
        ax.grid(alpha=.25)
        print(json.dumps({k: v for k, v in row.items() if k not in ('q_m', 'discriminator', 'reward')}))
    axes[0].legend(ncol=3, fontsize=8)
    fig.savefig(output/'stationary_reward.png', dpi=150)
    plt.close(fig)
    if hashes != [s.parameter_hash(net) for net in (lower.policy, model.policy, model.discriminator)]:
        raise AssertionError('Weights changed')
    result = dict(synthetic_stationary_histories=True, no_physical_rollouts=True,
                  weights_unchanged=True, source_sha256=s.sha256(__file__), cases=cases)
    (output/'stationary_reward.json').write_text(json.dumps(result, indent=2)+'\n')
    env.close()


if __name__ == '__main__':
    main()
