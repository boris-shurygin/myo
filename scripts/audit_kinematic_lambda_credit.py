"""Finite-horizon local physical reward versus GAE after lambda continuations."""
import copy
import json

import numpy as np
import torch

from myo import vertical_kinematic_lambda as n
from audit_kinematic_skills_reward import run_fork

BASE = n.ROOT/'runs/kinematic_lambda/KL01'


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    lower, identity = n.load_lower()
    all_results = {}
    for variant, lam in n.VARIANTS.items():
        model, env, _ = n.load(BASE/variant/'last.zip', lower, identity)
        env.recorder = None
        rows = []
        for index, clip in enumerate(env.dataset.records['train']):
            if clip['family'] != 'hold':
                continue
            env.split = 'train'
            obs, _ = env.reset(seed=0, options=dict(clip_index=index, start_frame=90))
            for _ in range(60):
                action, _ = model.predict(obs, deterministic=True)
                obs, *_ = env.step(action)
            saved = copy.deepcopy(env.snapshot())
            seed_deltas = {'first_minus': [], 'first_plus': []}
            for seed in range(801, 809):
                base, *_ = run_fork(model, env, saved, mode='mean', seed=seed)
                for mode in seed_deltas:
                    result, *_ = run_fork(model, env, saved, mode=mode, seed=seed)
                    seed_deltas[mode].append({k:result[k]-base[k] for k in ('G', 'A', 'A1', 'terminal_bootstrap')})
            for mode, deltas in seed_deltas.items():
                mean = {k:float(np.mean([x[k] for x in deltas])) for k in deltas[0]}
                sem = {k:float(np.std([x[k] for x in deltas], ddof=1)/np.sqrt(len(deltas))) for k in deltas[0]}
                actual_key = 'A1' if lam == 1 else 'A'
                rows.append(dict(name=clip['name'], mode=mode, seed_deltas=deltas,
                    mean_delta=mean, sem_delta=sem, actual_lambda=lam,
                    actual_GAE_sign_agrees=bool(mean['G']*mean[actual_key] > 0),
                    A95_sign_agrees=bool(mean['G']*mean['A'] > 0),
                    A1_sign_agrees=bool(mean['G']*mean['A1'] > 0)))
        all_results[variant] = dict(checkpoint_sha256=n.sha256(BASE/variant/'last.zip'), rows=rows,
            fork_steps=(len(rows)//2)*8*3*60, warmup_steps=(len(rows)//2)*60,
            native_steps=(len(rows)//2)*(60+8*3*60),
            actual_GAE_agrees=sum(row['actual_GAE_sign_agrees'] for row in rows), comparisons=len(rows))
        env.close()
        print(variant, json.dumps(all_results[variant]), flush=True)
    assert n.parameter_hash(lower.policy) == identity['policy_sha256']
    (BASE/'local_credit.json').write_text(json.dumps(all_results, indent=2)+'\n')


if __name__ == '__main__':
    main()
