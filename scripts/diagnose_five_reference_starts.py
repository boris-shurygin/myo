"""Read-only prepared-state diagnosis; never substitutes for rest acceptance."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from myo import vertical_five_skills_reference_start as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    lower, identity = c.load_lower()
    model, env, _ = c.load(args.checkpoint, lower, identity)
    policy_hash = c.parameter_hash(model.policy)
    d_hash = c.parameter_hash(model.discriminator)
    rows = []
    for skill in range(5):
        for context in range(3):
            obs, _ = env.reset(seed=0, options=dict(skill=skill, context=context, reference_start=True))
            q0 = env.start_q
            trace = []
            failed = False
            while not env.done:
                np.testing.assert_array_equal(obs[18:], c.canonical_references()[skill])
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, _, info = env.step(action)
                trace.append([info['q_m'], info['v_m_s'], *info['target']])
                failed |= terminated
            a = np.array(trace)
            selected = a[10:]  # Exclude first 200 ms after the prepared start.
            speed = c.SPEEDS[skill]
            rmse = float(np.sqrt(np.mean((selected[:, 1] - speed) ** 2)))
            drift = float(a[-1, 0] - q0)
            span = float(np.ptp(np.r_[q0, a[:, 0]]))
            gain = float(selected[:, 1].mean() / speed) if speed else None
            passed = (not failed and rmse <= (.004 if skill >= 3 else .003) and
                      (.5 <= gain <= 1.5 if speed else abs(drift) <= .003 and span <= .003))
            rows.append(dict(skill=skill, context=context, q0_mm=q0*1000,
                             speed_mm_s=speed*1000, v_rmse_mm_s=rmse*1000,
                             gain=gain, drift_mm=drift*1000, span_mm=span*1000,
                             failed=bool(failed), passed=bool(passed), samples=a.tolist()))
    assert c.parameter_hash(model.policy) == policy_hash
    assert c.parameter_hash(model.discriminator) == d_hash
    assert c.parameter_hash(lower.policy) == identity['policy_sha256']
    env.close()
    c.write(args.output, dict(checkpoint=str(args.checkpoint), policy_sha=policy_hash,
        D_sha=d_hash, lower_sha=identity['policy_sha256'], optimizer_updates=0,
        note='15 prepared train starts, 500 ms each; exclude first 200 ms. Not rest acceptance.',
        successes=sum(r['passed'] for r in rows), total=len(rows),
        families={name: sum(r['passed'] for r in rows if r['skill']==i) for i,name in enumerate(c.NAMES)},
        cases=rows))


if __name__ == '__main__':
    main()
