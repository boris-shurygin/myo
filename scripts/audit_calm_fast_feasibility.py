"""Native shooting witness for fast reaches; no policy or plant update.

Optimize a small open-loop excitation sequence against known reference labels.
Each candidate restores the SAME initial state, never an intermediate pose.
This is a feasibility diagnostic, not a robust controller or PPO training data.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from audit_calm_fast_hypotheses import (CHECKPOINTS, load_staged, unchanged, assert_unchanged,
    reset, simulate, native_metrics, save_json, tempo_bank, COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/calm_fast_hypotheses'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    model, env, _ = load_staged(CHECKPOINTS['selected']); model.policy.eval()
    before = unchanged(model); started = time.monotonic()
    knots = np.array([0., .1, .2, .3, .4, .5, .6, .8, 1., 1.25, 1.5, 1.75, 1.98])
    report, traces = {}, {}
    for split in ('train', 'validation'):
        task = tempo_bank(0, split)['tasks'][8]
        reset(env, task)
        snapshot = env.physical.snapshot(); base = env.physical.excitation.copy()
        times = np.arange(1, 101)*.02
        targets = np.array([task.reference(float(t)) for t in times])
        evaluations = 0

        def command(parameters, t):
            return np.array([base[0]+.01*np.interp(t, knots, parameters), base[1]])

        def rollout(parameters):
            nonlocal evaluations
            evaluations += 1
            env.physical.restore(snapshot)
            states = []
            try:
                for _ in range(100):
                    env.physical.step(command(parameters, env.physical.time))
                    states.append([env.physical.position, env.physical.velocity])
            except RuntimeError as exc:
                if 'left the benchmark workspace' not in str(exc):raise
                return None
            return np.asarray(states)

        def residual(parameters):
            states = rollout(parameters)
            if states is None:return None
            return np.r_[((states-targets)/[.001, .005]).ravel(), .01*parameters]

        parameters = np.zeros(len(knots)); current = residual(parameters)
        history = []
        for iteration in range(8):
            eps = .001
            jacobian = np.column_stack([(residual(parameters+eps*np.eye(len(knots))[i])-current)/eps
                                        for i in range(len(knots))])
            gram = jacobian.T@jacobian
            regularizer = max(1., float(np.diag(gram).max()))*1e-5
            delta = np.linalg.solve(gram+regularizer*np.eye(len(knots)), -jacobian.T@current)
            accepted = False
            for fraction in (1., .5, .25, .125, .0625):
                candidate = np.clip(parameters+fraction*delta, -4., 4.)
                trial = residual(candidate)
                if trial is not None and np.dot(trial, trial) < np.dot(current, current):
                    parameters, current = candidate, trial; accepted = True; break
            states = rollout(parameters)
            error = states-targets
            q_rmse = float(np.sqrt(np.mean(error[:, 0]**2))*1000)
            v_rmse = float(np.sqrt(np.mean(error[:, 1]**2))*1000)
            history.append(dict(iteration=iteration, accepted=accepted, q_rmse_mm=q_rmse,
                                v_rmse_mm_s=v_rmse, evaluations=evaluations))
            print(split, history[-1], flush=True)
            if (q_rmse < .3 and v_rmse < 2.) or not accepted:break
        reset(env, task)
        rows, histories, failed = simulate(model, env, 100,
            lambda e, parameters=parameters: command(parameters, e.physical.time))
        # Exact native replay into the discriminator-scored environment.
        np.testing.assert_allclose(rows[:, 1:3], states, rtol=0, atol=1e-12)
        result = native_metrics(rows, task.start_m, task.end_m)
        result.update(failed=failed, duration_s=task.duration_s, q_rmse_mm=q_rmse,
            v_rmse_mm_s=v_rmse, discounted_return=float(np.dot(.99**np.arange(len(rows)), rows[:, 14])),
            knots_s=knots, upper_excitation_knots=base[0]+.01*parameters,
            lower_excitation=float(base[1]), evaluations=evaluations, history=history,
            passes_fast_feasibility=bool(not failed and result['t90_s'] is not None
                and result['t90_s']<=task.duration_s and result['overshoot_mm']<=2.
                and result['endpoint_error_mm']<=2.))
        report[split] = result; traces[split] = rows
        save_json(args.output/'feasibility.json', dict(results=report, columns=COLUMNS,
            optimizer_updates=0, interpretation='open-loop native shooting, same equilibrium initial state; '
            'no mid-trajectory reset or force substitution; not robustness or a trained skill'))
        np.savez_compressed(args.output/'feasibility.npz', **traces)
    assert_unchanged(model, before)
    save_json(args.output/'feasibility_run.json', dict(elapsed_s=time.monotonic()-started,
        native_rollouts=sum(r['evaluations']+1 for r in report.values()),
        weights_and_optimizers_unchanged=True, optimizer_updates=0))
    model.get_env().close()


if __name__ == '__main__':
    main()
