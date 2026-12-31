"""Replay fast-up trajectories with a read-only force/activation observer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_five_skills_reference_start as c


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=c.ROOT/'runs/five_skills/K5S01/main')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    final = json.loads((args.run/'final.json').read_text())
    lower, identity = c.load_lower()
    model, loaded, _ = c.load(args.run/'last.zip', lower, identity)
    dataset, data = loaded.dataset, c.read_data()
    original = [c.parameter_hash(x) for x in (model.policy, model.discriminator, lower.policy)]
    cases = []
    exact = 0
    oracle_exact = 0
    for mode in ('learned', 'oracle'):
        for split in ('train', 'dev', 'test'):
            env = c.control.SkillEnv(dataset, lower, identity, data, split)
            env.reward_evaluator = model.style_reward if mode == 'learned' else None
            native_step = env.step
            records = []

            def observe(action):
                result = native_step(action)
                _, reward, failed, _, info = result
                p = env.physical
                outputs = [m.sample(float(length), float(velocity)) for m, length, velocity in
                           zip(p.muscles, p.path_lengths(), (-p.velocity, p.velocity))]
                records.append(dict(trace=c.row(env, info['target'], reward, failed),
                    excitation=p.excitation.tolist(), delivered=p.delivered.tolist(),
                    activation=p.activation.tolist(), tendon_force_N=p.forces().tolist(),
                    last_applied_force_N=p.applied_forces.tolist(),
                    active_fiber_force_N=[o.active_force for o in outputs],
                    passive_fiber_force_N=[o.passive_force for o in outputs],
                    capacity=[o.capacity for o in outputs]))
                return result

            env.step = observe
            for context in range(len(c.CONTEXTS[split])):
                records.clear()

                def choose(obs):
                    if mode == 'learned':
                        return model.predict(obs, deterministic=True)[0]
                    target = c.profile(env.start_q, 3, (env.steps+1)*c.DT)
                    return c.control.oracle_action(env.physical.position, target)

                env.burnin_predictor = choose
                obs, _ = env.reset(seed=0, options=dict(skill=3, context=context))
                while not env.done:
                    obs, _, _, _, _ = env.step(choose(obs))
                trace = np.array([r['trace'] for r in records])
                scored = trace[trace[:, 13] > c.BURNIN]
                saved_panel = final['last'][split] if mode == 'learned' else final['oracle_test'] if split == 'test' else None
                if saved_panel is not None:
                    saved = next(x for x in saved_panel['cases'] if x['skill']==3 and x['context']==context)
                    np.testing.assert_array_equal(scored, saved['samples'])
                    np.testing.assert_array_equal(trace[:c.BURNIN], saved['burnin'])
                    exact += mode == 'learned'
                    oracle_exact += mode == 'oracle'
                chosen = [r for r in records if r['trace'][13] > c.BURNIN+10]
                stats = {key: np.mean([r[key] for r in chosen], axis=0).tolist() for key in (
                    'excitation', 'delivered', 'activation', 'tendon_force_N',
                    'last_applied_force_N', 'active_fiber_force_N', 'passive_fiber_force_N')}
                stats['activation_max_full'] = np.max([r['activation'] for r in records], axis=0).tolist()
                stats['minimum_capacity'] = float(np.min([r['capacity'] for r in records]))
                metrics = c.metrics(scored, env.start_q, 3)
                # Integrated net force follows directly from measured momentum change.
                before = trace[trace[:, 13] == c.BURNIN+10][0]
                last = trace[-1]
                stats['mean_total_force_from_momentum_N'] = float(
                    env.physical.config.mass_kg * (last[2]-before[2]) / ((last[13]-before[13])*c.DT))
                cases.append(dict(mode=mode, split=split, context=context, q0_mm=env.start_q*1000,
                    mass_kg=env.physical.config.mass_kg, gravity_force_N=env.physical.config.mass_kg*9.81,
                    metrics=metrics, stats=stats, records=list(records)))
            env.close()
    assert [c.parameter_hash(x) for x in (model.policy, model.discriminator, lower.policy)] == original
    loaded.close()
    c.write(args.output, dict(checkpoint=str(args.run/'last.zip'), hashes=original,
        exact_learned_replays=exact, exact_oracle_test_replays=oracle_exact, optimizer_updates=0,
        note='Read-only 20ms sampling; statistics after 300ms from reset. No antagonist intervention.',
        cases=cases))
    print(json.dumps(dict(cases=len(cases), exact_learned_replays=exact,
                          exact_oracle_test_replays=oracle_exact, optimizer_updates=0)), flush=True)


if __name__ == '__main__':
    main()
