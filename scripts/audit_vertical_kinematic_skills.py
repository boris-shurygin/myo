"""Read-only native validation replay and external-code interface audit."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_kinematic_skills as s


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=s.ROOT/'runs/kinematic_skills/calm1')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    protocol = json.loads((args.run/'protocol.json').read_text())
    runtime = s
    if protocol['contract']['schema'] != s.SCHEMA:
        from myo import vertical_kinematic_skills_direct
        runtime = vertical_kinematic_skills_direct
        if protocol['contract']['schema'] != runtime.SCHEMA:
            from myo import vertical_kinematic_skills_full_bank
            runtime = vertical_kinematic_skills_full_bank
            if protocol['contract']['schema'] != runtime.SCHEMA:
                raise ValueError('Unknown skill reward schema')
    summary = json.loads((args.run/'summary.json').read_text())
    if not summary['final_evaluation_complete']:
        raise ValueError('Wait for complete final evaluations')
    history = [json.loads(row) for row in (args.run/'evaluations.jsonl').read_text().splitlines()]
    monitor = (s.Monitor(**protocol['parent']['initial_monitor']) if 'parent' in protocol
               else s.Monitor(anchor=history[0]['mean_profile_mse']))
    stop = None
    transitions = []
    for panel in history[1:]:
        if stop is not None:
            raise AssertionError('Motor evaluations continued after monitor stop')
        previous = monitor.phase
        stop = monitor.observe(panel['steps'], panel)
        if previous != monitor.phase:
            transitions.append(dict(steps=panel['steps'], kind='phase', phase=monitor.phase))
    if stop != summary['study']['stop_reason'] or asdict(monitor) != summary['study']['monitor']:
        raise AssertionError('Plateau monitor replay differs')
    if transitions != [e for e in summary['study']['events']
                       if e['kind'] == 'phase' and e['steps'] > history[0]['steps']]:
        raise AssertionError('Phase transitions differ')
    lower_path = protocol['contract']['lower']['path']
    lower, identity = runtime.load_lower(lower_path)
    lower_hash = s.parameter_hash(lower.policy)
    results = []
    for selected in ('best', 'last'):
        model, env, _ = runtime.load(args.run/f'{selected}.zip', lower, identity)
        before = (s.parameter_hash(model.policy), s.parameter_hash(model.discriminator))
        saved = json.loads((args.run/f'{selected}_evaluation.json').read_text())['validation']
        replayed = runtime.evaluate(model, env.dataset, lower, identity)
        if replayed != saved:
            raise AssertionError(f'Native validation replay differs: {selected}')
        env.split = 'validation'
        decisions = 0
        margins = []
        for index, clip in enumerate(env.dataset.records['validation']):
            for start in (0, 90):
                obs, _ = env.reset(seed=0, options=dict(clip_index=index, start_frame=start))
                frame = start
                while not env.done:
                    action, _ = model.predict(obs, deterministic=True)
                    code = model.policy.mlp_extractor.encoder(torch.as_tensor(obs[None, 18:]))[0]
                    task = s.task_from_code(model, obs[:18], code.numpy())
                    expected = s.TARGET_CENTER+(2*np.asarray(action)-1)*s.TARGET_SCALE
                    np.testing.assert_array_equal(task, expected)
                    obs, _, _, _, info = env.step(action)
                    oracle = s.real_history(clip, frame+1)
                    physical_m = 100*np.mean((info['history']-oracle)**2)
                    if physical_m >= 1:
                        margins.append(model.style_reward(oracle, info['reference'])-info['style_reward'])
                    frame += 1
                    decisions += 1
        if before != (s.parameter_hash(model.policy), s.parameter_hash(model.discriminator)):
            raise AssertionError('Skill weights changed during replay')
        env.close()
        results.append(dict(checkpoint=selected, validation_cases=len(saved['cases']),
                            exact_replay=True, external_code_decisions=decisions, weights_unchanged=True,
                            physical_reward_pairs=len(margins),
                            native_ranked_better_fraction=float(np.mean(np.asarray(margins)>0)) if margins else None,
                            native_reward_margin=float(np.mean(margins)) if margins else None))
    if lower_hash != s.parameter_hash(lower.policy):
        raise AssertionError('Lower weights changed')
    result = dict(read_only=True, lower_unchanged=True, plateau_monitor_replayed=True, checkpoints=results,
                  source_sha256=s.sha256(__file__))
    (args.run/'native_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
