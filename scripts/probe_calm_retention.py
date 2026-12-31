"""One bounded exploration probe after measured old-skill stagnation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import torch

from myo.calm_training_protocol import Progress
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmCallback
from myo.vertical_calm_quality import RewardQualityFailure
from myo.vertical_calm_rehearsal import load_rehearsal, save_rehearsal
from myo.vertical_motion_ppo import parameter_hash
from train_calm_rehearsal import evaluate, expand_exploration, retention


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume', type=Path, default=Path('runs/calm_value_protocol/rehearsal_stage1/retention_plateau.zip'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, env, parent = load_rehearsal(args.resume, resume=True)
    state = copy.deepcopy(model.value_protocol_progress)
    progress = Progress(**state['retention_progress'])
    before, previous = evaluate(model)
    # This is the unmastered subgoal; current-stage train already passed9/9.
    baseline_record, _ = progress.observe(previous['0'], initial=True)
    expand_exploration(model, env)
    probe_contract = dict(schema='myo.calm_retention_probe.v1', steps=8192,
        objective='historical old-skill records, with current-stage tracking reported separately',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    state['parent_protocol'] = state['protocol']; state['protocol'] = probe_contract
    state['phase'] = 'retention_exploration_probe'; state['exploration_used'] = True
    state['stop_reason'] = None
    model.value_protocol_progress = state
    args.output.mkdir(parents=True)
    fixed = parameter_hash(model.policy.mlp_extractor.predictor)
    started = time.monotonic(); start = model.num_timesteps
    summary = dict(status='running', protocol=probe_contract,
        parent_sha256=parent['checkpoint_sha256'], initial_steps=start,
        initial_validation=before, initial_previous=previous,
        retention_reference=progress.state(), baseline_new_record=baseline_record,
        history=[], final_test_opened=False)
    save_rehearsal(model, env, args.output/'initial.zip')
    stop = None
    for _ in range(8):
        try:
            model.learn(1024, reset_num_timesteps=False, callback=CalmCallback())
        except RewardQualityFailure:
            stop = 'discriminator_quality_failure'
        assert parameter_hash(model.policy.mlp_extractor.predictor) == fixed
        summary['history'].append(dict(steps=model.num_timesteps, ppo=model.last_audit,
            quality=model.last_quality, learning_rate=float(model.learning_rate)))
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started)
        write_json(args.output/'summary.json',summary)
        print(dict(steps=model.num_timesteps, accepted=model.last_audit['accepted_steps']),flush=True)
        if stop:
            break
    after, previous = evaluate(model)
    improved, old_ready = progress.observe(previous['0'])
    all_ready = old_ready and all(r['passed'] == r['total'] for r in after.values())
    stop = stop or ('all_cases_passed_once' if all_ready else 'retention_progress' if improved else 'retention_no_progress')
    state.update(stop_reason=stop, retention_progress=progress.state())
    model.value_protocol_progress = state
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps,
        validation=after, previous=previous, retention_improved=improved,
        retention_progress=progress.state(), retained=retention(previous,state['required_previous']),
        elapsed_s=time.monotonic()-started, predictor_unchanged=True)
    save_rehearsal(model, env, args.output/'last.zip')
    write_json(args.output/'summary.json',summary)
    print(dict(stop=stop, new_steps=model.num_timesteps-start,
        current={k:v['passed'] for k,v in after.items()},old={k:v['passed'] for k,v in previous['0'].items()}),flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
