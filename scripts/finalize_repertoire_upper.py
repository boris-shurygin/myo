"""Recover report export for a completed upper without changing learned weights."""
import argparse
import json
from pathlib import Path
import time

import torch

from myo import vertical_repertoire_upper as upper
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(1)
    summary = json.loads((args.run/'summary.json').read_text())
    if summary['status'] != 'complete':
        raise ValueError('Only a completed training run can be finalized')
    model, env, _ = upper.load(args.run/'best.zip')
    before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    started = time.monotonic()
    selected = {s: upper.evaluate(model, s, samples=True) for s in ('train', 'validation', 'test')}
    assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    write_json(args.run/'selected_evaluation.json', selected)
    summary.update(selected_steps=model.num_timesteps,test_opened=True,
        report_export_recovered_without_training=True,finalization_elapsed_s=time.monotonic()-started)
    write_json(args.run/'summary.json', summary)
    print({s:(p['passed'],p['scored_rmse_m']) for s,p in selected.items()},flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
