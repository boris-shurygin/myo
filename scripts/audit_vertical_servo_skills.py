"""Strictly replay selected skill checkpoints and independently audit study stopping."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from myo.vertical_ase import ASEConfig

from myo.vertical_servo_skills import (ROOT, ServoDataset, SkillTrainer, load_servo,
    evaluate, evaluation_panel, parameter_hash, sha256)
from train_vertical_servo_skills import observe, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'runs/servo_skills/ase1')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    run = args.run
    protocol = json.loads((run/'protocol.json').read_text())
    variant = protocol['version'] in ('1.1','1.2')
    document = 'servo-skills-ase-latent-protocol.md' if variant else 'servo-skills-ase-protocol.md'
    runner = 'train_vertical_servo_skills_latent.py' if variant else 'train_vertical_servo_skills.py'
    assert protocol['protocol_sha256'] == sha256(ROOT/'docs'/document)
    assert protocol['runner_sha256'] == sha256(ROOT/'scripts'/runner)
    dataset, (model, _) = ServoDataset(), load_servo()
    raw = protocol['config']
    config = ASEConfig(**dict(raw,units=tuple(raw['units']),style_units=tuple(raw['style_units'])))
    t = SkillTrainer(dataset, model, config)
    lower_before = parameter_hash(model.policy)
    results = []
    for name in ('best','last'):
        t.load(run/f'{name}.pt', protocol['protocol_sha256'])
        expected = json.loads((run/f'{name}_evaluation.json').read_text())
        for split in ('validation','test'):
            actual = evaluate(t,evaluation_panel(dataset,split))
            assert actual == expected[split], (name,split)
            results.append(dict(checkpoint=name,split=split,cases=actual['cases'],exact=True))
    assert lower_before == parameter_hash(model.policy)
    history = [json.loads(v) for v in (run/'evaluations.jsonl').read_text().splitlines()]
    first = history[0]
    m = dict(anchor_rank=[first['failures'],first['metric']],stale=0,success_count=0,
        phase='discovery',phase_start=0,events=[])
    stop = None
    for index,row in enumerate(history[1:]):
        assert stop is None
        assert row['phase'] == m['phase']
        stop = observe(m,row['steps'],row)
    summary = json.loads((run/'summary.json').read_text())
    assert stop == summary['stop_reason']
    for key in m:
        assert m[key] == summary['monitor'][key]
    ranks = [[r['failures'],r['metric']] for r in history]
    best_index = min(range(len(ranks)),key=lambda i:ranks[i])
    assert history[best_index]['steps'] == summary['monitor']['best_steps']
    updates = [json.loads(v) for v in (run/'updates.jsonl').read_text().splitlines()]
    assert updates[-1]['steps'] == summary['steps']
    assert all(r['lower_decisions']==4*r['steps'] for r in updates)
    for r in updates:
        assert all(np.isfinite(r[k]) for k in ('policy_loss','value_loss','disc_loss','kl','reward_mean'))
    write(run/'audit.json',dict(passed=True,strict_replays=results,lower_unchanged=True,
        protocol_source_identity=True,monitor_replay=True,stop_reason=stop,
        steps=summary['steps'],best_steps=summary['monitor']['best_steps']))
    print((run/'audit.json').read_text())
    t.world.close()


if __name__ == '__main__':
    main()
