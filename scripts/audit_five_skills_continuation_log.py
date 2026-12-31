"""Check actual progress records, phase/noise changes and protected best selection."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from myo.five_skill_continuation import CycleMonitor, SETTINGS, rank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('runs/five_skills/K5C01/main'))
    args = p.parse_args(); out = args.run
    read = lambda name: [json.loads(s) for s in (out/name).read_text().splitlines()]
    evaluations = read('evaluations.jsonl'); events = read('monitor.jsonl')
    # A running process may have just appended an evaluation, not its event yet.
    panels = {p['steps']: p for p in evaluations}
    initial = evaluations[0]
    monitor = CycleMonitor.start(initial['steps'], initial)
    best_rank = rank(initial, monitor.protected); best_steps = initial['steps']
    stop = None
    for event in events:
        panel = panels[event['steps']]
        stop = monitor.observe(event['steps'], panel)
        assert asdict(monitor) == event['monitor'], event['steps']
        candidate = rank(panel, monitor.protected)
        assert candidate == event['rank']
        if candidate < best_rank:
            best_rank, best_steps = candidate, event['steps']
    updates = read('updates.jsonl'); lr = SETTINGS['lr_ceiling']
    phase = 'narrow'; phase_index = 0
    for update in updates:
        while phase_index < len(events) and events[phase_index]['steps'] < update['steps']:
            phase = events[phase_index]['following_phase']; phase_index += 1
        assert update['phase'] == phase
        assert update['concentration'] == SETTINGS['concentration'][phase]
        assert update['lr'] <= lr
        lr = update['lr']
    config = json.loads((out/'protocol.json').read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(config['parent_path']) == config['parent_sha']
    sources = {**config['parent_contract']['sources'], **config['sources']}
    for path, digest in sources.items():
        assert sha(path) == digest, path
        assert sha(out/'sources'/path) == digest, path
    summary = out/'summary.json'
    if summary.exists():
        s = json.loads(summary.read_text())
        assert s['best_steps'] == best_steps and s['best_rank'] == best_rank
        assert s['monitor'] == asdict(monitor)
        assert stop is None or s['stop_reason'] == stop
        assert s['new_transitions'] == s['last_steps']-s['origin_steps']
        assert s['new_D'] == s['D_updates']-s['origin_D']
        assert s['new_PPO'] == s['accepted_PPO']-s['origin_PPO']
    record = dict(evaluations_checked=len(events), updates_checked=len(updates),
        best_steps=best_steps, best_rank=best_rank, stop=stop,
        protected_cases=len(monitor.protected), source_hashes_checked=len(sources),
        parent_unchanged=True, phase_noise_and_records_exact=True)
    (out/'log_audit.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
