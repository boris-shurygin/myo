"""Independent checks of stored physical histories and native frozen D rewards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_five_skills_reference_start as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=c.ROOT/'runs/five_D_degradation/FD02')
    out = parser.parse_args().run
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    config = json.loads((out/'protocol.json').read_text())
    for path, digest in config['file_hashes'].items():
        assert c.sha256(Path(path)) == digest, path
    rows = json.loads((out/'records.json').read_text())
    a = np.load(out/'windows_scores.npz')
    traces = np.load(out/'physical_traces.npz')['traces']
    data = c.read_data()
    checked, exact = 0, 0
    for index, row in enumerate(rows):
        if row['panel']!='physical':
            continue
        trace = traces[checked]
        history = data['starts'][row['split']][row['context']]['history'][0].copy()
        hs = []
        for sample in trace:
            history = np.concatenate((sample[None, 1:3].astype(history.dtype), history[:-1]))
            hs.append((history/np.array([.05, .1])).astype(np.float32).reshape(-1))
        expected = np.asarray(hs)[19:45]
        start, end = a['offsets'][index:index+2]
        np.testing.assert_array_equal(expected, a['histories'][start:end])
        velocity = trace[19:45, 2]
        error = float(1000*np.sqrt(np.mean((velocity-c.SPEEDS[row['skill']])**2)))
        assert abs(error-row['v_rmse_mm_s']) < 1e-12
        if row['alpha']==0:
            demo = next(d for d in data['demonstrations'][row['split']]
                        if d['skill']==row['skill'] and d['context']==row['context'])
            np.testing.assert_array_equal(trace[:, :9], demo['trace'][:, :9])
            exact += 1
        for tag in ('best', 'last'):
            dd = a['D_'+tag][start:end]
            rr = np.clip(1-np.square(dd-1)/4, 0, None)
            np.testing.assert_array_equal(rr, a['reward_'+tag][start:end])
            assert abs(float(rr.mean())-row[tag]['reward_mean']) < 1e-14
        checked += 1
    assert checked==675 and exact==75
    lower, identity = c.load_lower()
    native_checks, max_error = 0, 0.
    sample_indices = np.linspace(0, len(a['histories'])-1, 150, dtype=int)
    refs = c.canonical_references()
    for tag in ('best', 'last'):
        model, env, _ = c.load(c.ROOT/f'runs/five_skills/K5C01/main/{tag}.zip', lower, identity)
        before = (c.parameter_hash(model.policy), c.parameter_hash(model.discriminator))
        for index in sample_indices:
            reward = model.style_reward(a['histories'][index], refs[a['ids'][index]])
            error = abs(float(reward)-float(a['reward_'+tag][index]))
            max_error = max(max_error, error)
            assert error < 1e-10
            native_checks += 1
        assert before==(c.parameter_hash(model.policy), c.parameter_hash(model.discriminator))
        env.close()
    result = dict(status='passed', physical_histories_checked=checked,
                  native_exact_replays=exact, native_reward_checks=native_checks,
                  max_native_reward_error=max_error, updates=0,
                  source_sha=c.sha256(Path(__file__)))
    c.write(out/'verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
