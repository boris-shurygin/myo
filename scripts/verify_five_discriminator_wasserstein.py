"""Strictly reload D-only final states and independently recompute FD02 scores."""
from __future__ import annotations

import json

import numpy as np
import torch

from myo import five_discriminator_wasserstein as w
from scripts import study_five_discriminator_wasserstein as study

c = w.native


def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    out = study.DEFAULT
    identity = study.source_identity()
    config = json.loads((out/'protocol.json').read_text())
    assert identity==config['identity']
    windows = np.load(study.PANEL/'windows_scores.npz')
    lower, lower_id = c.load_lower()
    lower_hash = c.parameter_hash(lower.policy)
    results = {}
    for tag in ('best', 'last'):
        parent, env, _ = c.load(study.PARENTS/(tag+'.zip'), lower, lower_id)
        parent_hashes = (c.parameter_hash(parent.policy), c.parameter_hash(parent.discriminator))
        with torch.no_grad():
            codes = parent.policy.mlp_extractor.encoder(torch.as_tensor(c.canonical_references()))
            replay_codes = parent.policy.mlp_extractor.encoder(torch.as_tensor(parent.replay_r))
        sampler_states = {}
        initial_states = {}
        for objective in ('ls', 'w'):
            arm = tag+'_'+objective
            directory = out/arm
            expected = json.loads((directory/'identity.json').read_text())
            for key, value in identity.items():
                assert expected[key]==value
            assert expected['parent']==tag and expected['objective']==objective
            assert expected['native_D_updates']==parent.disc_updates
            for step in w.EVALUATIONS:
                check_d, check_opt, check_gen, check_saved = w.load(
                    directory/f'D_{step:06d}.pt', parent, expected)
                sampler_states[(objective, step)] = check_gen.get_state()
                if step==0:
                    initial_states[objective] = (check_d.state_dict(), check_opt.state_dict())
            d, optimizer, generator, saved = w.load(directory/f'D_{w.UPDATES:06d}.pt', parent, expected)
            assert saved['updates']==w.UPDATES
            comparison = np.load(directory/f'scores_{w.UPDATES:06d}.npz')
            with torch.no_grad():
                values = np.concatenate([d(torch.as_tensor(windows['histories'][i:i+257]),
                    codes[torch.as_tensor(windows['ids'][i:i+257])]).numpy()
                    for i in range(0, len(windows['histories']), 257)])
                replay = np.concatenate([d(torch.as_tensor(parent.replay_h[i:i+257]),
                    replay_codes[i:i+257]).numpy() for i in range(0, len(parent.replay_h), 257)])
            calibration = saved['calibration']
            np.testing.assert_allclose([replay.mean(), replay.std()],
                                       [calibration['mean'], calibration['std']], rtol=1e-12, atol=1e-10)
            expected_rewards = dict(D=values, amp=np.maximum(0., 1-(values-1)**2/4),
                                    linear=(values-calibration['mean'])/max(calibration['std'], 1e-6))
            errors = {}
            for key, reference in expected_rewards.items():
                np.testing.assert_allclose(reference, comparison[key], rtol=1e-12, atol=1e-9)
                errors[key] = float(np.max(abs(reference-comparison[key])))
            results[arm] = dict(windows=len(values), max_errors=errors,
                new_updates=saved['updates'], calibration=calibration,
                D_hash=c.parameter_hash(d), optimizer_entries=len(optimizer.state_dict()['state']),
                original_PPO_steps=parent.num_timesteps, original_D_updates=parent.disc_updates)
        study.identical(initial_states['ls'], initial_states['w'])
        for step in w.EVALUATIONS:
            study.identical(sampler_states[('ls', step)], sampler_states[('w', step)])
        assert parent_hashes==(c.parameter_hash(parent.policy), c.parameter_hash(parent.discriminator))
        env.close()
    assert lower_hash==c.parameter_hash(lower.policy)
    result = dict(status='passed', arms=results, original_models_unchanged=True, optimizer_updates=0,
                  matched_initial_D_Adam=True, matched_sampler_states=2*len(w.EVALUATIONS))
    c.write(out/'verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
