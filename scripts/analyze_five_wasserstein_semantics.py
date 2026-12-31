"""Frozen fixed-code motion preference and code-offset diagnostics for W01."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from myo.five_wasserstein_semantics import preferences
from scripts import study_five_discriminator_wasserstein as study

c, w = study.c, study.w
PROTOCOL = c.ROOT/'docs/five-discriminator-wasserstein-semantics-protocol.md'


def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    out = study.DEFAULT/'semantics'
    out.mkdir(exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Preserve the previous semantic analysis')
    paths = [PROTOCOL, Path(__file__), c.ROOT/'src/myo/five_wasserstein_semantics.py']
    identity = {str(p):c.sha256(p) for p in paths}
    c.write(out/'protocol.json', dict(study='W01-SEMANTICS-01', version='1.0', files=identity,
                                    main_identity=study.source_identity(), optimizer_updates=0))
    for path in paths:
        dest = out/'sources'/path.relative_to(c.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(path.read_bytes())
    lower, lower_id = c.load_lower()
    result = {}
    for tag in ('best', 'last'):
        parent, env, _ = c.load(study.PARENTS/(tag+'.zip'), lower, lower_id)
        with torch.no_grad():
            codes = parent.policy.mlp_extractor.encoder(torch.as_tensor(c.canonical_references()))
            replay_codes = parent.policy.mlp_extractor.encoder(torch.as_tensor(parent.replay_r))
        replay_ids = np.argmin(((parent.replay_r[:, None]-c.canonical_references()[None])**2).sum(-1), axis=1)
        for objective in ('ls', 'w'):
            directory = study.DEFAULT/(tag+'_'+objective)
            expected = json.loads((directory/'identity.json').read_text())
            evaluations = []
            for step in w.EVALUATIONS:
                path = directory/f'D_{step:06d}.pt'
                d, _, _, _ = w.load(path, parent, expected)
                before = c.parameter_hash(d)
                with torch.no_grad():
                    h = torch.as_tensor(parent.dev_h)
                    scores = torch.stack([d(h, codes[k].expand(len(h), -1)) for k in range(5)], dim=1).numpy()
                    replay = np.concatenate([d(torch.as_tensor(parent.replay_h[i:i+1024]), replay_codes[i:i+1024]).numpy()
                                             for i in range(0, len(parent.replay_h), 1024)])
                groups = {}
                between = 0.
                for k, name in enumerate(c.NAMES):
                    a = replay[replay_ids==k]
                    groups[name] = dict(count=len(a), mean=float(a.mean()), std=float(a.std()))
                    between += len(a)/len(replay)*(a.mean()-replay.mean())**2
                row = dict(updates=step, checkpoint_sha=c.sha256(path),
                           **preferences(scores, parent.dev_ids), replay_by_code=groups,
                           replay_mean=float(replay.mean()), replay_std=float(replay.std()),
                           between_code_variance_fraction=float(between/max(float(replay.var()), 1e-20)))
                evaluations.append(row)
                np.savez_compressed(out/f'{tag}_{objective}_{step:06d}.npz', dev_scores=scores,
                                    dev_ids=parent.dev_ids, replay_scores=replay, replay_ids=replay_ids)
                assert before==c.parameter_hash(d)
            result[tag+'_'+objective] = evaluations
        env.close()
    assert identity=={str(p):c.sha256(p) for p in paths}
    c.write(out/'results.json', result)
    c.write(out/'summary.json', dict(status='complete', optimizer_updates=0,
        final={key:{name:value for name,value in rows[-1].items()
                    if name in ('own_motion_top1', 'motion_choice_counts', 'between_code_variance_fraction')}
               for key,rows in result.items()}))
    print(json.dumps({key:rows[-1]['own_motion_top1'] for key,rows in result.items()}), flush=True)


if __name__ == '__main__':
    main()
