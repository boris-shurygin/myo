"""Reference-conditioned motion similarity trained on ordinal relationships."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = 'myo.motion_similarity.v1'
NAMES = ('hold', 'up', 'down', 'fast_up', 'fast_down')
FAMILY = np.array([0, 3, 4, 1, 2])
SPEEDS = np.array([0., .005, -.005, .012, -.012])
MARGIN = .1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    os.replace(tmp, path)


def canonical():
    t = -.02*np.arange(16)
    return np.array([np.stack((v*t/.05, np.full(16, v/.1)), -1).ravel()
                     for v in SPEEDS], dtype=np.float32)


def bank(data, split):
    demos = data['demonstrations'][split]
    contexts = sorted({d['context'] for d in demos})
    histories = np.stack([np.stack([next(d for d in demos if d['skill']==k and
        d['context']==j)['histories'][19:45] for j in contexts]) for k in range(5)])
    return torch.as_tensor(histories, dtype=torch.float32)


class MotionSimilarity(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128),
                                     nn.SiLU(), nn.Linear(128, 16))
        self.decoder = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 32))

    @staticmethod
    def prepare(histories):
        h = histories.reshape(-1, 16, 2)*10
        # Native storage uses q/0.05, v/0.1. New scales: 0.005 m / 0.01 m/s.
        q = h[:, :, 0]-h[:, :1, 0]
        return torch.stack((q, h[:, :, 1]), -1).flatten(1)

    def encode(self, histories):
        return F.normalize(self.encoder(self.prepare(histories)), dim=-1)

    def forward(self, histories, references):
        a, b = self.encode(histories), self.encode(references)
        return 1-(a-b).square().sum(-1)/4


def sample(bank_h, generator, size=128):
    contexts, frames = bank_h.shape[1:3]
    skill = torch.randint(5, (size,), generator=generator)
    context = torch.randint(contexts, (size,), generator=generator)
    own_context = (context+torch.randint(1, contexts, (size,), generator=generator))%contexts
    frame = torch.randint(frames, (4, size), generator=generator)
    kin = torch.as_tensor(FAMILY)[skill]
    far_ids = []
    for k in skill.tolist():
        choices = [j for j in range(5) if j not in (k, int(FAMILY[k]))]
        far_ids.append(choices[int(torch.randint(len(choices), (), generator=generator))])
    far_ids = torch.as_tensor(far_ids)
    # Hold has no relative: use two unrelated identities in both objectives.
    kin = torch.where(skill==0, 1+torch.randint(4, (size,), generator=generator), kin)
    anchor = bank_h[skill, context, frame[0]].clone()
    use_canonical = torch.rand(size, generator=generator)<.5
    anchor[use_canonical] = torch.as_tensor(canonical())[skill[use_canonical]]
    own = bank_h[skill, own_context, frame[1]]
    near = bank_h[kin, context, frame[2]]
    far = bank_h[far_ids, own_context, frame[3]]
    return torch.cat((anchor, own, near, far)), skill


def rank_loss(distances, skill, objective):
    own, near, far = distances.unbind(-1)
    first = F.relu(MARGIN+own-near)
    if objective=='identity':
        second = F.relu(MARGIN+own-far)
    elif objective=='family':
        second = F.relu(MARGIN+torch.where(skill==0, own, near)-far)
    else:
        raise ValueError(objective)
    return (first+second).mean()/2


def update(model, optimizer, batch, objective):
    histories, skill = batch
    latent = model.encode(histories)
    a, own, near, far = latent.chunk(4)
    distances = torch.stack([(a-x).square().sum(-1)/4 for x in (own, near, far)], -1)
    ranking = rank_loss(distances, skill, objective)
    reconstruction = F.mse_loss(model.decoder(latent), model.prepare(histories))
    loss = ranking+.1*reconstruction
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite similarity loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite similarity gradient')
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite similarity parameters')
    return dict(loss=float(loss.detach()), ranking=float(ranking.detach()),
                reconstruction=float(reconstruction.detach()), grad_norm=float(norm))


@torch.no_grad()
def dev_metrics(model, dev):
    flat = dev.reshape(-1, 32)
    z = model.encode(flat).reshape(5, -1, 16)
    reference = model.encode(torch.as_tensor(canonical()))
    # distance[requested reference, performed identity, context/frame].
    distance = (reference[:, None, None]-z[None]).square().sum(-1)/4
    margins, correct, families = [], [], []
    own_top1 = []
    for k in range(5):
        own = distance[k, k]
        others = [j for j in range(5) if j!=k]
        own_top1.append(float((own<distance[k, others].min(0).values).float().mean()))
        for j in others:
            gap = distance[k, j]-own
            margins.append(F.relu(MARGIN-gap)); correct.append(gap>0)
        if k:
            for j in others:
                if j==FAMILY[k]:
                    continue
                gap = distance[k, j]-distance[k, FAMILY[k]]
                margins.append(F.relu(MARGIN-gap)); correct.append(gap>0); families.append(gap>0)
    reconstruction = F.mse_loss(model.decoder(z.flatten(0, 1)), model.prepare(flat))
    return dict(M=float(torch.cat(margins).mean()),
                relations=float(torch.cat(correct).float().mean()),
                family_relations=float(torch.cat(families).float().mean()),
                own_top1=own_top1, reconstruction=float(reconstruction),
                mean_distance=distance.mean(-1).numpy().tolist())


def save(path, model, optimizer, generator, step, identity, monitor):
    path = Path(path)
    state = dict(schema=SCHEMA, identity=identity, step=step,
                 model=model.state_dict(), optimizer=optimizer.state_dict(),
                 generator=generator.get_state(), monitor=copy.deepcopy(monitor))
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(state, tmp); os.replace(tmp, path)
    write(path.with_suffix(path.suffix+'.metadata.json'),
          dict(schema=SCHEMA, sha256=sha(path), identity=identity, step=step))


def load(path, identity):
    path = Path(path)
    meta = json.loads(path.with_suffix(path.suffix+'.metadata.json').read_text())
    if meta['schema']!=SCHEMA or meta['identity']!=identity or meta['sha256']!=sha(path):
        raise ValueError('Incompatible similarity checkpoint')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['schema']!=SCHEMA or state['identity']!=identity or state['step']!=meta['step']:
        raise ValueError('Incompatible similarity state')
    model = MotionSimilarity(); model.load_state_dict(state['model'], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    optimizer.load_state_dict(state['optimizer'])
    generator = torch.Generator().set_state(state['generator'])
    return model, optimizer, generator, state
