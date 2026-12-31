"""Controlled retiming pairs for the unchanged reference-conditioned S network."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicHermiteSpline
import torch
from torch.nn import functional as F

from . import motion_similarity as s

TRAIN_RATIOS = (.4, .6, .8, 1., 1.2, 1.4, 1.6, 1.8)
DEV_RATIOS = (.5, .7, .9, 1., 1.1, 1.3, 1.5, 1.7, 1.9)
TRAIN_ENDS = (.66, .72, .78, .84, .90)
DEV_ENDS = (.65, .73, .81, .89)


def retime(spline, end, ratio):
    t = end - ratio * .02 * np.arange(16)
    if t.min() < spline.x[0] - 1e-10 or t.max() > spline.x[-1] + 1e-10:
        raise ValueError('Retiming outside the source motion')
    return np.stack((spline(t) / .05, ratio * spline(t, 1) / .1), -1).astype(np.float32).ravel()


def add_pairs(result, anchor, variants, source, ratios):
    velocity = anchor.reshape(16, 2)[:, 1] * .1
    scale = max(float(np.sqrt(np.mean(velocity ** 2))), .001)
    errors = [float(np.sqrt(np.mean((h.reshape(16, 2)[:, 1] * .1 - velocity) ** 2)) / scale)
              for h in variants]
    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            if abs(errors[i] - errors[j]) < .05:
                continue
            good, bad = (i, j) if errors[i] < errors[j] else (j, i)
            result['windows'].append(np.stack((anchor, variants[good], variants[bad])))
            result['gap'].append(errors[bad] - errors[good])
            result['source'].append(source)
            result['ratios'].append([ratios[good], ratios[bad]])


def pair_bank(data, split, *, ideal=False):
    result = dict(windows=[], gap=[], source=[], ratios=[])
    ratios = TRAIN_RATIOS if split == 'train' else DEV_RATIOS
    if ideal:
        if split != 'train':
            raise ValueError('Ideal examples are training-only')
        for skill in range(1, 5):
            anchor = s.canonical()[skill]
            variants = [anchor * ratio for ratio in ratios]
            add_pairs(result, anchor, variants, f'ideal/{skill}', ratios)
    else:
        ends = TRAIN_ENDS if split == 'train' else DEV_ENDS
        for demo in data['demonstrations'][split]:
            if not demo['skill']:
                continue
            trace = np.asarray(demo['trace'], dtype=float)
            spline = CubicHermiteSpline(trace[:, 13] * .02, trace[:, 1], trace[:, 2], extrapolate=False)
            source = f"{split}/{demo['skill']}/{demo['context']}"
            for end in ends:
                anchor = retime(spline, end, 1.)
                variants = [retime(spline, end, ratio) for ratio in ratios]
                add_pairs(result, anchor, variants, source, ratios)
    result['windows'] = np.asarray(result['windows'], dtype=np.float32)
    result['gap'] = np.asarray(result['gap'], dtype=np.float32)
    result['ratios'] = np.asarray(result['ratios'], dtype=np.float32)
    assert len(result['windows']) and np.isfinite(result['windows']).all()
    assert not any('/0/' in x for x in result['source'])
    return result


def tempo_batch(physical, ideal, generator):
    batches = []
    for bank in (physical, ideal):
        ix = torch.randint(len(bank['gap']), (64,), generator=generator).numpy()
        batches.append((bank['windows'][ix], bank['gap'][ix]))
    return (torch.as_tensor(np.concatenate([b[0] for b in batches])),
            torch.as_tensor(np.concatenate([b[1] for b in batches])))


def ordinal(distances_good, distances_bad, gaps):
    return F.relu(.1 * gaps.clamp_max(1) + distances_good - distances_bad).mean()


def tempo_terms(model, windows, gaps):
    z = model.encode(windows.reshape(-1, 32)).reshape(-1, 3, 16)
    dg = (z[:, 0] - z[:, 1]).square().sum(-1) / 4
    db = (z[:, 0] - z[:, 2]).square().sum(-1) / 4
    return ordinal(dg, db, gaps), db - dg


def update(model, optimizer, family_batch, temporal_batch, weight):
    histories, skill = family_batch
    latent = model.encode(histories)
    anchor, own, near, far = latent.chunk(4)
    distances = torch.stack([(anchor - x).square().sum(-1) / 4 for x in (own, near, far)], -1)
    family = s.rank_loss(distances, skill, 'family')
    reconstruction = F.mse_loss(model.decoder(latent), model.prepare(histories))
    temporal = tempo_terms(model, *temporal_batch)[0] if weight else family.new_zeros(())
    loss = family + .1 * reconstruction + weight * temporal
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite S tempo loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite S tempo gradients')
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite S tempo parameters')
    return dict(loss=float(loss.detach()), family=float(family.detach()),
                reconstruction=float(reconstruction.detach()), tempo=float(temporal.detach()), grad_norm=float(norm))


@torch.no_grad()
def metrics(model, dev, temporal):
    family = s.dev_metrics(model, dev)
    hinges, gaps = [], []
    for start in range(0, len(temporal['gap']), 1024):
        batch = torch.as_tensor(temporal['windows'][start:start + 1024])
        gap = torch.as_tensor(temporal['gap'][start:start + 1024])
        loss, score_gap = tempo_terms(model, batch, gap)
        hinges.extend([float(loss)] * len(batch))
        gaps.extend(score_gap.tolist())
    gaps = np.asarray(gaps)
    temporal_M = float(np.mean(hinges))
    return dict(M=family['M'] + temporal_M, family=family,
                tempo=dict(M=temporal_M, correct=int((gaps > 1e-4).sum()),
                           inverted=int((gaps < -1e-4).sum()), flat=int((abs(gaps) <= 1e-4).sum()),
                           total=len(gaps), mean_S_gap=float(gaps.mean())))
