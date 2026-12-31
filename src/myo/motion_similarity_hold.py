"""Ordered coherent hold drift, added to the unchanged family and tempo loss."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicHermiteSpline
import torch
from torch.nn import functional as F

from . import motion_similarity as s
from . import motion_similarity_tempo as t

TRAIN_SPEEDS = np.array([0, *[x * sign for x in (1, 3, 6, 9, 12, 18, 24, 30) for sign in (-1, 1)]])
DEV_SPEEDS = np.array([0, *[x * sign for x in (.5, 2, 4.5, 7.5, 10.5, 15, 21, 27) for sign in (-1, 1)]])


def drift(anchor, speed_mm_s):
    h = anchor.reshape(16, 2).copy()
    u = speed_mm_s / 1000
    h[:, 0] += u * (-.02 * np.arange(16)) / .05
    h[:, 1] += u / .1
    return h.ravel()


def pair_bank(data, split, *, ideal=False):
    result = dict(windows=[], gap=[], source=[], ratios=[])
    speeds = TRAIN_SPEEDS if split == 'train' else DEV_SPEEDS
    anchors = []
    if ideal:
        assert split == 'train'
        anchors.append((s.canonical()[0], 'ideal/hold'))
    else:
        ends = t.TRAIN_ENDS if split == 'train' else t.DEV_ENDS
        for demo in data['demonstrations'][split]:
            if demo['skill'] != 0:
                continue
            trace = np.asarray(demo['trace'], dtype=float)
            spline = CubicHermiteSpline(trace[:, 13] * .02, trace[:, 1], trace[:, 2], extrapolate=False)
            for end in ends:
                anchors.append((t.retime(spline, end, 1.), f"{split}/0/{demo['context']}"))
    for anchor, source in anchors:
        variants = [drift(anchor, u) for u in speeds]
        for i in range(len(speeds)):
            for j in range(i + 1, len(speeds)):
                errors = abs(speeds[[i, j]]) / 12
                if abs(errors[0] - errors[1]) < .05:
                    continue
                good, bad = (i, j) if errors[0] < errors[1] else (j, i)
                result['windows'].append(np.stack((anchor, variants[good], variants[bad])))
                result['gap'].append(float(abs(errors[0] - errors[1])))
                result['source'].append(source)
                result['ratios'].append([float(speeds[good]), float(speeds[bad])])
    for key in ('windows', 'gap', 'ratios'):
        result[key] = np.asarray(result[key], dtype=np.float32)
    assert len(result['gap']) and np.isfinite(result['windows']).all()
    return result


def update(model, optimizer, family_batch, temporal_batch, hold_batch, weight):
    histories, skill = family_batch
    latent = model.encode(histories)
    anchor, own, near, far = latent.chunk(4)
    distances = torch.stack([(anchor - x).square().sum(-1) / 4 for x in (own, near, far)], -1)
    family = s.rank_loss(distances, skill, 'family')
    reconstruction = F.mse_loss(model.decoder(latent), model.prepare(histories))
    temporal = t.tempo_terms(model, *temporal_batch)[0]
    hold = t.tempo_terms(model, *hold_batch)[0] if weight else family.new_zeros(())
    loss = family + .1 * reconstruction + temporal + weight * hold
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite S hold loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite S hold gradient')
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite S hold parameters')
    return dict(loss=float(loss.detach()), family=float(family.detach()), reconstruction=float(reconstruction.detach()),
                tempo=float(temporal.detach()), hold=float(hold.detach()), grad_norm=float(norm))


@torch.no_grad()
def metrics(model, dev, temporal, hold):
    result = t.metrics(model, dev, temporal)
    result['hold'] = t.metrics(model, dev, hold)['tempo']
    result['M'] += result['hold']['M']
    return result
