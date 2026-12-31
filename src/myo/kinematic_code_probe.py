"""Read-only reference-label construction and supervised code readouts."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .vertical_servo_calm import reference

OFFSETS = np.array([0, 1, 3])
SCALE = np.tile([.005, .01], 3)


def reference_bank(records):
    result = {}
    for split, clips in records.items():
        raw, target, names, families, frames = [], [], [], [], []
        for clip in clips:
            for frame in range(210):
                raw.append(reference(clip, frame))
                target.append(clip['pairs'][frame+OFFSETS].ravel())
                names.append(clip['name'])
                families.append(clip['family'])
                frames.append(frame)
        result[split] = dict(raw=np.asarray(raw), target=np.asarray(target, dtype=np.float64),
            name=np.asarray(names), family=np.asarray(families), frame=np.asarray(frames))
    return result


def normalization(x, enabled=True):
    return ((x.mean(0), np.maximum(x.std(0), 1e-6)) if enabled else
            (np.zeros(x.shape[1]), np.ones(x.shape[1])))


def decoder(width):
    return nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 128),
                         nn.SiLU(), nn.Linear(128, 6)).double()


def ridge_fit(x, y):
    mean, std = normalization(x)
    design = np.c_[(x-mean)/std, np.ones(len(x))]
    penalty = np.eye(design.shape[1])*1e-6
    penalty[-1, -1] = 0
    weights = np.linalg.solve(design.T@design/len(x)+penalty, design.T@(y/SCALE)/len(x))
    return dict(mean=mean, std=std, weights=weights)


def ridge_predict(fit, x):
    return np.c_[(x-fit['mean'])/fit['std'], np.ones(len(x))]@fit['weights']*SCALE


def interpolation(raw):
    pairs = raw.reshape(-1, 21, 2).astype(np.float64)*[.05, .1]
    return np.stack([(1-fraction)*pairs[:, 3]+fraction*pairs[:, 4]
                     for fraction in (0., .2, .6)], axis=1).reshape(-1, 6)


def metrics(prediction, bank):
    error = prediction-bank['target']
    rows = []
    for name in dict.fromkeys(bank['name']):
        selected = bank['name'] == name
        rmse = np.sqrt(np.mean(error[selected].reshape(-1, 3, 2)**2, axis=0))
        rows.append(dict(name=str(name), family=str(bank['family'][selected][0]),
            rmse_mm_mm_s=(1000*rmse).tolist(), M=float(np.mean((error[selected]/SCALE)**2)),
            passed=bool((rmse[:, 0] <= .001).all() and (rmse[:, 1] <= .002).all())))
    return dict(M=float(np.mean([row['M'] for row in rows])),
        rmse_mm_mm_s=np.mean([row['rmse_mm_mm_s'] for row in rows], axis=0).tolist(),
        passed=sum(row['passed'] for row in rows), total=len(rows), cases=rows)
