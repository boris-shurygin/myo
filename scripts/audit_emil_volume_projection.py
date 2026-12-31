"""Algebra-only coupled volume projection on a saved native failure.

This is not a Flesh solve. Greedy colors are built here and need not equal
Chaos's native ordering. Use the native mesh fixture to validate the plugin.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection


def signed_volume(points, cells):
    a, b, c, d = (points[cells[:, i]].astype(float) for i in range(4))
    return np.einsum('ij,ij->i', np.cross(b-a, c-a), d-a)/6


def audit(directory, output):
    report = json.loads((directory/'native-solve.json').read_text(encoding='utf-8'))
    source = report['native_source']
    if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
        raise RuntimeError('The saved projection source changed')
    native = NativeCollection(source['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3)
    cells = native.read('Tetrahedral', 'Tetrahedron', 33, 4, '<i4')
    mass = native.read('Vertices', 'Mass', 9).ravel().astype(float)
    fixed = native.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    inverse = np.where(fixed, 0., 1/mass)
    initial = np.load(directory/'failed-particles.npy').astype(np.float32)
    points = initial.copy()
    volume = signed_volume(rest, cells)
    sign, measure = np.sign(volume), np.abs(volume)
    lambdas = np.zeros(len(cells))
    # A vertex bit mask excludes constraints sharing a movable particle.
    masks = [0]*len(rest)
    batches = []
    for i, cell in enumerate(cells):
        free = cell[~fixed[cell]]
        used = 0
        for v in free:
            used |= masks[v]
        bit = 1
        color = 0
        while used & bit:
            color += 1
            bit <<= 1
        if color == len(batches):
            batches.append([])
        batches[color].append(i)
        for v in free:
            masks[v] |= bit
    batches = [np.array(b, dtype=int) for b in batches]
    rows = []
    for sweep in range(1, 65):
        for ids in batches:
            selected = cells[ids]
            a, b, c, d = (points[selected[:, j]].astype(float) for j in range(4))
            constraint = sign[ids]*np.einsum('ij,ij->i', np.cross(b-a, c-a), d-a)/6-.2*measure[ids]
            eligible = (constraint < 0) | (lambdas[ids] > 0)
            ids, selected, a, b, c, d, constraint = (x[eligible] for x in (ids, selected, a, b, c, d, constraint))
            if not len(ids):
                continue
            grad = np.zeros((len(ids), 4, 3))
            grad[:, 1] = np.cross(c-a, d-a)
            grad[:, 2] = np.cross(d-a, b-a)
            grad[:, 3] = np.cross(b-a, c-a)
            grad[:, 0] = -grad[:, 1:].sum(1)
            grad *= sign[ids, None, None]/6
            denominator = (inverse[selected]*np.sum(grad**2, axis=2)).sum(1)
            delta = np.zeros(len(ids))
            valid = denominator >= 1e-24
            delta[valid] = np.maximum(0., lambdas[ids[valid]]-constraint[valid]/denominator[valid])-lambdas[ids[valid]]
            lambdas[ids] += delta
            movement = grad*(inverse[selected]*delta[:, None])[:, :, None]
            for j in range(4):
                free = inverse[selected[:, j]] > 0
                points[selected[free, j]] += movement[free, j].astype(np.float32)
        if sweep in (1, 2, 8, 16, 32, 64):
            j = sign*signed_volume(points, cells)/measure
            rows.append(dict(passes=sweep, minimum_J=float(j.min()), inverted=int((j <= 0).sum()),
                             below_floor=int((j < .1999).sum()),
                             fixed_point_error_cm=float(np.linalg.norm(points[fixed]-initial[fixed], axis=1).max(initial=0)),
                             maximum_movement_cm=float(np.linalg.norm(points-initial, axis=1).max())))
            print(rows[-1], flush=True)
    result = dict(source=source, failure_snapshot=str(directory/'failed-particles.npy'),
                  colors=len(batches), rows=rows, fem_run=False, geometry_accepted=False,
                  scope='NumPy inequality projection only, with independent greedy coloring and float32 positions. '
                        'Neither native validation nor elastic/contact equilibrium; no source changes.')
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.directory, args.output)
