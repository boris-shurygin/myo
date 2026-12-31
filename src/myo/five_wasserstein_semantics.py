"""Compare motion responses at fixed codes, invariant to code-specific offsets."""
from __future__ import annotations

import numpy as np


def preferences(scores, ids):
    scores, ids = np.asarray(scores), np.asarray(ids)
    k = scores.shape[1]
    grouped = np.stack([scores[ids==j] for j in range(k)], axis=1)
    # grouped[context/frame, true motion, requested code].
    matrix = np.zeros((k, k), dtype=int)
    pairwise = np.zeros((k, k), dtype=float)
    own_top1 = []
    ties = []
    for code in range(k):
        candidate_scores = grouped[:, :, code]
        winner = candidate_scores.argmax(axis=1)
        matrix[code] = np.bincount(winner, minlength=k)
        own = grouped[:, code, code]
        other = np.delete(candidate_scores, code, axis=1).max(axis=1)
        own_top1.append(float((own>other).mean()))
        ties.append(int(((candidate_scores==candidate_scores.max(axis=1, keepdims=True)).sum(axis=1)>1).sum()))
        for motion in range(k):
            pairwise[code, motion] = float((own>grouped[:, motion, code]).mean()) if motion!=code else 1.
    cross = np.zeros((k, k), dtype=int)
    for motion in range(k):
        cross[motion] = np.bincount(scores[ids==motion].argmax(axis=1), minlength=k)
    return dict(motion_choice_counts=matrix.tolist(),
                own_motion_top1=own_top1, tied_motion_choices=ties,
                own_vs_other_motion_win_fraction=pairwise.tolist(),
                cross_code_choice_counts=cross.tolist())
