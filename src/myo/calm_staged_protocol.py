"""Explicit acquisition/consolidation schedule for the small CALM repertoire."""
from dataclasses import dataclass

from .calm_training_protocol import Progress


@dataclass(frozen=True)
class Phase:
    skills: int
    learning_rate: float
    concentration: float


PHASES = {
    'discover': Phase(7, 3e-4, 1.),
    'stabilize': Phase(7, 3e-5, 81.),
    'acquire': Phase(7, 1.5e-5, 729.),
    'refine': Phase(7, 7.5e-6, 729.),
    'probe': Phase(7, 7.5e-6, 81.),
    'expanded': Phase(7, 7.5e-6, 81.),
    'fast': Phase(9, 7.5e-6, 729.),
    'fast_probe': Phase(9, 7.5e-6, 81.),
    'fast_expanded': Phase(9, 7.5e-6, 81.),
}


def next_phase(phase, elapsed, progress, improved):
    """Return an explicit strategy change or a terminal reason, only at evals."""
    if progress.ready_streak >= 2:
        return 'fast' if PHASES[phase].skills == 7 else 'ready_twice'
    if phase in ('discover', 'stabilize'):
        if elapsed >= 32768:
            return {'discover': 'stabilize', 'stabilize': 'acquire'}[phase]
    elif phase in ('probe', 'fast_probe'):
        if elapsed >= 8192:
            if not improved:
                return 'plateau_after_exploration_probe'
            return 'expanded' if phase == 'probe' else 'fast_expanded'
    elif elapsed >= 32768 and progress.stale >= 4:
        return {'acquire': 'refine', 'refine': 'probe', 'fast': 'fast_probe',
                'expanded': 'train_development_plateau',
                'fast_expanded': 'train_development_plateau'}[phase]
    return None


def new_progress(previous=None, *, changed_bank=False):
    if changed_bank or previous is None:
        return Progress()
    # Keep high-water marks; a new explicitly recorded strategy gets fresh
    # patience. A mere checkpoint resume never calls this function.
    return Progress(reference=previous.state()['reference'])
