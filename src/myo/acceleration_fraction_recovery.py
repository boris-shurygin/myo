"""Long-window stopping across local discriminator recoveries, without motor changes."""
from dataclasses import dataclass


@dataclass
class RecoveryMonitor:
    minimum_updates: int = 32768
    patience: int = 6
    updates: int = 0
    stale: int = 0
    score: float | None = None
    mean_score: float | None = None
    bce: float | None = None

    def observe(self, fits):
        self.updates += sum(row['updates'] for row in fits)
        checks = [q for fit in fits for q in [fit['quality'], *fit['trace']]]
        score = max(q['score'] for q in checks)
        mean = max(q['mean_score'] for q in checks)
        bce = min(q['balanced_bce'] for q in checks)
        progress = False
        # Records advance only on meaningful cumulative improvement. A quantized
        # worst-case classification score cannot hide a steadily improving loss.
        if self.score is None or score > self.score+.002:
            self.score = score; progress = True
        if self.mean_score is None or mean > self.mean_score+.0005:
            self.mean_score = mean; progress = True
        if self.bce is None or bce < self.bce*.995:
            self.bce = bce; progress = True
        self.stale = 0 if progress else self.stale+1
        return self.updates >= self.minimum_updates and self.stale >= self.patience
