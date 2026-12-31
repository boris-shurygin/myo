"""Adaptive stopping for the normalized CALM curriculum (no physics changes)."""
from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path


@dataclass
class Progress:
    reference: dict = field(default_factory=dict)
    stale: int = 0
    ready_streak: int = 0

    def observe(self, result, *, initial=False, retained=True):
        improved = False
        for split in ('train', 'validation'):
            r = result[split]
            candidate = dict(passed=r['passed'], moving=r['moving_passed'],
                             rmse=r['mean_position_rmse_mm'])
            if split not in self.reference:
                self.reference[split] = candidate
                continue
            anchor = self.reference[split]
            for key in ('passed', 'moving'):
                if candidate[key] > anchor[key]:
                    anchor[key] = candidate[key]; improved = True
            # Accumulate small improvements against the last significant minimum.
            if candidate['rmse'] <= anchor['rmse']*.98:
                anchor['rmse'] = candidate['rmse']; improved = True
        ready = retained and all(r['passed'] == r['total'] and not r['failures'] for r in result.values())
        if initial:
            # Re-evaluating a checkpoint cannot erase previously accumulated patience.
            if not self.reference:
                raise ValueError('Missing initial metrics')
        else:
            self.stale = 0 if improved else self.stale+1
            self.ready_streak = self.ready_streak+1 if ready else 0
        return improved, ready

    def state(self):
        return asdict(self)


def protocol_contract():
    return dict(schema='myo.calm_value_protocol.v1', evaluation_steps=8192,
        minimum_steps=32768, patience_checks=4, significant_rmse_fraction=.02,
        progress='new train/dev total or moving pass record, or cumulative 2% RMSE improvement',
        success='all current train/dev cases pass twice, preserving previously passed smaller-stage cases',
        exploration='one k729->k81 phase after plateau; same Beta for sample/log_prob/entropy/KL; '
                    'one evaluation block must improve the historical records before continuation',
        budget='no final fixed transition cap; success, engineering plateau, or D/numerical failure',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
