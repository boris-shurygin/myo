"""Per-skill progress and complete exploration/consolidation cycles (v1.0)."""
from __future__ import annotations

from dataclasses import dataclass, field


SETTINGS = dict(study='FIVE-SKILLS-CONTINUATION-01', version='1.0',
                interval=8192, minimum_narrow=32768, probe_steps=8192,
                patience=4, relative_progress=.02, family_absolute_progress=.002,
                failed_cycles=2, lr_ceiling=7.5e-6,
                concentration=dict(narrow=729., probe=81.), motor_cap=1048576,
                discriminator_cap=1048576, success_confirmations=2)


def case_id(case):
    return f"{case['split']}:{case['skill']}:{case['context']}"


def passed_ids(panel):
    return {case_id(c) for c in panel['cases'] if c['passed']}


def family_errors(panel):
    groups = {}
    for case in panel['cases']:
        groups.setdefault(case['name'], []).append(case['M'])
    return {name: sum(values)/len(values) for name, values in groups.items()}


def rank(panel, protected):
    """Protect the parent's passed cases before optimizing success count and M."""
    return [panel['failures'], len(set(protected)-passed_ids(panel)),
            -panel['successes'], panel['mean_profile_mse']]


@dataclass
class CycleMonitor:
    phase: str
    phase_start: int
    anchor: float
    family_anchors: dict
    protected: list
    seen_passes: list
    stale: int = 0
    confirmations: int = 0
    cycle: int = 0
    failed_cycles: int = 0
    cycle_progress: bool = False
    last_progress: list = field(default_factory=list)

    @classmethod
    def start(cls, steps, panel):
        passed = sorted(passed_ids(panel))
        return cls('narrow', steps, panel['mean_profile_mse'], family_errors(panel),
                   passed, passed.copy())

    def observe(self, steps, panel):
        passed = not panel['failures'] and panel['successes'] == panel['total']
        self.confirmations = self.confirmations+1 if passed else 0
        self.last_progress = []
        if self.confirmations >= SETTINGS['success_confirmations']:
            return 'success'
        elapsed = steps-self.phase_start
        if self.phase == 'probe':
            if elapsed >= SETTINGS['probe_steps']:
                self.phase, self.phase_start, self.stale = 'narrow', steps, 0
            return None

        eligible = not panel['failures'] and not (set(self.protected)-passed_ids(panel))
        if eligible:
            m = panel['mean_profile_mse']
            if self.anchor-m >= SETTINGS['relative_progress']*self.anchor and m < self.anchor:
                self.anchor = m
                self.last_progress.append('aggregate')
            for name, value in family_errors(panel).items():
                old = self.family_anchors[name]
                threshold = max(SETTINGS['family_absolute_progress'],
                                SETTINGS['relative_progress']*old)
                if old-value >= threshold:
                    self.family_anchors[name] = value
                    self.last_progress.append(name)
            novel = passed_ids(panel)-set(self.seen_passes)
            if novel:
                self.seen_passes = sorted(set(self.seen_passes)|novel)
                self.last_progress.extend(sorted(novel))
        self.stale = 0 if self.last_progress else self.stale+1
        if self.cycle and self.last_progress:
            self.cycle_progress = True
        if elapsed < SETTINGS['minimum_narrow'] or self.stale < SETTINGS['patience']:
            return None
        if self.cycle:
            self.failed_cycles = 0 if self.cycle_progress else self.failed_cycles+1
            if self.failed_cycles >= SETTINGS['failed_cycles']:
                return 'motor_plateau'
        self.cycle += 1
        self.cycle_progress = False
        self.phase, self.phase_start, self.stale = 'probe', steps, 0
        return None


def configure(model, phase):
    model.learning_rate = min(float(model.learning_rate), SETTINGS['lr_ceiling'])
    model._setup_lr_schedule()
    for group in model.policy.optimizer.param_groups:
        group['lr'] = model.learning_rate
    model.concentration = SETTINGS['concentration'][phase]
    model.install_exploration()
