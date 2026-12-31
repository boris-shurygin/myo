"""Regression: aggregate plateau must not hide a skill or skip consolidation."""
from dataclasses import asdict

from myo.five_skill_continuation import CycleMonitor, rank


def panel(errors=(1., 1., 1., 1., .1), passed=(True, True, True, True, False)):
    cases = [dict(split='train', skill=k, context=0, name=str(k), M=m,
                  passed=p, failed=False) for k, (m, p) in enumerate(zip(errors, passed))]
    return dict(cases=cases, mean_profile_mse=sum(errors)/5, failures=0,
                successes=sum(passed), total=5)


def test_family_record_is_cumulative_guarded_and_survives_resume():
    initial = panel()
    m = CycleMonitor.start(188416, initial)
    # 50% skill improvement is only 1.22% aggregate improvement.
    assert m.observe(196608, panel((1, 1, 1, 1, .05))) is None
    assert m.last_progress == ['4'] and m.anchor == initial['mean_profile_mse']
    m = CycleMonitor(**asdict(m))
    m.observe(204800, panel((1, 1, 1, 1, .049)))
    assert not m.last_progress and m.family_anchors['4'] == .05
    m.observe(212992, panel((1, 1, 1, 1, .047)))
    assert m.last_progress == ['4']
    lost = panel((.5, .5, .5, .5, .01), (False, True, True, True, True))
    m.observe(221184, lost)
    assert not m.last_progress and m.family_anchors['4'] == .047
    assert rank(initial, m.protected) < rank(lost, m.protected)


def test_probe_always_has_narrow_stage_and_two_failed_cycles_are_required():
    p = panel()
    m = CycleMonitor.start(0, p)
    for step in range(8192, 32769, 8192):
        assert m.observe(step, p) is None
    assert m.phase == 'probe' and m.cycle == 1
    assert m.observe(40960, p) is None
    assert m.phase == 'narrow' and m.failed_cycles == 0
    for step in range(49152, 73729, 8192):
        assert m.observe(step, p) is None
    assert m.phase == 'probe' and m.cycle == 2 and m.failed_cycles == 1
    assert m.observe(81920, p) is None
    for step in range(90112, 106497, 8192):
        assert m.observe(step, p) is None
    assert m.observe(114688, p) == 'motor_plateau'
    assert m.phase == 'narrow' and m.failed_cycles == 2
