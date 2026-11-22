"""The live viewer clock advances real delayed muscles and a free MuJoCo curl."""

from pathlib import Path
import math
import io
import sys
from types import SimpleNamespace

import pytest

from myo.emil_live import EmilExercise
from myo.emil_tissue import biceps_fiber_drive


@pytest.mark.skipif(sys.platform != "win32", reason="The UE stdio bridge is Windows-specific")
def test_live_bridge_accepts_slow_initialization_but_bounds_step_wait(monkeypatch, tmp_path):
    from integrations.unreal.scripts import emil_live_bridge as transport

    now = [0.]
    process = SimpleNamespace(stdin=io.StringIO(), stdout=(), returncode=None)
    process.poll = lambda: process.returncode
    process.wait = lambda timeout: setattr(process, "returncode", 0)
    monkeypatch.setattr(transport, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(transport.subprocess, "Popen", lambda *a, **k: process)
    bridge = transport.LiveBridge(Path.cwd(), tmp_path)
    try:
        now[0] = 6.
        assert bridge.take() is None  # A cold first state must not hit the step deadline.
        state = {"packet": {"sequence": 50}}
        bridge.messages.put(state)
        assert bridge.take() == state
        bridge.request()
        now[0] = 12.
        with pytest.raises(RuntimeError, match="step response exceeded 5 seconds"):
            bridge.take()
    finally:
        bridge.close()


@pytest.mark.parametrize("biceps_only", [False, True])
def test_emil_isometric_delay_then_free_heuristic_episode(biceps_only):
    if not Path("data/myoarm").exists():
        pytest.skip("Prepare the pinned local MyoArm model first")
    exercise = EmilExercise(biceps_only=biceps_only)
    try:
        baseline = exercise.advance(50)
        calibration = {"reference_fiber_length_m": {m["name"]: m["fiber_length_m"]
            for m in baseline["packet"]["muscles"] if m["name"] in ("BIClong", "BICshort")},
            "minimum_preferred_fiber_ratio": .5}
        onset = exercise.advance(26)
        muscle = onset["packet"]["muscles"][0]
        assert muscle["excitation_command"] == .85
        assert muscle["excitation_delayed"] == 0
        assert muscle["activation"] < .01
        active = exercise.advance(74)
        assert active["packet"]["muscles"][0]["activation"] > .84
        brachialis = next(m for m in active["packet"]["muscles"] if m["name"] == "BRA")
        assert brachialis["activation"] < .001 if biceps_only else brachialis["activation"] > .84
        assert active["packet"]["joints"][0]["angle_rad"] == baseline["packet"]["joints"][0]["angle_rad"]
        assert biceps_fiber_drive(active["packet"], calibration)["value"] > biceps_fiber_drive(baseline["packet"], calibration)["value"] + .1
        released = exercise.advance(150)
        assert released["packet"]["muscles"][0]["activation"] < .001
        lower = exercise.advance(150)
        assert lower["phase"] == "curl"
        assert lower["packet"]["episode"] == released["packet"]["episode"] + 1
        assert 50 < math.degrees(lower["packet"]["joints"][0]["angle_rad"]) < 70
        raised = exercise.advance(200)
        assert 125 < math.degrees(raised["packet"]["joints"][0]["angle_rad"]) < 135
        assert raised["packet"]["muscles"][0]["tendon_length_m"] > 0
        # Activation falls while the physical contractile element keeps shortening.
        # A renderer driven by activation alone reversed the visible contraction.
        assert raised["packet"]["muscles"][0]["activation"] < lower["packet"]["muscles"][0]["activation"]
        assert biceps_fiber_drive(raised["packet"], calibration)["value"] > biceps_fiber_drive(lower["packet"], calibration)["value"] + .25
    finally:
        exercise.close()
