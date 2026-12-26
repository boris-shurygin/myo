"""A converged, labelled bone pose must not validate an unbound tissue cache."""

import copy

import pytest

from integrations.unreal.scripts.emil_tutorial_interactive_cache import _states


def test_tutorial_snapshots_require_verified_native_driver(tmp_path):
    boundary = tmp_path / "boundary.json"
    boundary.write_text("[]", encoding="utf-8")
    report = {"finished":True, "ok":True, "native_driver_compatible":True,
        "solver":{"substeps":5, "iterations":20, "quasistatic":True, "curve_override":True},
        "check_interval_gs_sweeps":1000, "drift_threshold_cm":.005,
        "budget_gs_sweeps":30000, "record_start_report_frame":11,
        "states":[{"index":0, "converged":True, "angle_deg":75., "activations":[0.,0.,0.],
            "gs_sweeps":4000, "max_drift_1000_sweeps_cm":.001, "animation_time_s":0.,
            "boundary_file":str(boundary), "report_frame_window":[12,51]}]}
    assert _states(report, (5,20))[0]["angle_deg"] == 75.
    unbound = copy.deepcopy(report)
    unbound["native_driver_compatible"] = False
    with pytest.raises(RuntimeError, match="driver"):
        _states(unbound, (5,20))
    del unbound["native_driver_compatible"]
    with pytest.raises(RuntimeError, match="driver"):
        _states(unbound, (5,20))
    # Existing verified 5x100 snapshots predate the added compatibility field.
    legacy = copy.deepcopy(unbound)
    legacy["solver"]["iterations"] = 100
    assert _states(legacy)[0]["angle_deg"] == 75.
