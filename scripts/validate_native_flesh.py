"""Independently verify saved native UE output against its MuJoCo trace."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rotation(target):
    values = np.empty(9)
    mujoco.mju_quat2Mat(values, np.asarray(target["quaternion_xyzw"])[[3, 0, 1, 2]])
    return values.reshape(3, 3)


def validate(output):
    summary, report = read(output / "summary.json"), read(output / "native.json")
    assert summary["status"] == "completed" and summary["editor_exit_code"] == 0, "UE run failed"
    assert summary["active_processes_after_stop"] == 0 and not summary["fatal_log_lines"]
    assert report["ok"] and report["deformer"] == "native_chaos_flesh"
    assert report["persisted_solver_connection"] and report["physics_feedback"] is False
    source = read(ROOT / "data/unreal/native_biceps/input.json")
    assert report["source_sha256"] == source["source_sha256"]
    rigged = report.get("rigged", False)
    trace = read(ROOT / "data/unreal/native_biceps" / ("motion.json" if rigged else "trace.json"))
    topology = read(output / "native-topology.json")
    triangles = np.asarray(topology["triangles"], dtype=np.intp)
    labels = ("initial", "hold90", "flex130", "coactivation130", "return90") if rigged else ("relaxed", "active", "release_early", "released")
    base = np.asarray(read(output / f"native-{labels[0]}-vertices.json"))
    assert base.shape == (topology["vertices"], 3) and triangles.shape[1] == 3
    # These masks identify actual native boundary corners, including duplicates.
    origin = base[:, 2] >= source["caps"]["origin_min_z"]
    insertion = base[:, 2] <= source["caps"]["insertion_max_z"]
    assert origin.sum() > 3 and insertion.sum() > 3
    if rigged:
        first = trace["radius_in_canonical"][0]
        local = (base[insertion] - first["position_cm"]) @ rotation(first)
    result = {}
    for label in labels:
        state = report["states"][label]
        points = np.asarray(read(output / f"native-{label}-vertices.json"))
        assert points.shape == base.shape and np.isfinite(points).all()
        frame = trace["frames"][state["source_sequence"]]
        muscle = next(m for m in frame["muscles"] if m["name"] == "BICshort")
        assert state["source_muscle"] == muscle, "Native report changed physical telemetry"
        assert abs(state["actual_curve"] - muscle["activation"]) < .002
        rms = float(np.sqrt(np.mean(np.sum((points - base)**2, axis=1))))
        assert abs(rms - state["rms_displacement_cm"]) < 1e-7
        a, b, c = (points[triangles[:, i]] for i in range(3))
        volume = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6))
        assert abs(volume - state["surface_volume_abs_cm3"]) < 1e-7
        drift = float(np.max(np.linalg.norm(points[origin] - base[origin], axis=1)))
        assert drift <= .02
        if rigged:
            target = trace["radius_in_canonical"][state["source_sequence"]]
            expected = local @ rotation(target).T + target["position_cm"]
            error = float(np.max(np.linalg.norm(points[insertion] - expected, axis=1)))
            assert error < .06, f"Native insertion disagrees with independent MuJoCo pose: {error} cm"
            assert abs(state["source_angle_deg"] - np.rad2deg(frame["joints"][0]["angle_rad"])) < 1e-7
        else:
            error = float(np.max(np.linalg.norm(points[insertion] - base[insertion], axis=1)))
            assert error < .001
        if not report["null_rhi"]:
            assert (output / f"native-{label}.png").is_file()
        result[label] = {"rms_displacement_cm": rms, "volume_cm3": volume, "insertion_error_cm": error}
    volumes = [s["volume_cm3"] for s in result.values()]
    assert (max(volumes) - min(volumes)) / volumes[0] < .05, "Native boundary volume changed by more than the prototype budget"
    if rigged:
        assert report["states"]["flex130"]["source_angle_deg"] > 125
    else:
        assert result["active"]["rms_displacement_cm"] > .001
        assert result["released"]["rms_displacement_cm"] < .1 * result["active"]["rms_displacement_cm"]
    result = {"ok": True, "rigged": rigged, "null_rhi": report["null_rhi"], "states": result,
        "scope": "Native output consistency and attachment check, not anatomical calibration or contact validation"}
    (output / "independent-validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(validate(parser.parse_args().output), indent=2))
