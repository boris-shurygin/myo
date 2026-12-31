"""Independently measure the saved native Flesh boundary and source agreement."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def physical_curves(packet):
    a = {m["name"]: m["activation"] for m in packet["muscles"]}
    return {"EmilBiceps": (a["BIClong"] + a["BICshort"]) / 2, "EmilBrachialis": a["BRA"],
            "EmilTricepsLong": a["TRIlong"], "EmilTricepsLateral": a["TRIlat"], "EmilTricepsMedial": a["TRImed"]}

ROOT = Path(__file__).resolve().parents[1]


def validate(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "emil.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed" or summary.get("editor_exit_code") != 0:
        raise ValueError("Engine run did not finish successfully")
    if summary.get("fatal_log_lines") or summary.get("active_processes_after_stop") != 0 or not report["ok"]:
        raise ValueError("Engine error, failed probe or surviving process")
    motion_path = ROOT / "data/epic/emil/motion.json"
    if hashlib.sha256(motion_path.read_bytes()).hexdigest() != report["motion_sha256"]:
        raise ValueError("Different MuJoCo exercise")
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    states = report["states"]
    required = {"relaxed", "relaxed-subcutaneous", "relaxed-skin", "active-muscles",
                "active-subcutaneous", "active-skin", "released", "flexed", "lowered"}
    if not required <= set(states):
        raise ValueError("Exercise/layer captures missing")
    for label, state in states.items():
        source = state["source_packet"] if report.get("live_mujoco") else motion["frames"][state["source_index"]]
        angle = np.rad2deg(source["joints"][0]["angle_rad"])
        if abs(state["actual_angle_deg"] - angle) > 1:
            raise ValueError("Rendered elbow differs from physical source")
        expected = physical_curves(source)
        for name, value in state["curves"].items():
            if abs(value - expected[name]) > .025:
                raise ValueError("Activation curve mismatch")
        if summary["stage"] == "render-emil" and not Path(state["frame"]).is_file():
            raise ValueError("Missing rendered frame " + label)
    iso = [states[n]["actual_angle_deg"] for n in ("relaxed", "active-muscles", "active-skin", "released")]
    if np.ptp(iso) > .05 or states["active-muscles"]["curves"]["EmilBiceps"] < .8:
        raise ValueError("Isometric activation not demonstrated at the same bone pose")
    if states["flexed"]["actual_angle_deg"] < 125 or states["lowered"]["actual_angle_deg"] > 95:
        raise ValueError("Raise/lower cycle not demonstrated")
    def points(label):
        array = np.asarray(json.loads((directory / f"emil-{label}-vertices.json").read_text()))
        if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
            raise ValueError("Invalid native boundary " + label)
        return array
    base = points("relaxed")
    result = {"ok": True, "boundary_corners": len(base), "same_pose_angle_span_deg": float(np.ptp(iso)),
              "source": "Saved native Chaos Flesh procedural boundary; no custom geometry solver"}
    if report.get("live_mujoco"):
        records = [json.loads(line) for line in (directory / "live-mujoco-state.jsonl").read_text().splitlines()]
        packets = {s["packet"]["sequence"]: s["packet"] for s in records}
        for state in states.values():
            if packets[state["source_index"]] != state["source_packet"]:
                raise ValueError("Displayed physical state differs from the live MuJoCo process")
        samples = [json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()]
        child = [p for s in samples for p in s.get("job", {}).get("processes", []) if p["pid"] == report["mujoco_pid"]]
        affinity = (1 << summary["settings"]["cores"]) - 1
        if not child or any(p["affinity_mask"] != affinity for p in child):
            raise ValueError("Live MuJoCo was not measured under the same job affinity")
        result["live_mujoco"] = {"packets": len(records), "pid": report["mujoco_pid"], "guarded_affinity_mask": affinity}
    for name in ("active-muscles", "released", "flexed", "lowered"):
        p = points(name)
        if p.shape != base.shape:
            raise ValueError("Native boundary topology changed")
        distance = np.linalg.norm(p - base, axis=1)
        result[name] = {"rms_cm": float(np.sqrt(np.mean(distance**2))), "max_cm": float(distance.max())}
    if result["active-muscles"]["rms_cm"] < .02:
        raise ValueError("No measured native response to isometric activation")
    if not {1, 2, 3} <= {event["layer"] for event in report["layer_changes"]}:
        raise ValueError("Layer switching not exercised")
    if summary["stage"] == "render-emil":
        from PIL import Image
        before = np.asarray(Image.open(states["relaxed-skin"]["frame"]).convert("RGB"), dtype=float)
        after = np.asarray(Image.open(states["active-skin"]["frame"]).convert("RGB"), dtype=float)
        # Exclude the camera HUD. This measures actual UE pixels without editing images.
        difference = np.abs(after[30:600, 300:1000] - before[30:600, 300:1000])
        result["skin_same_pose_pixels"] = {"mean_abs_rgb": float(difference.mean()),
                                          "changed_pixels_above_6": int(np.count_nonzero(difference.max(axis=2) > 6))}
        if result["skin_same_pose_pixels"]["changed_pixels_above_6"] < 50:
            raise ValueError("No visible skin response measured at the fixed bone pose")
    (directory / "independent-validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(validate(parser.parse_args().directory), indent=2))
