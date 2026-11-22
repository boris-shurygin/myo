"""Measure native FEM endpoint drift against the moving Emil skeleton (cm)."""

import argparse
import json
from pathlib import Path

import numpy as np
import mujoco


ROOT = Path(__file__).resolve().parents[1]


def rotation(xyzw):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, np.asarray(xyzw)[[3, 0, 1, 2]])
    return result.reshape(3, 3)


def audit(output, check=False):
    native = json.loads((output / "native-rest-boundaries.json").read_text())
    source_path = output / "source-attachments.json"
    source = json.loads((source_path if source_path.exists() else ROOT / "data/epic/emil/audit.json").read_text())
    geometry = json.loads((ROOT / "data/epic/emil/geometry.json").read_text())
    rest_bones = {b["name"]: b for b in geometry["bones"]}
    report = json.loads((output / "emil.json").read_text())
    state_points = {label: np.asarray(json.loads((output / f"emil-{label}-vertices.json").read_text()))
                    for label in report["states"]}
    if any(len(p) != sum(map(len, native.values())) for p in state_points.values()):
        raise ValueError("Native rest and coupled boundaries differ; rebuild assemble before checking attachments")
    records = {p["name"]: p for p in source["parts"]}
    result = {}
    missing = []
    offset = 0
    for name, rest in native.items():
        rest = np.asarray(rest)
        if not len(rest):
            raise ValueError("Missing native rest boundary: " + name)
        sl = slice(offset, offset + len(rest))
        offset += len(rest)
        if name not in report.get("attachment_revision", []) and name not in ("Biceps", "Brachialis", "Forearm_43", "Forearm_58"):
            continue
        result[name] = {}
        for cap, vertices in records[name]["caps"].items():
            source_points = np.asarray([v["point"] for v in vertices])
            # Cap selection is the exact Z threshold used by native Dataflow.
            record = records[name]
            z = source_points[:, 2]
            if record.get("min"):
                lo, hi = record["min"][2], record["max"][2]
                bound = hi - .08 * (hi - lo) if cap == "origin" else lo + .08 * (hi - lo)
            else:
                bound = z.min() if cap == "origin" else z.max()
            mask = rest[:, 2] >= bound if cap == "origin" else rest[:, 2] <= bound
            points = rest[mask]
            if not len(points):
                missing.append(name + "/" + cap)
                continue
            nearest = np.argmin(np.sum((points[:, None] - source_points[None]) ** 2, axis=2), axis=1)
            owners = None
            if name in report.get("attachment_revision", []) and source.get("attachment_owners"):
                cloud = source["attachment_owners"]
                cloud_points = np.asarray([v["point"] for v in cloud])
                closest = np.argmin(np.sum((points[:, None] - cloud_points[None]) ** 2, axis=2), axis=1)
                owners = [cloud[j]["owner"] for j in closest]
            result[name][cap] = {"boundary_corners": len(points), "states": {}}
            for label, state in report["states"].items():
                actual = state_points[label][sl][mask]
                expected = np.zeros_like(points)
                for i, j in enumerate(nearest):
                    weights = vertices[j]["weights"]
                    if name in report.get("attachment_revision", []):
                        weights = {owners[i] if owners else max(weights, key=weights.get): 1.}
                    for bone, weight in weights.items():
                        if not weight:
                            continue
                        rb = rest_bones[bone]
                        now = state["bone_transforms"].get(bone)
                        if now is None:
                            value = points[i]
                        else:
                            local = rotation(rb["rotation"]).T @ (points[i] - rb["position_cm"])
                            value = rotation(now["rotation"]) @ local + now["position"]
                        expected[i] += weight * value
                errors = np.linalg.norm(actual - expected, axis=1)
                result[name][cap]["states"][label] = {"rms_cm": float(np.sqrt(np.mean(errors**2))),
                    "max_cm": float(errors.max()), "centroid": actual.mean(axis=0).tolist()}
    errors = [s for caps in result.values() for data in caps.values() for s in data["states"].values()]
    metrics = {"muscles_checked": len(result), "max_endpoint_rms_cm": max(s["rms_cm"] for s in errors),
               "max_endpoint_error_cm": max(s["max_cm"] for s in errors), "missing_endpoint_caps": missing}
    biceps = result["Biceps"]
    metrics["biceps_attachment_distance_cm"] = {label: float(np.linalg.norm(
        np.asarray(biceps["insertion"]["states"][label]["centroid"]) - biceps["origin"]["states"][label]["centroid"]))
        for label in report["states"]}
    start = sum(len(v) for k, v in list(native.items())[:list(native).index("Biceps")])
    sl = slice(start, start + len(native["Biceps"]))
    rest_pose = state_points["relaxed"][sl]
    active = state_points["active-muscles"][sl]
    metrics["biceps_isometric_surface_rms_cm"] = float(np.sqrt(np.mean(np.sum((active - rest_pose)**2, axis=1))))
    metrics["ok"] = not missing and metrics["max_endpoint_rms_cm"] < .02 and metrics["biceps_isometric_surface_rms_cm"] > .05
    if "extended" in report["states"]:
        metrics["ok"] &= metrics["biceps_attachment_distance_cm"]["extended"] - metrics["biceps_attachment_distance_cm"]["flexed"] > 1.
    result["validation"] = metrics
    (output / "attachments-audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(metrics, indent=2))
    if check and not metrics["ok"]:
        raise ValueError("Native endpoint ownership/deformation regression")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit(args.output, args.check)
