"""Track fixed material bands in the native biceps belly during flexion."""

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(directory, check=False):
    rest_parts = json.loads((directory / "native-rest-boundaries.json").read_text())
    report = json.loads((directory / "emil.json").read_text())
    names = list(rest_parts)
    offset = sum(len(rest_parts[n]) for n in names[:names.index("Biceps")])
    rest = np.asarray(rest_parts["Biceps"])
    _, unique = np.unique(np.round(rest, 4), axis=0, return_index=True)
    material = rest[unique]
    lo, hi = material[:, 2].min(), material[:, 2].max()
    origin = material[material[:, 2] >= hi - .08 * (hi-lo)].mean(axis=0)
    insertion = material[material[:, 2] <= lo + .08 * (hi-lo)].mean(axis=0)
    axis = insertion - origin
    length = np.linalg.norm(axis)
    axis /= length
    u = (material-origin) @ axis / length
    bands = [np.flatnonzero(abs(u-t) <= .045) for t in np.arange(.2, .81, .1)]
    if min(map(len, bands)) < 3:
        raise ValueError("Insufficient native material markers")
    records = []
    for name, state in report["states"].items():
        if not name.startswith("bend-"):
            continue
        all_points = np.asarray(json.loads((directory / f"emil-{name}-vertices.json").read_text()))
        boundary = all_points[offset:offset+len(rest)]
        points = boundary[unique]
        centers = np.asarray([points[b].mean(axis=0) for b in bands])
        arc = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
        radii = []
        for i, band in enumerate(bands):
            tangent = centers[min(i+1, len(centers)-1)] - centers[max(i-1, 0)]
            tangent /= np.linalg.norm(tangent)
            relative = points[band] - centers[i]
            perpendicular = relative - (relative @ tangent)[:, None] * tangent
            radii.append(float(np.sqrt(np.mean(np.sum(perpendicular**2, axis=1)))))
        triangles = boundary.reshape(-1, 3, 3)
        volume = abs(float(np.einsum("ij,ij->i", triangles[:,0], np.cross(triangles[:,1], triangles[:,2])).sum()/6))
        records.append({"label": name, "angle_deg": state["actual_angle_deg"], "activation": state["curves"]["EmilBiceps"],
                        "belly_material_arc_cm": arc, "radius_rms_max_cm": max(radii), "volume_cm3": volume})
    late = [r for r in records if r["angle_deg"] > 110]
    extension = max((b["belly_material_arc_cm"]-a["belly_material_arc_cm"] for a,b in zip(late, late[1:])), default=0.)
    shortening = 1. - records[-1]["belly_material_arc_cm"] / records[0]["belly_material_arc_cm"]
    result = {"measurement": "Fixed native material-band centerline estimate; not an anatomical fiber length",
              "states": records, "max_late_extension_cm": extension, "total_shortening_fraction": shortening,
              "ok": len(records) == 6 and extension <= .05 and shortening >= .05}
    (directory / "belly-audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if check and not result["ok"]:
        raise ValueError("Biceps belly elongates at final flexion or fails to shorten")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    analyze(args.directory, args.check)
