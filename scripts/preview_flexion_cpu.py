"""CPU mesh projections for fixed-pose inspection; no UE, OpenGL or new packages."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from myo.unreal_live import SURFACE_DIR
from myo.unreal_surface import prepare, deform, response_scales, rotation_ue

ROOT = Path(__file__).resolve().parents[1]


def case_meshes(case, surfaces, atlas, geometry, bones):
    poses = {p["name"]: p for p in case["state"]["body_poses"]}
    states = {m["name"]: m for m in case["state"]["muscles"]}
    result = []
    for offset in geometry["mesh_offsets_si"]:
        if offset["name"] not in bones:
            continue
        bone = bones[offset["name"]]
        pose = poses[offset["body"]]
        local = np.asarray(bone["vertices_cm"]) @ rotation_ue(offset["quaternion_wxyz"]).T
        local += np.asarray(offset["position_m"]) * (100, -100, 100)
        world = local @ rotation_ue(pose["quaternion_wxyz"]).T
        world += np.asarray(pose["position_m"]) * (100, -100, 100)
        result.append((world, np.asarray(bone["triangles"]), (.82, .80, .71)))
    for entry in surfaces["muscles"]:
        state = states[entry["name"]]
        vertices, _, _ = deform(prepare(entry), poses[entry["proximal_body"]], poses[entry["distal_body"]],
            response_scales(atlas, state["activation"]), state["fiber_length_m"] / entry["fiber_reference_length_m"],
            shorten_belly=case["inspection"]["shorten_belly"])
        color = (.90, .27, .12) if entry["name"].startswith("BIC") else (.43, .14, .29) if entry["name"].startswith("TRI") else (.46, .12, .07)
        result.append((vertices, np.asarray(entry["triangles"]), color))
    return result


def export(output):
    surfaces = json.loads((SURFACE_DIR / "surfaces.json").read_text(encoding="utf-8"))
    atlas = json.loads((SURFACE_DIR / "flesh-response.json").read_text(encoding="utf-8"))
    fixtures = json.loads((SURFACE_DIR / "flexion-inspection.json").read_text(encoding="utf-8"))
    bone_dir = ROOT / "data/unreal/myoarm"
    geometry = json.loads((bone_dir / "geometry.json").read_text(encoding="utf-8"))
    if any(c["state"]["geometry_sha256"] != surfaces["geometry_sha256"] for c in fixtures["cases"]) or geometry["geometry_sha256"] != surfaces["geometry_sha256"]:
        raise ValueError("CPU preview inputs do not share the same MyoArm geometry")
    bones = {m["name"]: json.loads((bone_dir / m["file"]).read_text(encoding="utf-8"))
             for m in geometry["meshes"] if m["name"] in ("scapula_r", "humerus_r", "radius_r", "ulna_r")}
    forward = -np.asarray((.26, -.954, .15))
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    basis = np.stack((right, up, -forward))
    light = np.asarray((-.3, -.7, .7))
    light /= np.linalg.norm(light)
    meshes = [case_meshes(c, surfaces, atlas, geometry, bones) for c in fixtures["cases"]]
    projected = np.concatenate([v @ basis.T for mesh in meshes for v, _, _ in mesh])
    minimum, maximum = projected[:, :2].min(0), projected[:, :2].max(0)
    center = (minimum + maximum) / 2
    width, height = 500, 450
    scale = min((width - 40) / (maximum[0] - minimum[0]), (height - 100) / (maximum[1] - minimum[1]))
    panels = []
    for case, mesh in zip(fixtures["cases"], meshes):
        polygons = []
        for vertices, triangles, color in mesh:
            a, b, c = (vertices[triangles[:, i]] for i in range(3))
            normals = np.cross(b - a, c - a)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            # Constant color across activations: the comparison must show shape.
            shade = .36 + .64 * np.maximum(0, normals @ light)
            rgb = np.round(np.asarray(color)[None, :] * shade[:, None] * 255 / 8) * 8
            points = vertices @ basis.T
            points[:, 0] = (points[:, 0] - center[0]) * scale + width / 2
            points[:, 1] = -(points[:, 1] - center[1]) * scale + height / 2 + 15
            xy = points[triangles, :2].reshape(-1, 6)
            depth = points[triangles, 2].mean(1)
            polygons.append(np.column_stack((depth, xy, np.clip(rgb, 0, 255))))
        polygons = np.concatenate(polygons)
        polygons = polygons[np.argsort(polygons[:, 0])]
        q, a = case["inspection"]["angle_deg"], case["inspection"]["flexor_activation"]
        mode = "axial + radial" if case["inspection"]["shorten_belly"] else "radial only"
        panels.append({"name": case["phase"], "title": f"{q} deg | flexors a={a:.1f} | {mode}",
            "polygons": np.round(polygons[:, 1:], 2).tolist()})
    result = {"panel_width": width, "panel_height": height, "panels": panels,
        "scope": "CPU orthographic mesh projection, approximate painter occlusion; not UE or soft-body contact validation",
        "constant_muscle_color": True, "physics_feedback": False}
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "projection.json"
    data_path.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(ROOT / "scripts/render_flexion_cpu.ps1"), "-InputPath", str(data_path), "-OutputDir", str(output)], check=True)
    print(json.dumps({"output": str(output), "scope": result["scope"], "panels": len(panels)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/unreal/flexion-cpu")
    export(parser.parse_args().output.resolve())
