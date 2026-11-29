"""Inspect and prepare Epic's Emil assets under the bounded UE commandlet."""

import json
import os
from pathlib import Path
import sys
import traceback

import unreal

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROJECT = Path(__file__).resolve().parents[3]
SOURCE = "/Game/ExampleContent/5_5_ChaosFlesh/Characters/Emil"
ROOT = "/Game/Generated/EmilArm_v1"


def xyz(v):
    return [v.x, v.y, v.z]


def copy_dynamic(asset):
    mesh = unreal.DynamicMesh()
    options = unreal.GeometryScriptCopyMeshFromAssetOptions()
    lod = unreal.GeometryScriptMeshReadLOD()
    if isinstance(asset, unreal.SkeletalMesh):
        _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(asset, mesh, options, lod)
    else:
        _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_static_mesh(asset, mesh, options, lod)
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError("Cannot read " + asset.get_path_name())
    return mesh


def geometry(report):
    mesh = unreal.load_asset(SOURCE + "/Meshes/SKM_Emil_upperBodyMuscles")
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(mesh)
    report["bones"] = [{"name": str(n), "parent": str(modifier.get_parent_name(n)),
                        "position_cm": xyz(modifier.get_bone_transform(n, True).translation),
                        "rotation": [getattr(modifier.get_bone_transform(n, True).rotation, a) for a in "xyzw"]}
                       for n in modifier.get_all_bone_names()]
    dynamic = copy_dynamic(mesh)
    pool = unreal.DynamicMeshPool()
    _, parts = dynamic.split_mesh_by_components(pool)
    report["parts"] = []
    for i, part in enumerate(parts):
        _, vectors, _ = part.get_all_vertex_positions(True)
        vectors = vectors.convert_vector_list_to_array()
        lo = [min(getattr(v, a) for v in vectors) for a in "xyz"]
        hi = [max(getattr(v, a) for v in vectors) for a in "xyz"]
        center = [(a + b) / 2 for a, b in zip(lo, hi)]
        item = {"id": i, "vertices": len(vectors), "min": lo, "max": hi, "center": center}
        report["parts"].append(item)
        if center[0] > 14 and hi[0] > 20:
            path = ROOT + f"/Source/SM_Muscle_{i:03d}"
            static, outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
                part, path, unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
            if static is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
                raise RuntimeError("Cannot save " + path)
            unreal.EditorAssetLibrary.save_loaded_asset(static)
            item["asset"] = path
    report["ok"] = True


def inventory(report):
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    registry.scan_paths_synchronous([SOURCE], True)
    assets = registry.get_assets_by_path(SOURCE, recursive=True)
    result = []
    for data in assets:
        asset = data.get_asset()
        item = {"path": asset.get_path_name(), "class": asset.get_class().get_name()}
        if isinstance(asset, unreal.SkeletalMesh):
            item["skeleton"] = asset.skeleton.get_path_name()
            item["materials"] = [str(m.material_slot_name) for m in asset.materials]
            modifier = unreal.SkeletonModifier()
            modifier.set_skeletal_mesh(asset)
            item["bones"] = [{"name": str(n), "transform": str(modifier.get_bone_transform(n, True))}
                             for n in modifier.get_all_bone_names()]
            item["bounds"] = str(asset.get_bounds())
        elif isinstance(asset, unreal.AnimSequence):
            item["length"] = asset.sequence_length
            item["model_available"] = asset.get_editor_property("data_model") is not None
        result.append(item)
    report["assets"] = result
    report["ok"] = bool(result)


def main():
    report = {"ok": False, "step": os.environ.get("MYO_EMIL_STEP", "inventory")}
    try:
        if report["step"].startswith("rebuild"):
            from emil_rebuild import prepare
            prepare(report)
        elif report["step"] in ("review-cuff", "review-owned"):
            from emil_review import prepare
            prepare(report)
        elif report["step"] == "solver-frame":
            from emil_biceps import solver_frame
            solver_frame(report)
        elif report["step"] == "fiber-specimen":
            from emil_biceps import specimen
            specimen(report)
        elif report["step"] == "biceps-composite":
            from emil_biceps import prepare
            prepare(report)
        elif report["step"] == "cache-scene":
            from emil_cache import prepare
            prepare(report)
        elif report["step"] == "fiber-driver":
            from emil_audit import fiber_driver
            fiber_driver(report)
        elif report["step"] == "quality":
            from emil_audit import quality
            quality(report)
        elif report["step"] == "attachments":
            from emil_audit import attachment_source
            attachment_source(report)
        elif report["step"] == "audit":
            from emil_audit import prepare
            prepare(report)
        elif report["step"] == "geometry":
            geometry(report)
        elif report["step"] == "surfaces":
            from emil_geometry import prepare
            prepare(report)
        elif report["step"] == "volumes":
            from emil_flesh import volumes
            volumes(report)
        elif report["step"] == "assemble":
            from emil_flesh import assemble
            assemble(report)
        elif report["step"] == "scene":
            from emil_scene import prepare
            prepare(report)
        elif report["step"] in ("polish", "bones"):
            from emil_polish import prepare
            prepare(report)
        elif report["step"] == "animation-check":
            animation = unreal.load_asset(ROOT + "/A_ElbowAngles")
            report["length"] = animation.sequence_length
            report["model"] = str(animation.get_editor_property("data_model_interface"))
            report["poses"] = {str(t): str(unreal.AnimationLibrary.get_bone_pose_for_time(animation, "ulna_l", t, False))
                               for t in (0., 1.8, 2.64, 3.2)}
            report["ok"] = True
        else:
            inventory(report)
    except Exception:
        report["error"] = traceback.format_exc()
        unreal.log_error(report["error"])
        raise
    finally:
        Path(os.environ["MYO_FLESH_REPORT"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
        (PROJECT / f"data/epic/emil/{report['step']}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
