"""Train V2 from the refined native cache; keep V1 render meshes read-only."""

import copy
import json
from pathlib import Path

import unreal

from emil_tutorial_refined import ROOT, DATA, PREVIOUS
from emil_tutorial_live_visual import PROJECT, CURVES, ROLES, GRAPH, fingerprint, package_file


MANIFEST = DATA.parent / "interactive-v2.json"


def model_path(role):
    if role not in ROLES: raise ValueError("Choose Muscles, Fat or Skin")
    return ROOT + "/ML/MLD_" + role + "V2"


def previous():
    info = json.loads((DATA.parent / "interactive.json").read_text(encoding="utf-8"))
    for record in info["source_files"]:
        if fingerprint(record["path"]) != record:
            raise RuntimeError("Preserve the verified V1 inputs: " + record["path"])
    return info


def prepare(role):
    import emil_tutorial_ml as ml
    ml._editor_only()
    quality = DATA / "visual-quality.json"
    if not quality.is_file() or json.loads(quality.read_text(encoding="utf-8")).get("passed") is not True:
        raise RuntimeError("The refined native visual quality check has not passed; do not train on rejected geometry")
    path = model_path(role)
    baseline = previous()
    cache_info = json.loads((DATA / "cache.json").read_text(encoding="utf-8"))
    if not cache_info.get("native_gc_exported"):
        raise RuntimeError("Export all three refined native caches before ML preparation")
    mesh = ml._load(baseline["meshes"][role], unreal.SkeletalMesh)
    clip = ml._load(ROOT + "/A_InteractiveTrainingV1", unreal.AnimSequence)
    cache = ml._load(cache_info["geometry_caches"][role]["asset"], unreal.GeometryCache)
    first, last = int(cache.get_editor_property("start_frame")), int(cache.get_editor_property("end_frame"))
    if first != 0 or last != 70 or not cache.get_editor_property("tracks"):
        raise RuntimeError("The refined native cache must contain all70 poses and the terminal hold")
    sources = {name: fingerprint(package_file(obj.get_path_name()))
               for name, obj in (("mesh", mesh), ("animation", clip), ("geometry_cache", cache))}
    report_path = DATA / ("ml-" + role.lower() + "-prepare.json")
    asset = unreal.load_asset(path)
    if asset is not None:
        if not report_path.is_file():
            raise RuntimeError("Preserve the incomplete owned V2 model for inspection")
        result = json.loads(report_path.read_text(encoding="utf-8"))
        inspected = ml.inspect(asset)
        if (result["sources"] != sources or inspected["input_bones"] != ["ulna_r"]
                or inspected["input_curves"] != list(CURVES)
                or inspected["training_inputs"][0]["geometry_cache"] != cache.get_path_name()):
            raise RuntimeError("The existing V2 model differs from its preparation")
        return dict(result, reused_verified_model=True)
    try:
        asset = ml._create(ROOT, "MLD_" + role + "V2")
        model = ml._model(asset)
        entry = unreal.MLDeformerGeomCacheTrainingInputAnim()
        for name, value in {"anim_sequence": clip, "geometry_cache": cache, "enabled": True,
                            "use_custom_range": True, "start_frame": first, "end_frame": last}.items():
            entry.set_editor_property(name, value)
        old_model = ml._model(ml._load(baseline["models"][role], unreal.MLDeformerAsset))
        for name, value in {"skeletal_mesh": mesh, "training_input_anims": [entry],
                            "num_iterations": 20000, "batch_size": 16 if role == "Fat" else 128,
                            "mode": unreal.NeuralMorphMode.GLOBAL, "global_num_morph_targets": 32,
                            "global_num_hidden_layers": 2, "global_num_neurons_per_layer": 128,
                            "enable_bone_masks": False,
                            "training_device": old_model.get_editor_property("training_device")}.items():
            model.set_editor_property(name, value)
        graph = unreal.load_asset(GRAPH)
        if mesh.get_editor_property("default_mesh_deformer") != graph:
            raise RuntimeError("The verified V1 render mesh no longer has its native ML graph")
        unreal.find_object(model, "VizSettings").set_editor_property("DeformerGraph", graph)
        if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
            raise RuntimeError("Cannot save owned V2 ML settings")
        inspected = ml.set_bones_native(asset, ["ulna_r"], list(CURVES))
        result = {"revision": 2, "role": role, "asset": asset.get_path_name(), "sources": sources,
                  "model": inspected, "reused_render_mesh_unchanged": True,
                  "native_frame_range": [first, last], "native_samples": last-first+1,
                  "num_iterations": 20000, "mode": "Global32", "physics_feedback": False}
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        previous()  # Includes the former trained models and all render sources.


def manifest():
    from emil_tutorial_ml_view import _trained_asset
    import emil_tutorial_ml as ml
    result = copy.deepcopy(previous())
    former_models = {str(package_file(p)) for p in result["models"].values()}
    records = [r for r in result["source_files"] if r["path"] not in former_models]
    cache = json.loads((DATA / "cache.json").read_text(encoding="utf-8"))
    if not cache.get("native_gc_exported"):
        raise RuntimeError("Refuse a viewer manifest without the complete native teacher")
    for role in ROLES:
        asset, tags = _trained_asset(model_path(role))
        inspected, model = ml.inspect(asset), ml._model(asset)
        if (inspected["input_bones"] != ["ulna_r"] or inspected["input_curves"] != list(CURVES)
                or tags["MLDeformer.Trained.SkeletalMesh"] != result["meshes"][role]
                or model.get_editor_property("mode") != unreal.NeuralMorphMode.GLOBAL
                or model.get_editor_property("global_num_morph_targets") != 32
                or int(tags["MLDeformer.Trained.NumBones"]) != 1
                or int(tags["MLDeformer.Trained.NumCurves"]) != 3):
            raise RuntimeError("The V2 model changed the live renderer input contract: " + role)
        result["models"][role], result["model_tags"][role] = asset.get_path_name(), tags
        records.append(fingerprint(package_file(asset.get_path_name())))
    for name in ("cache.json", "coupled.json", "dataset/report.json"):
        records.append(fingerprint(DATA / name))
    result["source_files"] = list({r["path"]: r for r in records}.values())
    result["revision"] = 2
    result["provenance"].update(training="Native Chaos Flesh with7213-particle Fat;70 equilibria, unchanged render surfaces",
                                native_dataset=str(DATA / "dataset/report.json"),
                                native_cache=str(DATA / "cache.json"),
                                simulation_mesh_revision="InteractiveV2", anatomy_rescaled=False)
    MANIFEST.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return {"manifest": str(MANIFEST), "models": result["models"], "source_files": len(records)}


if "REQUEST" in globals():
    RESULT = manifest() if REQUEST.get("action") == "manifest" else prepare(REQUEST["role"])
