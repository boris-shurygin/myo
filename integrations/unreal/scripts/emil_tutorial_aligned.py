"""Tutorial-aligned native Flesh revision; old viewer assets are read-only.

Reuse the frozen tutorial tetrahedra, separate muscle geometries and editable
source paint. This is a geometry-validation stand, not an ML training dataset.
"""

import importlib
import json
from pathlib import Path

import unreal

from emil_flesh import Graph
from emil_tutorial import ROOT as BASE, CLIP
from emil_tutorial_interactive_assets import (
    ROOT as PREVIOUS, DATA as PREVIOUS_DATA, file_record, editor_only,
)


ROOT = BASE + "/TutorialAlignedV3"
DATA = PREVIOUS_DATA.parent / "tutorial-aligned-v3"
MODES = ("passive", "biceps", "source", "attachments")


def write(directory, name, value):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    return value


def locations(mode):
    if mode not in MODES:
        raise ValueError("Choose passive, biceps, source or attachments validation")
    root = ROOT + "/" + mode.title() + "Bound"
    return root, DATA / (mode + "-bound"), root + "/L_NativeGeometryProbe"


def _load(path):
    asset = unreal.load_asset(path)
    if asset is None:
        raise RuntimeError("Missing previously frozen tutorial input: " + path)
    return asset


def protected_inputs():
    paths = [BASE + "/Flesh_MuscleVolumeClosed", BASE + "/Flesh_MuscleColorsClosed",
             BASE + "/Flesh_MusclesPassiveClosed", BASE + "/Flesh_MusclesFibersClosed",
             BASE + "/Flesh_BicepsSourcePaintV1", BASE + "/Flesh_FatVolumeV1",
             BASE + "/SK_RightMusclesClosed", BASE + "/SK_RightFatV1",
             BASE + "/SK_RightSkinImportedV2", BASE + "/SK_RightBones", CLIP,
             PREVIOUS + "/SK_RightDriver", PREVIOUS + "/A_RightElbowAngle"]
    assets = [_load(path) for path in paths]
    assets.append(_load(BASE + "/SK_RightBones").skeleton)
    return {asset.get_path_name(): file_record(asset) for asset in assets}


def assert_protected(before):
    for path, expected in before.items():
        if file_record(_load(path)) != expected:
            raise RuntimeError("A protected source or previous viewer input changed: " + path)


def rig(mode):
    root, directory, _ = locations(mode)
    info = json.loads((PREVIOUS_DATA / "rig.json").read_text(encoding="utf-8"))
    for name in ("SK_RightDriver", "A_RightElbowAngle"):
        path = root + "/" + name
        if not unreal.EditorAssetLibrary.does_asset_exist(path):
            asset = unreal.EditorAssetLibrary.duplicate_asset(PREVIOUS + "/" + name, path)
            if asset is None or not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
                raise RuntimeError("Cannot duplicate owned angle driver into " + path)
    # Frozen TransformSource keys include the mesh NAME as well as Skeleton GUID.
    # Keep that source name on this private copy; changing FleshAsset.SkeletalMesh
    # alone does not remap native animation sources inside a frozen collection.
    path = root + "/SK_RightBones"
    if not unreal.EditorAssetLibrary.does_asset_exist(path):
        asset = unreal.EditorAssetLibrary.duplicate_asset(PREVIOUS + "/SK_RightDriver", path)
        if asset is None or not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
            raise RuntimeError("Cannot preserve the frozen TransformSource mesh name")
    return write(directory, "rig.json", dict(info, driver=path,
        animation=root + "/A_RightElbowAngle", revision="TutorialAlignedV3", mode=mode,
        native_transform_source_mesh_name="SK_RightBones",
        scope="Same fixed stand; complete original skeleton and proportions, no anatomical registration"))


def coupled(mode):
    root, directory, _ = locations(mode)
    if mode == "attachments":
        import emil_tutorial_attachment_probe
        return importlib.reload(emil_tutorial_attachment_probe).collection(root, directory)
    if mode == "source":
        _, passive_data, _ = locations("passive")
        info = json.loads((passive_data / "coupled.json").read_text())
        return write(directory, "coupled.json", dict(info,
            control="Same immutable passive rest collection; original source animation poses"))
    path = root + "/Flesh_CoupledTutorial"
    manifest = directory / "coupled.json"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        if not manifest.is_file():
            raise RuntimeError("Inspect unfinished owned graph before reusing " + path)
        return json.loads(manifest.read_text(encoding="utf-8"))
    g = Graph(root, "CoupledTutorial")
    muscle_path = BASE + ("/Flesh_MusclesPassiveClosed" if mode == "passive"
                          else "/Flesh_MusclesFibersClosed")
    muscle = g.node("FGetFleshAssetDataflowNode", "FrozenDetailedMuscles", FleshAsset=muscle_path)
    last, output = muscle, "Output"
    if mode == "biceps":
        mapping = json.loads((PREVIOUS_DATA.parent / "section8-map-Flesh_CoupledCurvesV1.json").read_text())
        curves = g.node("FReadSkeletalMeshCurvesDataflowNode", "BicepsCurve",
            SkeletalMesh=root + "/SK_RightBones",
            CurveMuscleNameArray='((CurveName="BicepsActivation",MuscleName="' + mapping["muscle_name"] + '"))')
        g.wire(last, curves, output)
        last, output = curves, "Collection"
    fat = g.node("FGetFleshAssetDataflowNode", "FrozenTutorialFat", FleshAsset=BASE + "/Flesh_FatVolumeV1")
    material = g.node("FSetFleshDefaultPropertiesNode", "TutorialFatMaterial", Density=100, VertexStiffness=10000)
    g.wire(fat, material, "Output")
    append = g.node("FAppendTetrahedralCollectionDataflowNode_v2", "AppendFat", bMergeTransform="True")
    g.wire(last, append, output)
    g.wire(material, append, input="CollectionToAppend")
    select = g.node("FConvertSelectionTypesDataflowNode", "FatVertices")
    g.wire(append, select)
    g.wire(append, select, "CollectionToAppendGeometrySelection", "In")
    springs = g.node("FSetVertexTrianglePositionTargetBindingDataflowNode", "TutorialFatMuscleSprings",
        PositionTargetStiffness=10, SearchRadius=.5)
    g.wire(append, springs)
    g.wire(select, springs, "Out", "VertexSelection")
    last = springs
    # Frozen tutorial volumes have no FString Geometry.Guid array. An optional
    # GUID output is therefore empty and does not restrict surface bindings.
    # Select the actual appended Fat Geometry through its native transforms.
    surface_selection = g.node("FConvertSelectionTypesDataflowNode", "FatSurfaceTransforms")
    g.wire(append, surface_selection)
    g.wire(append, surface_selection, "CollectionToAppendGeometrySelection", "In")
    for role, mesh in (("Fat", "SK_RightFatV1"), ("Skin", "SK_RightSkinImportedV2")):
        binding = g.node("FGenerateSurfaceBindings", role + "SurfaceBindings", SkeletalMeshIn=BASE + "/" + mesh)
        g.wire(last, binding)
        g.wire(surface_selection, binding, "Out", "TransformSelection")
        last = binding
    asset = g.save("CoupledTutorial", last)
    asset.set_editor_property("skeletal_mesh", _load(root + "/SK_RightBones"))
    asset.set_editor_property("target_deformation_skeleton", None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    from emil_tutorial_diagnostics import audit
    topology = audit(asset.get_path_name(), root, "TutorialAligned", details=True)
    expected = {"Vertices":25919, "Tetrahedral":74869, "Geometry":31,
                "MuscleActivation":0 if mode == "passive" else 1}
    if any(topology["counts"][key] != value for key, value in expected.items()):
        raise RuntimeError("Tutorial topology did not survive append: " + str(topology["counts"]))
    return write(directory, "coupled.json", {"flesh":asset.get_path_name(), "native_audit":topology,
        "muscle_source":muscle_path, "fat_source":BASE + "/Flesh_FatVolumeV1",
        "changes":{"muscle_geometries":30, "merged_passive_muscles":False,
            "muscle_source_triangles":35650, "fat_source_triangles":4104,
            "tetwild":"Frozen native tutorial volumes; original node defaults, no coarse override",
            "bone_bindings":"Original native kinematic bindings, radius 0.8 cm",
            "muscle_springs":"Original separate-geometry springs, stiffness 10 / radius 1 cm",
            "fat_muscle_springs":"Stiffness 10 / radius 0.5 cm, fat vertices only",
            "activation":"None" if mode == "passive" else "Original source-painted biceps; native transfer and defaults"},
        "render_geometry_modified":False, "production_training_allowed":False})


def prepare(mode="passive"):
    editor_only()
    before = protected_inputs()
    root, directory, level = locations(mode)
    info = rig(mode)
    tissue = coupled(mode)
    world = unreal.EditorLoadingAndSavingUtils.load_map(PREVIOUS + "/L_RightInteractiveDataset")
    from emil_tutorial import actors, meshes, solver, frame
    arm = actors(world)
    arm.get_editor_property("flesh_component").set_rest_collection(_load(tissue["flesh"]))
    paths = {"Bones":info["driver"], "Muscles":BASE + "/SK_RightMusclesClosed",
             "Fat":BASE + "/SK_RightFatV1", "Skin":BASE + "/SK_RightSkinImportedV2"}
    for role, mesh in meshes(arm).items():
        mesh.set_skeletal_mesh_asset(_load(paths[role]))
        mesh.override_animation_data(_load(info["animation"]), False, False, 75. / 30., 1.)
    diagnostics = importlib.reload(importlib.import_module("emil_tutorial_diagnostics"))
    animation_compatible = diagnostics.animation_compatible
    if not animation_compatible(arm.get_editor_property("flesh_component"), meshes(arm)["Bones"]):
        raise RuntimeError("The new driver does not match the frozen native TransformSource")
    wrong_name = unreal.new_object(unreal.SkeletalMeshComponent)
    wrong_name.set_skeletal_mesh_asset(_load(root + "/SK_RightDriver"))
    if animation_compatible(arm.get_editor_property("flesh_component"), wrong_name):
        raise RuntimeError("The incompatible mesh-name negative control unexpectedly passed")
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for manager in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.ChaosCacheManager):
        subsystem.destroy_actor(manager)
    component = solver(unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DeformableSolverActor)[0], "curves")
    timing = component.get_editor_property("solver_timing")
    if (timing.get_editor_property("NumSubSteps"), timing.get_editor_property("NumSolverIterations")) != (5,20):
        raise RuntimeError("The tutorial solver must start with 5 substeps and 20 iterations")
    frame(world, arm)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
        raise RuntimeError("Cannot save independent tutorial-aligned probe map")
    assert_protected(before)
    write(directory, "protected-inputs.json", before)
    return write(directory, "scene.json", {"level":level, "flesh":tissue["flesh"], "driver":info["driver"],
        "substeps":5, "solver_iterations":20, "quasistatic":True, "ml_used":False,
        "native_driver_compatibility":True, "wrong_mesh_name_control_compatible":False})


def record(mode="passive"):
    editor_only()
    root, directory, level = locations(mode)
    if (directory / "dataset/report.json").exists():
        raise RuntimeError("Preserve an existing native probe instead of overwriting it")
    if mode == "source":
        import emil_tutorial_source_control
        return importlib.reload(emil_tutorial_source_control).start()
    import emil_tutorial_interactive_dataset as pipeline
    pipeline.stop()
    pipeline = importlib.reload(pipeline)
    pipeline.ROOT, pipeline.DATA, pipeline.LEVEL = root, directory, level
    pipeline.ANIMATION = root + "/A_NativeGeometryProbe"
    pipeline.BENCH_ANIMATION = root + "/A_NativeGeometryBenchmark"
    pipeline.POSE_STEP_DEGREES = 2.
    pipeline.REVIEW_HOLD = True
    pipeline.write = lambda name, value: write(directory, name, value)
    rows = [{"angle_deg":q, "activations":[0.,0.,0.]} for q in (75.,130.,135.,142.4,160.)]
    if mode == "biceps":
        # The complete passive angular sweep is a separate immutable probe.
        # Repeat only its endpoints here, then test independent activation.
        rows = [{"angle_deg":q, "activations":[0.,0.,0.]} for q in (75.,160.)]
        rows += [{"angle_deg":q, "activations":[1.,0.,0.]} for q in (160.,142.4,135.,75.)]
        rows += [{"angle_deg":75., "activations":[0.,0.,0.]}]
    if mode == "attachments":
        rows = [{"angle_deg":q,"activations":[0.,0.,0.]} for q in (75.,142.4,160.)]
    pipeline.plan = lambda benchmark=False: rows
    return pipeline.start(False)


def finish_review(mode="passive"):
    _, directory, _ = locations(mode)
    import emil_tutorial_interactive_dataset as pipeline
    if (pipeline.WORLD is None or pipeline.HANDLE is not None or pipeline.REPORT.get("finished")
            or Path(pipeline.REPORT["output"]) != directory / "dataset"
            or not pipeline.REPORT.get("quality_review_hold", {}).get("all_states_converged_before_hold")):
        raise RuntimeError("This revision has no completed native quality-review hold")
    pipeline.finish()
    return {"finished":pipeline.REPORT["finished"], "ok":pipeline.REPORT["ok"]}


def finalize(mode="passive"):
    root, directory, level = locations(mode)
    import emil_tutorial_interactive_cache as pipeline
    pipeline = importlib.reload(pipeline)
    pipeline.ROOT, pipeline.DATA, pipeline.LEVEL = root, directory, level
    pipeline.MANIFEST = directory / "cache.json"
    result = pipeline.finalize(expected_solver_timing=(5,20))
    result.update(diagnostic_only=True, geometry_accepted=False, ml_training_allowed=False)
    return write(directory, "cache.json", result)


def export(mode="passive", roles=("Muscles", "Fat")):
    root, directory, level = locations(mode)
    import emil_tutorial_interactive_cache as pipeline
    pipeline = importlib.reload(pipeline)
    pipeline.ROOT, pipeline.DATA, pipeline.LEVEL = root, directory, level
    pipeline.MANIFEST = directory / "cache.json"
    return pipeline.export(tuple(roles))


if "REQUEST" in globals():
    action = REQUEST.get("action", "prepare")
    if action == "export":
        RESULT = export(REQUEST.get("mode", "passive"), REQUEST.get("roles", ["Muscles", "Fat"]))
    else:
        RESULT = {"prepare":prepare, "record":record, "finish_review":finish_review,
                  "finalize":finalize}[action](REQUEST.get("mode", "passive"))
