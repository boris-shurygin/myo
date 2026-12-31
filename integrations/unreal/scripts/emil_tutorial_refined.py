"""Explicit V2 tissue revision; reuse the denser native tutorial Fat volume.

InteractiveV1 anatomy, caches and models are read-only inputs. Probe recording
has a separate map, animation, USD directory and report from production data.
"""

import importlib
import json
from pathlib import Path

import unreal

from emil_flesh import Graph
from emil_tutorial_interactive_assets import ROOT as PREVIOUS, DATA as PREVIOUS_DATA
from emil_tutorial_interactive_assets import BASE, CURVES, ACTIVE, file_record, editor_only


ROOT = BASE + "/InteractiveV2"
DATA = PREVIOUS_DATA.parent / "interactive-v2"
LEVEL = ROOT + "/L_RightRefinedDataset"


def write(name, value, directory=DATA):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    return value


def rig(root=ROOT, directory=DATA):
    source = json.loads((PREVIOUS_DATA / "rig.json").read_text(encoding="utf-8"))
    for name in ("SK_RightDriver", "A_RightElbowAngle"):
        target = root + "/" + name
        if not unreal.EditorAssetLibrary.does_asset_exist(target):
            asset = unreal.EditorAssetLibrary.duplicate_asset(PREVIOUS + "/" + name, target)
            if asset is None or not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
                raise RuntimeError("Cannot duplicate owned rig into " + target)
    result = dict(source, driver=root + "/SK_RightDriver", animation=root + "/A_RightElbowAngle",
                  revision="InteractiveV2", anatomy_rescaled=False)
    return write("rig.json", result, directory)


def coupled():
    editor_only()
    path = ROOT + "/Flesh_CoupledRefinedV2"
    asset = unreal.load_asset(path)
    if asset is not None:
        manifest = DATA / "coupled.json"
        if not manifest.is_file():
            raise RuntimeError("Preserve incomplete V2 asset; inspect before reuse")
        return json.loads(manifest.read_text(encoding="utf-8"))
    paths = json.loads((PREVIOUS_DATA / "volumes.json").read_text(encoding="utf-8"))
    fat_source = BASE + "/Flesh_FatVolumeV1"
    fat = unreal.load_asset(fat_source)
    if fat is None:
        raise RuntimeError("The previously verified 7213-particle tutorial Fat volume is missing")
    protected = {p: file_record(unreal.load_asset(p)) for p in [fat_source, *paths.values()]}
    g = Graph(ROOT, "CoupledRefinedV2")
    last = g.node("FGetFleshAssetDataflowNode", "Passive", FleshAsset=paths["passive"])
    output = "Output"
    for role in ACTIVE:
        node = g.node("FGetFleshAssetDataflowNode", role, FleshAsset=paths[role])
        append = g.node("FAppendTetrahedralCollectionDataflowNode_v2", "Append" + role, bMergeTransform="True")
        g.wire(last, append, output)
        g.wire(node, append, "Output", "CollectionToAppend")
        last, output = append, "Collection"
    springs = g.node("FSetVertexTrianglePositionTargetBindingDataflowNode", "InterMuscleSprings",
                     PositionTargetStiffness=10, SearchRadius=1)
    g.wire(last, springs, output)
    fat = g.node("FGetFleshAssetDataflowNode", "FrozenDetailedFat", FleshAsset=fat_source)
    material = g.node("FSetFleshDefaultPropertiesNode", "FatMaterial", Density=100, VertexStiffness=10000)
    g.wire(fat, material, "Output")
    append = g.node("FAppendTetrahedralCollectionDataflowNode_v2", "AppendFat", bMergeTransform="True")
    g.wire(springs, append)
    g.wire(material, append, "Collection", "CollectionToAppend")
    selection = g.node("FConvertSelectionTypesDataflowNode", "FatVertices")
    g.wire(append, selection)
    g.wire(append, selection, "CollectionToAppendGeometrySelection", "In")
    coupling = g.node("FSetVertexTrianglePositionTargetBindingDataflowNode", "FatMuscleSprings",
                      PositionTargetStiffness=10, SearchRadius=1)
    g.wire(append, coupling)
    g.wire(selection, coupling, "Out", "VertexSelection")
    last = coupling
    from emil_tutorial_interactive_ml import mesh_path
    for role in ("Muscles", "Fat", "Skin"):
        binding = g.node("FGenerateSurfaceBindings", role + "Bindings", SkeletalMeshIn=mesh_path(role),
                         SurfaceProjectionSearchRadius=3)
        g.wire(last, binding)
        if role != "Muscles":
            g.wire(append, binding, "CollectionToAppendGeometryGroupGuids", "GeometryGroupGuidsIn")
        last = binding
    asset = g.save("CoupledRefinedV2", last)
    asset.set_editor_property("skeletal_mesh", unreal.load_asset(ROOT + "/SK_RightDriver"))
    asset.set_editor_property("target_deformation_skeleton", None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    from emil_tutorial_diagnostics import audit
    native = audit(asset.get_path_name(), ROOT, "RefinedV2", details=True)
    if any(file_record(unreal.load_asset(p)) != expected for p, expected in protected.items()):
        raise RuntimeError("V2 construction changed a frozen source asset")
    return write("coupled.json", {"flesh": asset.get_path_name(), "native_audit": native,
        "fat_source": fat_source, "protected": protected, "render_geometry_modified": False,
        "change_scope": "Only replace 909-particle Fat volume with the frozen denser tutorial Fat volume; same coupling, materials, muscles and surface-binding settings"})


def prepare():
    editor_only()
    info = rig()
    tissues = coupled()
    source = PREVIOUS + "/L_RightInteractiveDataset"
    world = unreal.EditorLoadingAndSavingUtils.load_map(source)
    from emil_tutorial import actors, meshes, solver
    arm = actors(world)
    arm.get_editor_property("flesh_component").set_rest_collection(unreal.load_asset(tissues["flesh"]))
    meshes(arm)["Bones"].set_skeletal_mesh_asset(unreal.load_asset(info["driver"]))
    from emil_tutorial_interactive_ml import mesh_path
    for role, mesh in meshes(arm).items():
        if role != "Bones": mesh.set_skeletal_mesh_asset(unreal.load_asset(mesh_path(role)))
        mesh.override_animation_data(unreal.load_asset(info["animation"]), False, False, 75. / 30., 1.)
    for actor in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.ChaosCacheManager):
        unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(actor)
    component = solver(unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DeformableSolverActor)[0], "curves")
    timing = component.get_editor_property("solver_timing")
    timing.set_editor_property("NumSolverIterations", 100)
    component.set_editor_property("solver_timing", timing)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, LEVEL):
        raise RuntimeError("Cannot save separate V2 dataset map")
    return write("scene.json", {"level": LEVEL, "flesh": tissues["flesh"], "driver": info["driver"]})


def prepare_probe(ramped=False):
    editor_only()
    root, directory = (ROOT + "/RampedProbe", DATA / "ramped-probe") if ramped else (ROOT + "/Probe", DATA / "probe")
    rig(root, directory)
    value = json.loads((DATA / "coupled.json").read_text(encoding="utf-8"))
    write("coupled.json", value, directory)
    world = unreal.EditorLoadingAndSavingUtils.load_map(LEVEL)
    level = root + "/L_Probe"
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
        raise RuntimeError("Cannot save separate probe map")
    return {"level": level, "output": str(directory)}


def dataset(probe=True, ramped=False):
    editor_only()
    if not probe:
        quality = DATA / "visual-quality.json"
        if not quality.is_file() or json.loads(quality.read_text(encoding="utf-8")).get("passed") is not True:
            raise RuntimeError("Inspect and fix the rejected native probe before full dataset recording")
    import emil_tutorial_interactive_dataset as pipeline
    pipeline.stop()
    pipeline = importlib.reload(pipeline)
    root, directory, level = ((ROOT + "/Probe", DATA / "probe", ROOT + "/Probe/L_Probe")
                              if probe else (ROOT, DATA, LEVEL))
    if ramped:
        if not probe: raise ValueError("Ramped continuation is currently a separate diagnostic probe")
        root, directory, level = ROOT + "/RampedProbe", DATA / "ramped-probe", ROOT + "/RampedProbe/L_Probe"
    pipeline.ROOT, pipeline.DATA, pipeline.LEVEL = root, directory, level
    pipeline.ANIMATION = root + "/A_InteractiveTrainingV1"
    pipeline.BENCH_ANIMATION = root + "/A_InteractiveBenchmarkV1"
    pipeline.ANGLE_ANIMATION = root + "/A_RightElbowAngle"
    pipeline.POSE_STEP_DEGREES = 2. if ramped else None
    pipeline.write = lambda name, value: write(name, value, directory)
    if probe:
        rows = [{"angle_deg": q, "activations": a} for q, a in (
            (75., [0., 0., 0.]), (142.4, [.1, .1, 0.]), (160., [0., 0., 0.]))]
        pipeline.plan = lambda benchmark=False: rows
    else:
        original = pipeline.plan(False)
        activations = [row["activations"] for row in original[:9]] + [[.1, .1, 0.]]
        rows = [{"angle_deg": q, "activations": a} for q in (15., 45., 75., 105., 135., 145., 160.) for a in activations]
        pipeline.plan = lambda benchmark=False: rows
    return pipeline.start(False)


def cache(action, probe=True, role="Fat", ramped=False):
    import emil_tutorial_interactive_cache as pipeline
    pipeline = importlib.reload(pipeline)
    root, directory, level = ((ROOT + "/Probe", DATA / "probe", ROOT + "/Probe/L_Probe")
                              if probe else (ROOT, DATA, LEVEL))
    if ramped:
        root, directory, level = ROOT + "/RampedProbe", DATA / "ramped-probe", ROOT + "/RampedProbe/L_Probe"
    pipeline.ROOT, pipeline.DATA, pipeline.LEVEL = root, directory, level
    pipeline.MANIFEST = directory / "cache.json"
    if action == "finalize": return pipeline.finalize()
    if action == "prepare_export": return pipeline._export_role(role, json.loads(pipeline.MANIFEST.read_text()), True)
    if action == "export": return pipeline.export((role,))
    raise ValueError("Choose finalize, prepare_export or export")


if "REQUEST" in globals():
    action = REQUEST.get("action", "prepare")
    if action in ("finalize", "prepare_export", "export"):
        RESULT = cache(action, REQUEST.get("probe", True), REQUEST.get("role", "Fat"), REQUEST.get("ramped", False))
    else:
        RESULT = {"prepare": prepare, "prepare_probe": prepare_probe,
                  "prepare_ramped_probe": lambda: prepare_probe(True),
                  "ramped_probe": lambda: dataset(True, True),
                  "probe": lambda: dataset(True), "record": lambda: dataset(False)}[action]()
