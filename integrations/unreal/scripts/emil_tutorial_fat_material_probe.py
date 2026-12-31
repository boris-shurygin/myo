"""Isolated native Fat volume-preservation experiment, never a trained model."""

import importlib
import json

import unreal

from emil_flesh import Graph
from emil_tutorial_refined import ROOT as SOURCE_ROOT, DATA as SOURCE_DATA, LEVEL as SOURCE_LEVEL
from emil_tutorial_refined import rig, write
from emil_tutorial_interactive_assets import file_record, editor_only


ROOT = SOURCE_ROOT + "/IncompressibleFatProbe"
DATA = SOURCE_DATA / "incompressible-fat-probe"
LEVEL = ROOT + "/L_Probe"


def prepare():
    editor_only()
    rig(ROOT, DATA)
    source = json.loads((SOURCE_DATA / "coupled.json").read_text(encoding="utf-8"))
    asset = unreal.load_asset(ROOT + "/Flesh_FatMaterialProbe")
    before = file_record(unreal.load_asset(source["flesh"]))
    if asset is None or not (DATA / "coupled.json").is_file():
        # The node's UI incompressibility0.95 corresponds to stored Poisson0.475.
        # SetFleshDefaultProperties stores one half of its UI value. Preserve
        # the other vertices' original float32 value0.3 and every other array.
        groups = source["native_audit"]["geometries"]
        values = []
        for group in groups:
            values.extend([.475 if "Fat" in group["name"] else .3] * group["VertexCount"])
        if len(values) != 9798: raise RuntimeError("Unexpected refined volume topology")
        graph = Graph(ROOT, "FatMaterialProbe", edit=True)
        frozen = graph.node("FGetFleshAssetDataflowNode", "FrozenRefinedVolume", FleshAsset=source["flesh"])
        material = graph.node("FSetCollectionAttributeDataTypedDataflowNode", "FatIncompressibility",
                              GroupName="Dataflow_EStandardGroupNameEnum_Custom", CustomGroupName="Vertices",
                              AttrName="Incompressibility", FloatAttributeData="(" + ",".join(map(str, values)) + ")")
        graph.wire(frozen, material, "Output")
        fat_values = graph.node("FMakeFloatArrayDataflowNode", "FatValues", NumElements=7213, Value=.475)
        dense = graph.node("FFieldMakeDenseFloatArrayDataflowNode", "FullMaterialArray",
                           NumSamplePositions=9798, Default=.3,
                           FieldRemap="(" + ",".join(map(str, range(2585, 9798))) + ")")
        graph.wire(fat_values, dense, "FloatArray", "FieldFloatInput")
        graph.wire(dense, material, "FieldFloatResult", "FloatAttributeData")
        asset = graph.save("FatMaterialProbe", material)
        asset.set_editor_property("skeletal_mesh", unreal.load_asset(SOURCE_ROOT + "/SK_RightDriver"))
        asset.set_editor_property("target_deformation_skeleton", None)
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    from emil_tutorial_diagnostics import _Snapshot
    diagnostic = _Snapshot(asset.get_path_name(), ROOT, "MaterialVerification")
    node, pin = diagnostic.attribute("Vertices", "Incompressibility", "FloatAttributeData")
    diagnostic.size("count", node, pin)
    for operation in ("Min", "Max", "Sum"):
        stats = diagnostic.graph.node("FFloatArrayComputeStatisticsDataflowNode", operation,
                                     OperationName="Dataflow_EStatisticsOperationEnum_" + operation)
        diagnostic.graph.wire(node, stats, pin, "FloatArray")
        diagnostic.emit(operation, stats, "Value")
    values, snapshot = diagnostic.save()
    if (int(values["count"]) != 9798 or abs(float(values["Min"]) - .3) > 1e-5
            or abs(float(values["Max"]) - .475) > 1e-5
            or abs(float(values["Sum"]) - (2585*.3 + 7213*.475)) > .1):
        raise RuntimeError("Native Fat material values did not match the one-variable experiment: " + str(values))
    if before != file_record(unreal.load_asset(source["flesh"])):
        raise RuntimeError("Material experiment changed the source Flesh asset")
    write("coupled.json", dict(source, flesh=asset.get_path_name(), source=before,
          change="Only stored Fat Incompressibility0.3->0.475 (UI0.6->0.95); no topology, binding, mass, stiffness or muscle changes",
          native_material_verification=values, diagnostic=snapshot), DATA)
    world = unreal.EditorLoadingAndSavingUtils.load_map(SOURCE_LEVEL)
    from emil_tutorial import actors
    actors(world).get_editor_property("flesh_component").set_rest_collection(asset)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, LEVEL):
        raise RuntimeError("Cannot save the separate material probe map")
    return {"level": LEVEL, "material_verified": values, "source_unchanged": True}


def start():
    import emil_tutorial_interactive_dataset as pipeline
    pipeline.stop()
    pipeline = importlib.reload(pipeline)
    pipeline.ROOT, pipeline.DATA, pipeline.LEVEL = ROOT, DATA, LEVEL
    pipeline.ANIMATION = ROOT + "/A_InteractiveTrainingV1"
    pipeline.BENCH_ANIMATION = ROOT + "/A_InteractiveBenchmarkV1"
    pipeline.ANGLE_ANIMATION = ROOT + "/A_RightElbowAngle"
    pipeline.POSE_STEP_DEGREES = 2.
    pipeline.write = lambda name, value: write(name, value, DATA)
    rows = [{"angle_deg": q, "activations": a} for q, a in (
        (75., [0., 0., 0.]), (142.4, [.1, .1, 0.]), (160., [0., 0., 0.]))]
    pipeline.plan = lambda benchmark=False: rows
    return pipeline.start(False)


def cache(action, role="Fat"):
    import emil_tutorial_interactive_cache as pipeline
    pipeline = importlib.reload(pipeline)
    pipeline.ROOT, pipeline.DATA, pipeline.LEVEL, pipeline.MANIFEST = ROOT, DATA, LEVEL, DATA / "cache.json"
    return pipeline.finalize() if action == "finalize" else pipeline.export((role,))


if "REQUEST" in globals():
    action = REQUEST.get("action", "prepare")
    RESULT = prepare() if action == "prepare" else start() if action == "start" else cache(action, REQUEST.get("role", "Fat"))
