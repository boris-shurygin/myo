"""Section 8 of the Emil tutorial: native curve sampling at the source rest pose.

Only generated assets are authored.  The existing coupled collection supplies
all geometry, constraints and render bindings; no constitutive solve runs here.
"""

import hashlib
import json
import math
import time

import unreal

from emil_flesh import Graph
from emil_tutorial import ROOT, DATA, CLIP
from prepare_emil import PROJECT, SOURCE


REVISION = "V1"
CURVE = "BicepsActivation"
BASE_FLESH = ROOT + "/Flesh_CoupledLayersV1"
CARRIER = ROOT + "/SK_RightCurveCarrier" + REVISION
ANIMATION = ROOT + "/A_RightCurveSampling" + REVISION
MANIFEST = DATA / "section8-curves-provenance.json"


def _editor_only():
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is not None:
        raise RuntimeError("End PIE before preparing tutorial curve assets")


def _digest(path):
    package = path.split(".", 1)[0]
    file = PROJECT / "integrations/unreal/MyoD1/Content" / (package[6:] + ".uasset")
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _protected():
    paths = [ROOT + "/SK_RightBones", SOURCE + "/Meshes/SKM_skeleton_upper_body", CLIP]
    bones = unreal.load_asset(paths[0])
    if bones is None:
        raise RuntimeError("Prepare the original right-arm tutorial sources first")
    paths.append(bones.skeleton.get_path_name())
    return {path: _digest(path) for path in paths}


def _unchanged(before):
    if _protected() != before:
        raise RuntimeError("A protected source mesh, skeleton or stock animation changed")


def _record(key, value):
    DATA.mkdir(parents=True, exist_ok=True)
    report = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    report.update(revision=REVISION, curve=CURVE, tutorial_stage=8, mujoco_connected=False)
    report[key] = value
    MANIFEST.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _metadata_class():
    return unreal.load_class(None, "/Script/Engine.AnimCurveMetaData")


def _metadata_names(mesh):
    # AnimCurveMetaData is not Python-wrapped and its map is protected.  A
    # transient Skeleton exposes the engine's public metadata query instead.
    host = unreal.new_object(unreal.Skeleton)
    metadata = [value for value in mesh.get_editor_property("asset_user_data")
                if value.get_class() == _metadata_class()]
    host.set_editor_property("asset_user_data", [unreal.SystemLibrary.duplicate_object(value, host)
                                                for value in metadata])
    return [str(name) for name in host.get_curve_meta_data_names()]


def carrier():
    """Return a source-bone duplicate with exactly one native metadata curve."""
    _editor_only()
    before = _protected()
    mesh = unreal.load_asset(CARRIER)
    if mesh is None:
        mesh = unreal.EditorAssetLibrary.duplicate_asset(ROOT + "/SK_RightBones", CARRIER)
        if mesh is None:
            raise RuntimeError("Cannot create generated curve carrier")
        host = unreal.new_object(unreal.Skeleton)
        if not host.add_curve_meta_data(unreal.Name(CURVE), False):
            raise RuntimeError("Native curve metadata creation failed")
        source = next(value for value in host.get_editor_property("asset_user_data")
                      if value.get_class() == _metadata_class())
        metadata = unreal.SystemLibrary.duplicate_object(source, mesh, unreal.Name("TutorialBicepsCurveMetadata"))
        if metadata is None:
            raise RuntimeError("Cannot copy native metadata into generated carrier")
        other = [value for value in mesh.get_editor_property("asset_user_data")
                 if value.get_class() != _metadata_class()]
        mesh.set_editor_property("asset_user_data", other + [metadata])
        if not unreal.EditorAssetLibrary.save_loaded_asset(mesh, only_if_is_dirty=False):
            raise RuntimeError("Cannot save generated curve carrier")
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(mesh)
    bones = list(modifier.get_all_bone_names())
    if len(bones) != 87 or mesh.skeleton != unreal.load_asset(ROOT + "/SK_RightBones").skeleton:
        raise RuntimeError("Curve carrier must preserve the original 87-bone skeleton")
    names = _metadata_names(mesh)
    if names != [CURVE]:
        raise RuntimeError("Unexpected carrier metadata; use a new explicit revision: " + str(names))
    _unchanged(before)
    _record("carrier", {"asset": mesh.get_path_name(), "source": ROOT + "/SK_RightBones",
        "bones": len(bones), "metadata_curves": names, "geometry_edits": False,
        "metadata_authoring": "Public transient Skeleton.add_curve_meta_data and native subobject duplication",
        "protected_sha256": before})
    return mesh


def mapping(flesh_path=BASE_FLESH):
    """Read the actual active geometry transform name, never infer a Tet suffix."""
    _editor_only()
    from emil_tutorial_diagnostics import _Snapshot
    asset = unreal.load_asset(flesh_path)
    if asset is None:
        raise RuntimeError("Prepare the coupled tutorial collection first")
    digest = _digest(flesh_path)
    cache = DATA / ("section8-map-" + asset.get_name() + ".json")
    if cache.exists():
        previous = json.loads(cache.read_text(encoding="utf-8"))
        if previous["source_sha256"] == digest:
            return previous
    snapshot = _Snapshot(flesh_path, ROOT, "Section8Map" + str(time.time_ns()))
    g = snapshot.graph
    count = g.node("FGetNumElementsInCollectionGroupDataflowNode", "CountActiveMuscles",
                   GroupName="Dataflow_EStandardGroupNameEnum_Custom", CustomGroupName="MuscleActivation")
    g.wire(snapshot.source, count, "Output")
    snapshot.emit("count", count, "NumElements")
    previous = None
    for group, attribute, pin, key in (
        ("MuscleActivation", "GeometryGroupIndex", "Int32AttributeData", "geometry_index"),
        ("Geometry", "TransformIndex", "Int32AttributeData", "transform_index"),
        ("Transform", "BoneName", "StringAttributeData", "muscle_name")):
        values, output = snapshot.attribute(group, attribute, pin)
        element = g.node("FDataflowGetArrayElementNode", "Element" + key, Index=0)
        g.wire(values, element, output, "Array")
        if previous is not None:
            g.wire(previous, element, "Element", "Index")
        snapshot.emit(key, element, "Element")
        previous = element
    curves, output = snapshot.attribute("MuscleActivation", "MuscleActivationCurveName", "StringAttributeData")
    element = g.node("FDataflowGetArrayElementNode", "Curve0", Index=0)
    g.wire(curves, element, output, "Array")
    prefix = g.node("FStringAppendDataflowNode", "CurvePrefix", String1="[")
    g.wire(element, prefix, "Element", "String2")
    suffix = g.node("FStringAppendDataflowNode", "CurveSuffix", String2="]")
    g.wire(prefix, suffix, "String", "String1")
    snapshot.emit("curve", suffix, "String")
    values, diagnostic = snapshot.save()
    if int(values["count"]) != 1:
        raise RuntimeError("This tutorial stage expects exactly one active biceps")
    result = {"source_flesh": flesh_path, "source_sha256": digest,
        "geometry_index": int(values["geometry_index"]), "transform_index": int(values["transform_index"]),
        "muscle_name": values["muscle_name"], "curve_name": values["curve"][1:-1], "diagnostic": diagnostic}
    cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _fresh_graph_name(base):
    attempt = 1
    while True:
        name = base + REVISION + ("" if attempt == 1 else "_Attempt" + str(attempt))
        if unreal.load_asset(ROOT + "/DF_" + name) is None and unreal.load_asset(ROOT + "/Flesh_" + name) is None:
            return name
        attempt += 1


def _animation_report(animation, mesh):
    if not hasattr(unreal, "AnimationLibrary"):
        unreal.load_module("AnimationBlueprintLibrary")
    lib = unreal.AnimationLibrary
    names = [str(name) for name in lib.get_animation_curve_names(animation, unreal.RawCurveTrackTypes.RCT_FLOAT)]
    times, values = lib.get_float_keys(animation, unreal.Name(CURVE))
    expected_times = (0., 5. / 30., 10. / 30.)
    if names != [CURVE] or len(times) != 3 or any(abs(a-b) > 1e-6 for a,b in zip(times,expected_times)) or list(values) != [0.,1.,0.]:
        raise RuntimeError("Native curve sampling animation has unexpected keys")
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(mesh)
    bone_names = list(modifier.get_all_bone_names())
    evaluated_curves = []
    options = unreal.AnimPoseEvaluationOptions(optional_skeletal_mesh=mesh, evaluate_curves=True)
    for sample_time, expected_curve in zip(times, values):
        pose = unreal.AnimPoseExtensions.get_anim_pose_at_time(animation, sample_time, options)
        if set(map(str, pose.get_bone_names())) != set(map(str, bone_names)):
            raise RuntimeError("Native sampling animation did not evaluate all original bones")
        curve_value = pose.get_curve_weight(unreal.Name(CURVE))
        evaluated_curves.append(curve_value)
        if abs(curve_value - expected_curve) > 1e-6:
            raise RuntimeError("Evaluated native activation differs from its authored curve")
        for name in bone_names:
            expected = modifier.get_bone_transform(name, False)
            actual = pose.get_bone_pose(name, unreal.AnimPoseSpaces.LOCAL)
            q, reference = actual.rotation.to_tuple(), expected.rotation.to_tuple()
            rotation_error = min(math.dist(q, reference), math.dist(q, tuple(-c for c in reference)))
            if math.dist(actual.translation.to_tuple(), expected.translation.to_tuple()) > 1e-4 or rotation_error > 1e-5 or math.dist(actual.scale3d.to_tuple(), expected.scale3d.to_tuple()) > 1e-5:
                raise RuntimeError("Native curve sampling changed the reference pose: " + str(name))
    return {"asset": animation.get_path_name(), "curve_names": names,
        "times_s": list(times), "values": list(values), "evaluated_curve_values": evaluated_curves,
        "verified_reference_bones": len(bone_names), "verified_pose_times": len(times),
        "sampled_frames": lib.get_num_frames(animation), "length_s": animation.get_play_length(),
        "frame_rate": 30, "num_frames_per_muscle": 10, "pose": "original source reference pose"}


def sampling_animation():
    """Generate the tutorial's native 0→1→0 rest-pose animation, not a stock edit."""
    _editor_only()
    before = _protected()
    mesh = carrier()
    animation = unreal.load_asset(ANIMATION)
    previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
    graph_info = {key: value for key, value in previous.get("sampling_animation", {}).items()
                  if key in ("dataflow", "terminal")}
    if animation is None:
        factory = unreal.AnimSequenceFactory()
        factory.set_editor_property("target_skeleton", mesh.skeleton)
        animation = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            ANIMATION.rsplit("/", 1)[1], ROOT, unreal.AnimSequence, factory)
        if animation is None:
            raise RuntimeError("Cannot create generated curve sampling animation")
        graph = Graph(ROOT, _fresh_graph_name("CurveSampling"))
        terminal = graph.node("FCurveSamplingAnimationAssetTerminalNode", "CurveSamplingAnimation",
            SkeletalMeshAsset=mesh.get_path_name(), AnimationAsset=animation.get_path_name(),
            FrameRate=30, NumFramesPerMuscle=10)
        # This terminal resets and auto-saves its target.  Its target is always
        # the new generated animation above; the stock liftWeights is protected.
        unreal.DataflowBlueprintLibrary.evaluate_terminal_node_by_name(graph.graph, terminal, animation)
        if not unreal.EditorAssetLibrary.save_loaded_asset(graph.graph, only_if_is_dirty=False):
            raise RuntimeError("Cannot save native curve sampling graph")
        graph_info = {"dataflow": graph.graph.get_path_name(), "terminal": str(terminal)}
    report = _animation_report(animation, mesh)
    report.update(graph_info)
    _unchanged(before)
    _record("sampling_animation", report)
    return animation


def coupled():
    """Add a curve association to a copy of the frozen coupled collection."""
    _editor_only()
    before = _protected()
    mesh = carrier()
    muscle = mapping()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    previous = manifest.get("coupled_collection")
    if previous:
        if previous["source_sha256"] != muscle["source_sha256"]:
            raise RuntimeError("The coupled source changed; use an explicit new curve revision")
        asset = unreal.load_asset(previous["asset"])
        if asset is not None:
            return asset
    source = unreal.load_asset(BASE_FLESH)
    name = _fresh_graph_name("CoupledCurves")
    graph = Graph(ROOT, name)
    frozen = graph.node("FGetFleshAssetDataflowNode", "FrozenCoupled", FleshAsset=source.get_path_name())
    read = graph.node("FReadSkeletalMeshCurvesDataflowNode", "BicepsCurveAssociation",
        SkeletalMesh=mesh.get_path_name(),
        CurveMuscleNameArray='((CurveName="' + CURVE + '",MuscleName="' + muscle["muscle_name"] + '"))')
    graph.wire(frozen, read, "Output")
    asset = graph.save(name, read)
    for property_name in ("skeletal_mesh", "target_deformation_skeleton"):
        asset.set_editor_property(property_name, source.get_editor_property(property_name))
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Cannot save curve-driven coupled collection")
    check = mapping(asset.get_path_name())
    if check["muscle_name"] != muscle["muscle_name"] or check["curve_name"] != CURVE:
        raise RuntimeError("Native curve-to-muscle association was not retained")
    _unchanged(before)
    _record("coupled_collection", {"asset": asset.get_path_name(),
        "source": BASE_FLESH, "source_sha256": muscle["source_sha256"], "association": check,
        "geometry_constraints_and_surface_bindings": "Copied from the frozen coupled tutorial collection",
        "solver_runtime_requirement": "do_muscle_activation=True; override_muscle_activation_with_animated_curves=True",
        "constitutive_solver_executed": False})
    return asset


def prepare():
    """Prepare section 8 assets without starting PIE, simulation or ML training."""
    animation, flesh = sampling_animation(), coupled()
    return {"carrier": CARRIER, "animation": animation.get_path_name(),
        "flesh": flesh.get_path_name(), "curve": CURVE, "provenance": str(MANIFEST),
        "native_solver_response_validated": False, "ml_training_performed": False}
