"""Project-owned bone carrier and anatomy weights for native kinematic attachments."""

import json
import math
from pathlib import Path
import unreal

from prepare_flesh_activation import SKELETAL_CUBE


def transform(target):
    return unreal.Transform(location=unreal.Vector(*target["position_cm"]),
        rotation=unreal.MathLibrary.quat_rotator(unreal.Quat(*target["quaternion_xyzw"])))


def create_rig(tools, root, source, motion):
    skeleton = unreal.load_asset(root + "/SKEL_Attachments")
    carrier = unreal.load_asset(root + "/SK_AttachmentSeed")
    if carrier is None:
        original = unreal.load_asset(SKELETAL_CUBE)
        skeleton = unreal.EditorAssetLibrary.duplicate_asset(original.get_editor_property("skeleton").get_path_name(), root + "/SKEL_Attachments")
        carrier = unreal.EditorAssetLibrary.duplicate_asset(SKELETAL_CUBE, root + "/SK_AttachmentSeed")
    # Assign through the public setter; the raw Skeleton property is read-only.
    carrier.skeleton = skeleton
    modifier = unreal.SkeletonModifier()
    if not modifier.set_skeletal_mesh(carrier):
        raise RuntimeError("Cannot edit the project-owned attachment skeleton")
    parent = modifier.get_all_bone_names()[0]
    needs_commit = False
    if "MyoRadius" not in [str(n) for n in modifier.get_all_bone_names()]:
        if not modifier.add_bone("MyoHumerus", parent, unreal.Transform()):
            raise RuntimeError("Cannot add native humerus bone")
        if not modifier.add_bone("MyoRadius", "MyoHumerus", transform(motion["radius_in_canonical"][0])):
            raise RuntimeError("Cannot add native radius bone")
        needs_commit = True
    for name, desired in ((parent, unreal.Transform()), ("MyoHumerus", unreal.Transform()),
                          ("MyoRadius", transform(motion["radius_in_canonical"][0]))):
        actual = modifier.get_bone_transform(name, False)
        location_error = math.dist([actual.translation.x, actual.translation.y, actual.translation.z],
                                  [desired.translation.x, desired.translation.y, desired.translation.z])
        a, b = actual.rotation, desired.rotation
        if location_error > 1e-5 or abs(a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w) < 1 - 1e-6:
            modifier.set_bone_transform(name, desired, True)
            needs_commit = True
    if needs_commit and not modifier.commit_skeleton_to_skeletal_mesh():
        raise RuntimeError("Cannot commit native attachment bones")
    for asset in (carrier, skeleton):
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(carrier)
    names = [str(n) for n in modifier.get_all_bone_names()]
    reference = {n: str(modifier.get_bone_transform(n, True)) for n in names}
    (Path(__file__).resolve().parents[3] / "data/unreal/native_biceps/rig-reference.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    mesh = unreal.load_asset(root + "/SK_BICshort_Attachments_v3")
    if mesh is None:
        dynamic = unreal.DynamicMesh()
        vertices = source["vertices_cm"]
        unreal.GeometryScript_MeshEdits.append_buffers_to_mesh(dynamic, unreal.GeometryScriptSimpleMeshBuffers(
            vertices=[unreal.Vector(*v) for v in vertices],
            triangles=[unreal.IntVector(*f) for f in source["triangles"]],
            uv0=[unreal.Vector2D(v[0] * .1, v[2] * .1) for v in vertices]))
        weights = unreal.GeometryScript_BoneWeights
        # USkeleton can retain the cube's old reference pose after mesh edits.
        # Copy the actual edited mesh description and initialize a fresh skeleton.
        seed_dynamic = unreal.DynamicMesh()
        _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(carrier, seed_dynamic,
            unreal.GeometryScriptCopyMeshFromAssetOptions(), unreal.GeometryScriptMeshReadLOD())
        if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot read the edited attachment reference pose")
        weights.copy_bones_from_mesh(seed_dynamic, dynamic)
        skeleton = unreal.load_asset(root + "/SKEL_NativeReference_v3")
        if skeleton is None:
            skeleton = unreal.EditorAssetLibrary.duplicate_asset(
                carrier.get_editor_property("skeleton").get_path_name(), root + "/SKEL_NativeReference_v3")
            if skeleton is None:
                raise RuntimeError("Cannot initialize the native skeleton from the edited carrier")
        weights.mesh_create_bone_weights(dynamic)
        origin = unreal.GeometryScriptBoneWeight(bone_index=names.index("MyoHumerus"), weight=1.)
        insertion = unreal.GeometryScriptBoneWeight(bone_index=names.index("MyoRadius"), weight=1.)
        weights.set_all_vertex_bone_weights(dynamic, [origin])
        for i, vertex in enumerate(vertices):
            # Only the selected attachment caps enter the native constraint node.
            # These weights never directly deform the free tissue vertices.
            if vertex[2] <= source["caps"]["insertion_max_z"] + 1.:
                weights.set_vertex_bone_weights(dynamic, i, [insertion])
        mesh, outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            dynamic, skeleton, root + "/SK_BICshort_Attachments_v3",
            unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                enable_recompute_normals=True, enable_recompute_tangents=True, use_mesh_bone_proportions=True))
        if mesh is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot build native attachment skin-weight carrier")
        unreal.EditorAssetLibrary.save_loaded_asset(mesh, only_if_is_dirty=False)
        unreal.EditorAssetLibrary.save_loaded_asset(skeleton, only_if_is_dirty=False)
    skeleton = mesh.get_editor_property("skeleton")
    animation = unreal.load_asset(root + "/A_MuJoCoMotion_v3")
    if animation is None:
        factory = unreal.AnimSequenceFactory()
        factory.set_editor_property("target_skeleton", skeleton)
        animation = tools.create_asset("A_MuJoCoMotion_v3", root, unreal.AnimSequence, factory)
    controller = animation.get_editor_property("controller")
    frames = motion["frames"]
    controller.open_bracket("Import MuJoCo attachment motion", False)
    controller.remove_all_bone_tracks(False)
    controller.set_number_of_frames(unreal.FrameNumber(150), False)
    # UE accepts only integral frame-rate ratios when converting an existing model.
    # Fresh AnimSequences start at 30 Hz; 150 is a common multiple with our 50 Hz.
    controller.set_frame_rate(unreal.FrameRate(150, 1), False)
    controller.set_frame_rate(unreal.FrameRate(round(1 / frames[0]["control_dt_s"]), 1), False)
    controller.set_number_of_frames(unreal.FrameNumber(len(frames) - 1), False)
    for name, targets in ((str(parent), [None] * len(frames)), ("MyoHumerus", [None] * len(frames)), ("MyoRadius", motion["radius_in_canonical"])):
        if not controller.add_bone_curve(name, False):
            raise RuntimeError(f"Cannot add animation bone {name}")
        positions = [unreal.Vector(*t["position_cm"]) if t else unreal.Vector() for t in targets]
        rotations = [unreal.Quat(*t["quaternion_xyzw"]) if t else unreal.Quat(0, 0, 0, 1) for t in targets]
        if not controller.set_bone_track_keys(name, positions, rotations, [unreal.Vector(1, 1, 1)] * len(frames), False):
            raise RuntimeError(f"Cannot write actual MuJoCo bone poses: {name}")
    identifier = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
        unreal.AnimationCurveIdentifier(), "MyoBICshort", unreal.RawCurveTrackTypes.RCT_FLOAT)
    controller.remove_curve(identifier, False)
    if not controller.add_curve(identifier, 0, False):
        raise RuntimeError("Cannot add native muscle activation channel")
    keys = []
    for frame in frames:
        muscle = next(m for m in frame["muscles"] if m["name"] == "BICshort")
        key = unreal.RichCurveKey()
        key.set_editor_property("time", frame["simulation_time_s"])
        key.set_editor_property("value", muscle["activation"])
        key.set_editor_property("interp_mode", unreal.RichCurveInterpMode.RCIM_LINEAR)
        keys.append(key)
    if not controller.set_curve_keys(identifier, keys, False):
        raise RuntimeError("Cannot write real MuJoCo activation")
    controller.close_bracket(False)
    unreal.EditorAssetLibrary.save_loaded_asset(animation, only_if_is_dirty=False)
    return mesh, animation
