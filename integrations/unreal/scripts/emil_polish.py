"""Arm-only bones, smooth render normals and explicit presentation materials."""

import unreal


def prepare(report):
    from prepare_emil import ROOT, SOURCE, copy_dynamic
    from prepare_bones import material
    original_asset = unreal.load_asset(SOURCE + "/Meshes/SKM_skeleton_upper_body")
    original = copy_dynamic(original_asset)
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(original_asset)
    bone_names = [str(n) for n in modifier.get_all_bone_names()]
    hand_bones = set()
    for name in bone_names:
        ancestor = name
        while ancestor in bone_names:
            if ancestor == "hand_l":
                hand_bones.add(name)
                break
            ancestor = str(modifier.get_parent_name(ancestor))
    _, parts = original.split_mesh_by_components(unreal.DynamicMeshPool())
    arm = unreal.DynamicMesh()
    unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(original, arm)
    arm.mesh_create_bone_weights()
    kept = []
    for i, part in enumerate(parts):
        _, v, _ = part.get_all_vertex_positions(True)
        points = v.convert_vector_list_to_array()
        lo, hi = min(p.x for p in points), max(p.x for p in points)
        arm_part = hi > 20 and 10 < (lo + hi) / 2 < 54 and (max(p.z for p in points) > 110 or lo > 35)
        shoulder_part = (lo + hi) / 2 > 0 and hi > 8 and max(p.z for p in points) > 125
        if arm_part or shoulder_part:
            _, ids, _ = part.get_all_vertex_i_ds()
            ids = list(ids.convert_index_list_to_array())
            hand_weight, total_weight, shoulder_weight = 0., 0., 0.
            for vid in ids[::max(1, len(ids) // 10)]:
                _, weights, valid = part.get_vertex_bone_weights(vid)
                for weight in weights:
                    total_weight += weight.weight
                    if bone_names[weight.bone_index] in hand_bones:
                        hand_weight += weight.weight
                    if bone_names[weight.bone_index] in ("clavicle_l", "humerus_l"):
                        shoulder_weight += weight.weight
            if total_weight and hand_weight / total_weight > .5:
                continue
            if not arm_part and (not total_weight or shoulder_weight / total_weight < .5):
                continue
            arm.append_mesh(part, unreal.Transform())
            kept.append(i)

    def update(name, dynamic):
        dynamic.compact_mesh()
        dynamic.set_per_vertex_normals()
        mesh = unreal.load_asset(ROOT + "/" + name)
        _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_to_skeletal_mesh(dynamic, mesh,
            unreal.GeometryScriptCopyMeshToAssetOptions(enable_recompute_normals=False,
                enable_recompute_tangents=True), unreal.GeometryScriptMeshWriteLOD())
        if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot update " + name)
        unreal.EditorAssetLibrary.save_loaded_asset(mesh, only_if_is_dirty=False)
        return mesh
    update("SK_Bones", arm)
    if report["step"] == "bones":
        report.update(ok=True, retained_bone_components=kept)
        return
    cut = unreal.Transform(location=unreal.Vector(14, 0, 130),
        rotation=unreal.MathLibrary.make_rot_from_z(unreal.Vector(-1, 0, -.3)))
    for name in ("SK_Skin", "SK_Fat_v2"):
        dynamic = copy_dynamic(unreal.load_asset(ROOT + "/" + name))
        dynamic.apply_mesh_plane_cut(cut, unreal.GeometryScriptMeshPlaneCutOptions(fill_holes=True, fill_spans=True))
        update(name, dynamic)
    report.update(ok=True, retained_bone_components=kept,
                  render_binding_rebuild_required=True, render_surface_normals="smooth")
