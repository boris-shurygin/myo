"""Preserve Emil's source surfaces/weights while isolating the left arm."""

import json
import unreal

MUSCLES = {19: "DeltoidLateral", 20: "DeltoidAnterior", 21: "DeltoidPosterior",
           59: "Biceps", 60: "Brachialis", 61: "Coracobrachialis",
           62: "TricepsLateral", 63: "TricepsLong", 64: "TricepsMedial"}


def prepare(report):
    from prepare_emil import PROJECT, ROOT, SOURCE, copy_dynamic, xyz
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    source = unreal.load_asset(SOURCE + "/Meshes/SKM_Emil_upperBodyMuscles")
    skeleton = unreal.load_asset(ROOT + "/SKEL_EmilArm")
    if skeleton is None:
        skeleton = unreal.EditorAssetLibrary.duplicate_asset(source.skeleton.get_path_name(), ROOT + "/SKEL_EmilArm")
    dynamic = copy_dynamic(source)
    _, parts = dynamic.split_mesh_by_components(unreal.DynamicMeshPool())
    selected = {p["id"]: p for p in json.loads((PROJECT / "data/epic/emil/geometry.json").read_text())["parts"]
                if p.get("asset") and p["vertices"] > 50}
    combined = unreal.DynamicMesh()
    unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(dynamic, combined)
    combined.mesh_create_bone_weights()
    records = []
    for i, part in enumerate(parts):
        if i not in selected:
            continue
        combined.append_mesh(part, unreal.Transform())
        records.append({**selected[i], "name": MUSCLES.get(i, f"Forearm_{i}"),
                        "volume_cm3": part.get_mesh_volume_area()[0]})

    def save_skeletal(mesh, name, material):
        path = ROOT + "/" + name
        asset = unreal.load_asset(path)
        if asset is None:
            asset, outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
                mesh, skeleton, path, unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                    enable_recompute_normals=True, enable_recompute_tangents=True,
                    materials={"Surface": material}, use_mesh_bone_proportions=True))
            if asset is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
                raise RuntimeError("Cannot create " + path)
            if not unreal.EditorAssetLibrary.save_loaded_asset(asset):
                raise RuntimeError("Cannot persist " + path)
        report[name] = {"asset": path, "vertices": mesh.get_vertex_count(), "bounds": str(asset.get_bounds())}
        return asset

    from prepare_bones import material
    muscle_material = unreal.load_asset(SOURCE + "/Materials/M_Emil_MSS_Msl_Top1")
    bone_material = unreal.load_asset(SOURCE + "/Materials/M_Emil_MSS_Skel1")
    skin_material = material("M_EmilSkin", (.57, .32, .20), two_sided=True)
    fat_material = material("M_EmilFat", (.84, .62, .25), two_sided=True)
    save_skeletal(combined, "SK_Muscles", muscle_material)
    plane = unreal.Transform(location=unreal.Vector(10, 0, 0),
                             rotation=unreal.MathLibrary.make_rot_from_z(unreal.Vector(-1, 0, 0)))
    # Z axis of the cut frame is -X: retain the positive-X arm, cap shoulder.
    for original, name, mat in (("SKM_skeleton_upper_body", "SK_Bones", bone_material),
                                ("SKM_skin_coarse", "SK_Skin", skin_material)):
        mesh = copy_dynamic(unreal.load_asset(SOURCE + "/Meshes/" + original))
        mesh.apply_mesh_plane_cut(plane, unreal.GeometryScriptMeshPlaneCutOptions(fill_holes=True, fill_spans=True))
        _, v, _ = mesh.get_all_vertex_positions(True)
        points = v.convert_vector_list_to_array()
        if min(p.x for p in points) < 9.99 or max(p.x for p in points) < 45:
            raise RuntimeError("Shoulder cut retained the wrong side")
        save_skeletal(mesh, name, mat)
    skin = copy_dynamic(unreal.load_asset(SOURCE + "/Meshes/SKM_skin_coarse"))
    fat = copy_dynamic(unreal.load_asset(SOURCE + "/Meshes/SM_EmilFat"))
    fat.apply_mesh_plane_cut(plane, unreal.GeometryScriptMeshPlaneCutOptions(fill_holes=True, fill_spans=True))
    fat.compact_mesh()
    fat.apply_simplify_to_triangle_count(4000, unreal.GeometryScriptSimplifyMeshOptions(allow_seam_collapse=True))
    unreal.GeometryScript_BoneWeights.transfer_bone_weights_from_mesh(skin, fat)
    save_skeletal(fat, "SK_Fat_v2", fat_material)
    static_path = ROOT + "/Source/SM_FatArm_v2"
    static = unreal.load_asset(static_path)
    if static is None:
        static, outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
            fat, static_path, unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
        if static is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create fat volume source")
        unreal.EditorAssetLibrary.save_loaded_asset(static)
    unreal.EditorAssetLibrary.save_loaded_asset(skeleton)
    report.update(ok=True, muscles=records, skeleton=skeleton.get_path_name())
