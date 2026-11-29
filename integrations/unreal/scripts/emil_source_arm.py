"""Select whole source components for one arm; preserve geometry and the full source rig."""

import json
import unreal
from prepare_emil import PROJECT,SOURCE,copy_dynamic

ROOT = "/Game/Generated/EmilArm_v2"
PARTS = {
    "right":{"muscles":[16,17,18,*range(69,74),*range(77,101)],"biceps":[95],
             "bones":[1,3,4,6,8,10,13,15,17,19,21,23,25,26,28,30,32,34,37,39,41,44,50,52,54]},
    "left":{"muscles":[19,20,21,*range(35,40),*range(43,65)],"biceps":[59],
            "bones":[0,2,5,7,9,11,12,14,16,18,20,22,24,27,29,31,33,35,36,38,40,43,49,51,53]},
}


def prepare(side):
    selected = PARTS[side]
    paths = {kind:ROOT+"/SK_Source"+side.title()+"Arm"+kind.title() for kind in selected}
    if all(unreal.EditorAssetLibrary.does_asset_exist(path) for path in paths.values()):
        return paths
    report = {"side":side,"selection":"whole connected components of original Emil assets",
              "geometry_edits":False,"rig":"all 87 source bones retained",
              "source_provenance_manifest":"data/epic/emil/provenance.json","assets":{}}
    for source_name,kinds in (("SKM_Emil_upperBodyMuscles",("muscles","biceps")),
                              ("SKM_skeleton_upper_body",("bones",))):
        source = unreal.load_asset(SOURCE+"/Meshes/"+source_name)
        raw = copy_dynamic(source)
        _,parts = raw.split_mesh_by_components(unreal.DynamicMeshPool())
        for kind in kinds:
            combined = unreal.DynamicMesh()
            unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,combined)
            combined.mesh_create_bone_weights()
            for index in selected[kind]:
                part = parts[index]
                unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,part)
                combined.append_mesh(part,unreal.Transform())
            combined.compact_mesh()
            mesh = unreal.load_asset(paths[kind])
            if mesh is None:
                mesh,outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
                    combined,source.skeleton,paths[kind],unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                        enable_recompute_normals=False,enable_recompute_tangents=False,
                        materials={"Surface":source.materials[0].material_interface},use_mesh_bone_proportions=True))
                if mesh is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
                    raise RuntimeError("Cannot preserve the source "+side+" "+kind)
                unreal.EditorAssetLibrary.save_loaded_asset(mesh)
            report["assets"][kind] = {"source":source.get_path_name(),"components":selected[kind],
                "derived":paths[kind],"vertices":combined.get_vertex_count(),"triangles":combined.get_triangle_count()}
    folder = PROJECT/"data/epic/emil/rebuild"
    folder.mkdir(parents=True,exist_ok=True)
    (folder/("source-"+side+"-arm.json")).write_text(json.dumps(report,indent=2))
    return paths
