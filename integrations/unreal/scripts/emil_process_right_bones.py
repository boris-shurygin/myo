"""Select complete source bone components by the right-arm skin-weight subtree."""

import json
import math
import os
from pathlib import Path
import sys
import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
from emil_process_source_audit import reference, source_file, run as audit_sources
from emil_process_skeleton_check import run as check_skeleton

SOURCE = '/Game/ExampleContent/5_5_ChaosFlesh/Characters/Emil/Meshes/SKM_skeleton_upper_body'
TARGET = '/Game/MyoArmRigProcess/Skeleton/SK_RightArmBonesV2'


def manifest_path():
    project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    return project/'myo-rig-process/skeleton/right-arm-bones-v2.json'


def verify_reference(source,derived):
    original,copy = reference(source),reference(derived)
    if [row['name'] for row in original]!=[row['name'] for row in copy]:
        raise RuntimeError('The complete source reference hierarchy was not retained')
    maximum = 0.
    for a,b in zip(original,copy):
        if a['parent']!=b['parent']: raise RuntimeError('Derived parent hierarchy changed')
        maximum=max(maximum,math.dist(a['local_position_cm'],b['local_position_cm']))
        q,z=a['local_rotation_xyzw'],b['local_rotation_xyzw']
        dot=abs(sum(x*y for x,y in zip(q,z)))/math.sqrt(sum(x*x for x in q)*sum(x*x for x in z))
        if dot<1.-1e-10 or max(abs(x-y) for x,y in zip(a['local_scale'],b['local_scale']))>1e-6:
            raise RuntimeError('Derived source rotations/scales changed')
    if maximum>.001: raise RuntimeError('Derived reference positions changed')
    return maximum


def build():
    source = unreal.load_asset(SOURCE)
    before = source_file(SOURCE)
    original_reference = reference(source)
    output = Path(os.environ['MYO_FULL_SAMPLE_SESSION'])
    if unreal.EditorAssetLibrary.does_asset_exist(TARGET):
        manifest=manifest_path()
        if not manifest.exists(): raise RuntimeError('Existing derivative has no provenance; recover its verified checkpoint before reuse')
        record=json.loads(manifest.read_text(encoding='utf-8'))
        if record['source_file']!=before or record['derived_file']!=source_file(TARGET):
            raise RuntimeError('Original/derived bone fingerprint differs from its checkpoint')
        record['max_reference_translation_error_cm']=verify_reference(source,unreal.load_asset(TARGET))
        record['reused_verified_derivative']=True
        (output/'right-arm-bones.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        return TARGET
    allowed = {'clavicle_r'}
    while True:
        expanded = allowed | {row['name'] for row in original_reference if row['parent'] in allowed}
        if expanded==allowed: break
        allowed=expanded
    raw = unreal.DynamicMesh()
    lod = unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL,lod_index=0)
    _,outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        source,raw,unreal.GeometryScriptCopyMeshFromAssetOptions(),lod)
    if outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError('Cannot read original bone source geometry')
    _,info = unreal.GeometryScript_BoneWeights.get_all_bones_info(raw)
    names = {row.index:str(row.name) for row in info}
    _,parts = raw.split_mesh_by_components(unreal.DynamicMeshPool())
    combined = unreal.DynamicMesh()
    unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,combined)
    combined.mesh_create_bone_weights()
    selected,ambiguous,bilateral = [],[],[]
    for index,part in enumerate(parts):
        part.compact_mesh()
        weights = set()
        for vertex in range(part.get_vertex_count()):
            _,values,valid = unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(part,vertex)
            if not valid: raise RuntimeError('Source part has no bone weights')
            weights.update(names[value.bone_index] for value in values if value.weight>0.)
        row = {'component':index,'vertices':part.get_vertex_count(),'triangles':part.get_triangle_count(),
            'influencing_bones':sorted(weights)}
        if weights and weights<=allowed:
            unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,part)
            combined.append_mesh(part,unreal.Transform())
            selected.append(row)
        elif weights & allowed:
            if any(name.endswith('_l') or '_l_' in name for name in weights):
                bilateral.append({**row,'excluded_reason':'Whole connected torso component has both left and right limb influences'})
            else:
                ambiguous.append(row)
    if ambiguous:
        raise RuntimeError('Whole-part right-arm selection is ambiguous; no spatial cut or guessed weights applied: '+json.dumps(ambiguous))
    if not selected: raise RuntimeError('No complete right-arm components selected')
    covered={name for row in selected for name in row['influencing_bones']}
    if not {'clavicle_r','humerus_r','ulna_r','hand_r'}<=covered:
        raise RuntimeError('The selected source omits an entire shoulder/forearm region; reject before rendering')
    combined.compact_mesh()
    derived,outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
        combined,source.skeleton,TARGET,unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
            enable_recompute_normals=False,enable_recompute_tangents=False,
            materials={'Surface':source.materials[0].material_interface},use_mesh_bone_proportions=True))
    if derived is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError('Cannot preserve source bone geometry and reference skeleton')
    if not unreal.EditorAssetLibrary.save_loaded_asset(derived,only_if_is_dirty=False):
        raise RuntimeError('Cannot save derived right-arm bones')
    derived_reference = reference(derived)
    if len(derived_reference)!=len(original_reference): raise RuntimeError('The full source reference skeleton was lost')
    if source_file(SOURCE)!=before: raise RuntimeError('The original bone asset changed')
    record = {'source':SOURCE,'source_file':before,'derived':TARGET,
        'selection':'Complete connected components; every positive skin weight belongs to the clavicle_r subtree',
        'selected_components':selected,'ambiguous_components':ambiguous,'allowed_bones':sorted(allowed),
        'excluded_bilateral_components':bilateral,
        'vertices':combined.get_vertex_count(),'triangles':combined.get_triangle_count(),
        'source_reference_bones':len(original_reference),'derived_reference_bones':len(derived_reference),
        'spatial_cut_used':False,'skin_weights_recomputed':False,'bone_surface_visually_accepted':False}
    record['max_reference_translation_error_cm']=verify_reference(source,derived)
    record['derived_file']=source_file(TARGET)
    manifest=manifest_path()
    manifest.parent.mkdir(parents=True,exist_ok=True)
    manifest.write_text(json.dumps(record,indent=2),encoding='utf-8')
    (output/'right-arm-bones.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return TARGET


if __name__=='__main__':
    audit_sources()
    check_skeleton(build(),'/Game/MyoArmRigProcess/Skeleton/A_RightElbowV2')
