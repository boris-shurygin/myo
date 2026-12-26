"""Read source skeletal frames for the rig process; never load ML or tissue caches."""

import hashlib
import json
import math
import os
from pathlib import Path
import unreal

SOURCES = {
    'bones':'/Game/Characters/Emil/Models/MusculoSkeletalSystem/skm_emil_skeleton',
    'driver':'/Game/Characters/Emil/Rig/skm_Emil_driver',
    'body':'/Game/Characters/Emil/Models/Body/skm_Emil',
}
ARM = ('clavicle_r','humerus_r','humerus_r_twist_01','humerus_r_twist_02',
       'ulna_r','ulna_r_twist_00','ulna_r_twist_01','ulna_r_twist_02','hand_r')


def reference(asset):
    modifier = unreal.SkeletonModifier()
    if not modifier.set_skeletal_mesh(asset):
        raise RuntimeError('Cannot read source skeleton: '+asset.get_path_name())
    result = []
    for name in modifier.get_all_bone_names():
        local = modifier.get_bone_transform(name,False)
        world = modifier.get_bone_transform(name,True)
        result.append({'name':str(name),'parent':str(modifier.get_parent_name(name)),
            'local_position_cm':local.translation.to_tuple(),
            'local_rotation_xyzw':local.rotation.to_tuple(),'local_scale':local.scale3d.to_tuple(),
            'global_position_cm':world.translation.to_tuple(),
            'global_rotation_xyzw':world.rotation.to_tuple()})
    return result


def source_file(path):
    project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    filename = project/'Content'/path.removeprefix('/Game/')
    filename = filename.with_suffix('.uasset')
    with filename.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    return {'path':str(filename),'sha256':digest,'bytes':filename.stat().st_size}


def length(a,b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def run():
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    registry.search_all_assets(True)
    assets = registry.get_assets_by_path('/Game/Characters/Emil',recursive=True)
    inventory = [{'path':str(row.package_name),'class':str(row.asset_class_path.asset_name)} for row in assets]
    rows = {}
    inputs=dict(SOURCES)
    tutorial='/Game/ExampleContent/5_5_ChaosFlesh/Characters/Emil/Meshes/'
    for role,name in (('tutorial_bones','SKM_skeleton_upper_body'),('tutorial_muscles','SKM_Emil_upperBodyMuscles'),('tutorial_skin','SKM_skin_coarse')):
        if unreal.EditorAssetLibrary.does_asset_exist(tutorial+name):inputs[role]=tutorial+name
    for role,path in inputs.items():
        before = source_file(path)
        mesh = unreal.load_asset(path)
        if not isinstance(mesh,unreal.SkeletalMesh): raise RuntimeError('Missing source mesh '+path)
        bones = reference(mesh)
        indexed = {row['name']:row for row in bones}
        missing = [name for name in ARM if name not in indexed]
        rows[role] = {'asset':path,'skeleton':mesh.skeleton.get_path_name(),'source_file':before,
            'reference':bones,'bones':len(bones),'right_arm':{name:indexed[name] for name in ARM if name in indexed},
            'missing_right_arm_bones':missing}
        if any(name not in indexed for name in ('humerus_r','ulna_r','hand_r')):
            rows[role]['canonical_arm_measurements_available'] = False
            if before!=source_file(path): raise RuntimeError('Read-only audit changed source '+path)
            continue
        shoulder,elbow,hand = [indexed[name]['global_position_cm'] for name in ('humerus_r','ulna_r','hand_r')]
        a = [y-x for x,y in zip(shoulder,elbow)]
        b = [y-x for x,y in zip(elbow,hand)]
        cosine = sum(x*y for x,y in zip(a,b))/(length(shoulder,elbow)*length(elbow,hand))
        axis = [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
        norm = math.sqrt(sum(x*x for x in axis))
        if norm<1e-8: raise RuntimeError('Reference pose does not define a bending plane')
        rows[role].update({'canonical_arm_measurements_available':True,
            'upper_length_cm':length(shoulder,elbow),'forearm_length_cm':length(elbow,hand),
            'reference_flexion_deg':math.degrees(math.acos(max(-1.,min(1.,cosine)))),
            'inferred_bending_normal':[x/norm for x in axis],
            'inferred_axis_is_authored_joint_constraint':False})
        if before!=source_file(path): raise RuntimeError('Read-only audit changed source '+path)
    canonical = rows['bones']['right_arm']
    comparisons = {}
    for role in [name for name in rows if name!='bones']:
        other = rows[role]['right_arm']
        common = set(canonical)&set(other)
        comparisons[role] = {'same_skeleton_asset':rows[role]['skeleton']==rows['bones']['skeleton'],
            'common_right_arm_bones':sorted(common),
            'maximum_joint_position_difference_cm':max((length(canonical[n]['global_position_cm'],other[n]['global_position_cm']) for n in common),default=None),
            'parent_differences':[n for n in sorted(common) if canonical[n]['parent']!=other[n]['parent']]}
    report = {'ok':True,'engine':unreal.SystemLibrary.get_engine_version(),'stage':'source_skeleton_audit',
        'read_only':True,'native_flesh_used':False,'ml_used':False,'animation_used':False,
        'skeletal_geometry_visually_accepted':False,'joint_axis_anatomically_accepted':False,
        'source_assets':rows,'right_arm_reference_comparisons':comparisons,
        'ue_simulation_asset_candidates':[a for a in inventory if any(word in a['class'].lower() for word in ('flesh','dataflow','tetra'))],
        'muscle_assets':[a for a in inventory if 'musculo' in a['path'].lower() or 'muscle' in a['path'].lower()],
        'artsource_simulation_rig_inspected':False}
    driver = {row['name']:row for row in rows['driver']['reference']}
    visible = {row['name']:row for row in rows['bones']['reference']}
    report['driver_primary_joint_mapping'] = [
        {'source':name+'_drv','target':name,
         'position_difference_cm':length(visible[name]['global_position_cm'],driver[name+'_drv']['global_position_cm'])}
        for name in ('root','clavicle_r','humerus_r','ulna_r','hand_r') if name+'_drv' in driver]
    report['driver_mapping_rule'] = 'Explicit _drv suffix mapping for primary joints; different skeleton assets and bone counts'
    output = Path(os.environ['MYO_FULL_SAMPLE_SESSION'])
    (output/'source-rig-audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    unreal.log('Source skeleton audit completed: '+str(output/'source-rig-audit.json'))
    return report


if __name__=='__main__':
    run()
