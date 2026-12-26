"""Continuous native Chaos bone fields from original, unchanged bone surfaces."""

import hashlib
import faulthandler
import json
from pathlib import Path

import numpy as np
import unreal

from emil_process_source_audit import source_file

SPACING_CM=.05


def sources():
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    folder=project/'myo-rig-process/muscles'
    manifest=json.loads((folder/'bone-reference-surfaces.json').read_text(encoding='utf-8'))
    if source_file(manifest['source'])!=manifest['source_file']:
        raise RuntimeError('Original bone source changed')
    bones=np.load(folder/'bone-reference-surfaces.npz')
    scene=json.loads((folder/'sceneFootprintCollidersMerged.json').read_text(encoding='utf-8'))
    reference={r['name']:r for r in scene['active']['rig']['reference']}
    rows=[]
    for component,bone in ((21,'humerus_r'),(22,'ulna_r'),(23,'ulna_r')):
        original=bones['faces'][bones['face_geometry']==component]
        ids,indices=np.unique(original,return_inverse=True)
        vertices=bones['points'][ids].astype(float);faces=indices.reshape(-1,3)
        signed=float(np.einsum('ij,ij->i',vertices[faces[:,0]],np.cross(vertices[faces[:,1]],vertices[faces[:,2]])).sum()/6.)
        if signed<0:faces=faces[:,[0,2,1]]
        ref=reference[bone]
        frame=unreal.Transform(location=unreal.Vector(*ref['global_position_cm']),
            rotation=unreal.Quat(*ref['global_rotation_xyzw']).rotator())
        rows.append(dict(source_component=component,bone=bone,vertices=vertices,faces=faces,
            grid_to_source=frame,original_signed_volume_cm3=signed,
            collider_winding_reversed=signed<0))
    return manifest,folder,scene,rows


def audit():
    output=Path(__import__('os').environ['MYO_RIG_OUTPUT'])
    trace=(output/'author-stack.log').open('w',encoding='utf-8')
    faulthandler.dump_traceback_later(30,repeat=True,file=trace)
    from emil_process_muscles import store
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.audit_emil_collision_fit import inside_surface
    from scripts.audit_emil_native_bones import inverse_hinge
    source,folder,scene,parts=sources()
    plugin=json.loads((folder.parent/'native-plugin.json').read_text(encoding='utf-8'))
    native=NativeCollection(scene['active']['derived_file']['path'])
    rest=native.read('Vertices','Vertex',1,3).astype(float)
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    baseline=Path(__file__).resolve().parents[3]/'.cache/unreal/rig-process-collider-merged-solve-01'
    raw=np.load(baseline/'native-particles.npz')
    quality=json.loads((baseline/'native-quality-audit.json').read_text(encoding='utf-8'))
    query_ids=np.array([14371,14329,12095,12041,12108,13961,13741,12441,12402])
    motion=raw['positions'][quality['states'][2]['raw_sample'],query_ids].astype(float)
    results=[];archive={}
    for part in parts:
        vertices,faces=part['vertices'],part['faces'];triangles=vertices[faces]
        normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        area=np.linalg.norm(normals,axis=1);normals/=area[:,None]
        selected=np.argsort(area)[-20:];centres=triangles[selected].mean(1)
        probes=np.concatenate([centres-.1*normals[selected],centres+.1*normals[selected]])
        signs=np.array([-1 if inside_surface(p,triangles) else 1 for p in probes])
        query_motion=motion if part['source_component']==21 else inverse_hinge(motion,
            scene['active']['rig']['mapping'],120.)
        queries=np.concatenate([vertices,triangles.mean(1),rest,probes,query_motion])
        (output/'field-phase.json').write_text(json.dumps({'component':part['source_component'],
            'phase':'native field build and query','queries':len(queries),'vertices':len(vertices),'faces':len(faces)}))
        result=json.loads(unreal.EmilNativeChecks.bone_field_audit(
            [unreal.Vector(*p.tolist()) for p in vertices],faces.ravel().tolist(),part['grid_to_source'],
            SPACING_CM,[unreal.Vector(*p.tolist()) for p in queries]))
        if 'error' in result:raise RuntimeError(result['error'])
        (output/'field-phase.json').write_text(json.dumps({'component':part['source_component'],'phase':'fit audit'}))
        phi=np.asarray(result.pop('query_phi'))
        surface_count=len(vertices)+len(triangles);rest_phi=phi[surface_count:surface_count+len(rest)]
        false_ids=[int(i) for i in np.flatnonzero(~fixed & (rest_phi<-.01)) if not inside_surface(rest[i],triangles)]
        probe_phi=phi[-len(query_motion)-len(probes):-len(query_motion)]
        sign_failures=int(((probe_phi*signs)<-.01).sum())
        surface_error=float(np.abs(phi[:surface_count]).max())
        row=dict(result,source_component=part['source_component'],bone=part['bone'],
            original_signed_volume_cm3=part['original_signed_volume_cm3'],
            collider_winding_reversed=part['collider_winding_reversed'],
            vertices=len(vertices),triangles=len(faces),surface_maximum_abs_phi_cm=surface_error,
            sign_failures=sign_failures,false_free_overlaps_gt001cm=false_ids,
            motion120_query_ids=query_ids.tolist(),motion120_phi_cm=phi[-len(query_motion):].tolist(),
            passed=not sign_failures and not false_ids and surface_error<.08)
        results.append(row);archive['phi_'+str(part['source_component'])]=phi
        store('bone-fields-audit-progress',dict(parts=results,finished=False))
    path=folder/'bone-fields-audit.npz';np.savez_compressed(path,**archive)
    faulthandler.cancel_dump_traceback_later();trace.close()
    return store('bone-fields-audit',dict(passed=all(r['passed'] for r in results),parts=results,
        source=source,archive=str(path),archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bone_source_archive_sha256=hashlib.sha256((folder/'bone-reference-surfaces.npz').read_bytes()).hexdigest(),
        builder_binary_sha256=plugin['sha256'],
        preparation='UE GeometryCore BVH nearest triangle and fast winding samples -> Chaos FLevelSet(Grid,Phi)',
        spacing_cm=SPACING_CM,geometry_accepted=False,fem_run=False,
        scope='Original bone triangles, native Chaos level-set construction and signed-distance fit. '
              'Collider-only winding correction; no source muscle/bone mesh edit or tissue result.'))


def attach(world,bone_component,solver_actor):
    from emil_process_colliders import build
    source,folder,scene,fields=sources()
    audit_record=json.loads((folder/'bone-fields-audit.json').read_text(encoding='utf-8'))
    plugin=json.loads((folder.parent/'native-plugin.json').read_text(encoding='utf-8'))
    if not audit_record['passed'] or audit_record['source']!=source or audit_record['spacing_cm']!=SPACING_CM:
        raise RuntimeError('Continuous bone fields require an accepted source/sign/fit audit first')
    if (audit_record['builder_binary_sha256']!=plugin['sha256'] or
        audit_record['bone_source_archive_sha256']!=hashlib.sha256((folder/'bone-reference-surfaces.npz').read_bytes()).hexdigest()):
        raise RuntimeError('The verified native field builder or source triangles changed')
    record=build('merged')
    actors=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    manager=actors.spawn_actor_from_class(unreal.EmilBoneFieldsActor,unreal.Vector())
    manager.tags=[unreal.Name('MyoNativeBoneCollisionManager')]
    component=manager.get_editor_property('deformable_collisions_component')
    rows=[]
    for part in fields:
        anchor=next(r for r in record['parts'] if r['source_component']==part['source_component'])
        actor=actors.spawn_actor_from_class(unreal.StaticMeshActor,unreal.Vector())
        actor.tags=[unreal.Name('MyoNativeBoneCollider')]
        mesh=actor.static_mesh_component;mesh.set_mobility(unreal.ComponentMobility.MOVABLE)
        mesh.set_static_mesh(unreal.load_asset(anchor['asset']));mesh.set_visibility(False)
        mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        actor.attach_to_component(bone_component,unreal.Name(part['bone']),unreal.AttachmentRule.KEEP_WORLD,
            unreal.AttachmentRule.KEEP_WORLD,unreal.AttachmentRule.KEEP_WORLD,False)
        local=unreal.MathLibrary.invert_transform(part['grid_to_source'])
        mesh.set_editor_property('relative_location',local.translation)
        mesh.set_editor_property('relative_rotation',local.rotation.rotator())
        mesh.set_editor_property('relative_scale3d',local.scale3d)
        if not component.configure_field(mesh,[unreal.Vector(*p.tolist()) for p in part['vertices']],
            part['faces'].ravel().tolist(),part['grid_to_source'],SPACING_CM):
            raise RuntimeError('Cannot serialize the explicit original bone field')
        rows.append(dict(anchor,convex_shapes=0,level_sets=1))
    manager.enable_simulation(solver_actor)
    return dict(parts=rows,source=source,audit=audit_record,runtime_inverse_reference_offsets=True,
        scope='Three original-bone native Chaos level sets; hidden mesh assets are transform anchors only')


def prepare(sliding=False):
    from emil_process_muscles import native_scene
    _,_,scene,_=sources()
    active=scene['active']
    if sliding:
        folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
        active=json.loads((folder/'footprint-sliding.json').read_text(encoding='utf-8'))
        if active['source_file']!=scene['active']['derived_file'] or source_file(active['flesh'].split('.')[0])!=active['derived_file']:
            raise RuntimeError('The normal-gap fascia control changed')
    return native_scene(active,suffix='FootprintBoneFieldsSliding' if sliding else 'FootprintBoneFields',states=scene['states'],
        contact=False,use_sor=True,bone_colliders='fields')
