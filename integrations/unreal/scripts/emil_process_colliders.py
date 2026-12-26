"""Kinematic bone collision proxies from unchanged original right-arm surfaces."""

import json
from pathlib import Path
import unreal

from emil_process_source_audit import source_file
from emil_process_right_bones import TARGET as BONES
from prepare_emil import copy_dynamic

ROOT='/Game/MyoArmRigProcess/BoneColliders'


def build(variant=''):
    if variant=='batched':return build_batched()
    if variant=='merged':return build_merged()
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    if variant not in ('','refined16','navigable'):raise ValueError('Unknown collision proxy revision')
    limit=126 if variant=='navigable' else (16 if variant else 4)
    asset_root=ROOT+('/Navigable' if variant=='navigable' else ('/Refined16' if variant else ''))
    manifest=project/('myo-rig-process/bone-colliders'+('-'+variant if variant else '')+'.json')
    source=source_file(BONES)
    if manifest.exists():
        record=json.loads(manifest.read_text(encoding='utf-8'))
        if record['source_file']!=source or any(source_file(r['asset'])!=r['file'] for r in record['parts']):
            raise RuntimeError('The verified bone collision checkpoint changed')
        return record
    raw=copy_dynamic(unreal.load_asset(BONES))
    protected=[];protection_source=None;prior=None
    if variant=='navigable':
        import numpy as np
        from scripts.analyze_emil_inversions import NativeCollection
        prior=build('refined16')
        folder=project/'myo-rig-process/muscles'
        fit=json.loads((folder/'bone-collision-fit-refined16.json').read_text(encoding='utf-8'))
        native=NativeCollection(fit['native_source']['path'])
        rest=native.read('Vertices','Vertex',1,3)
        protected=next(r['outside_particle_ids'] for r in fit['rows'] if r['source_component']==21)
        protection_source=fit['native_source']
    _,bone_info=unreal.GeometryScript_BoneWeights.get_all_bones_info(raw)
    names={b.index:str(b.name) for b in bone_info}
    _,parts=raw.split_mesh_by_components(unreal.DynamicMeshPool())
    rows=[]
    for index,part in enumerate(parts):
        part.compact_mesh();weights=set()
        for vertex in range(part.get_vertex_count()):
            _,values,valid=unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(part,vertex)
            if not valid:raise RuntimeError('A source bone collision component lost its weights')
            weights.update(names[v.bone_index] for v in values if v.weight>0)
        if not weights & {'humerus_r','ulna_r'}:continue
        if len(weights)!=1:raise RuntimeError('A bone surface is not rigid in this fixed-wrist stand: '+str(weights))
        if variant=='navigable' and index!=21:
            rows.append(next(r for r in prior['parts'] if r['source_component']==index))
            continue
        bone=next(iter(weights));path=asset_root+f'/SM_BoneComponent{index:02d}'
        asset=unreal.load_asset(path)
        if asset is None:
            asset,outcome=unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
                part,path,unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
            if asset is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
                raise RuntimeError('Cannot preserve bone collision source geometry')
            if variant=='navigable':
                simple=unreal.GeometryScript_Collision.compute_navigable_convex_decomposition(part,
                    unreal.NavigableConvexDecompositionOptions(min_radius=.1,tolerance=.02,
                        custom_navigable_positions=[unreal.Vector(*rest[i].tolist()) for i in protected]))
                unreal.GeometryScript_Collision.set_simple_collision_of_static_mesh(simple,asset,
                    unreal.GeometryScriptSetSimpleCollisionOptions(emit_transaction=False))
            else:
                options=unreal.GeometryScriptCollisionFromMeshOptions(
                    method=unreal.GeometryScriptCollisionGenerationMethod.CONVEX_HULLS,
                    auto_detect_spheres=False,auto_detect_boxes=False,auto_detect_capsules=False,
                    min_thickness=.01,simplify_hulls=False,max_convex_hulls_per_mesh=limit,
                    convex_decomposition_search_factor=1.0 if variant else .5,emit_transaction=False)
                unreal.GeometryScript_Collision.set_static_mesh_collision_from_mesh(part,asset,options)
            unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
        simple=unreal.GeometryScript_Collision.get_simple_collision_from_static_mesh(asset)
        count=unreal.GeometryScript_Collision.get_simple_collision_shape_count(simple)
        if count<1 or (variant!='navigable' and count>limit):
            raise RuntimeError(f'Unexpected native convex shape count: {count} (limit {limit})')
        rows.append({'source_component':index,'bone':bone,'asset':path,'file':source_file(path),
            'source_vertices':part.get_vertex_count(),'convex_shapes':count})
    if len(rows)!=3 or sum(r['bone']=='humerus_r' for r in rows)!=1:
        raise RuntimeError('Expected the original humerus and both forearm bone surfaces')
    if source_file(BONES)!=source:raise RuntimeError('Displayed source bones changed')
    record={'source':BONES,'source_file':source,'parts':rows,'max_convex_hulls_per_bone':None if variant=='navigable' else limit,
        'scope':'Hidden humerus/radius/ulna convex proxies; source display geometry and MuJoCo dynamics unchanged',
        'collision_accuracy_accepted':False}
    if variant=='navigable':record.update(protected_reference_particles=protected,
        protection_source=protection_source,navigable_humerus=dict(min_radius_cm=.1,tolerance_cm=.02),
        forearm_source='Unchanged refined16 collision meshes',native_component_hull_limit=126,
        native_component_limit_exceeded=[r['asset'] for r in rows if r['convex_shapes']>126])
    manifest.write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def build_batched():
    """Keep the fitted hulls, split only the native component's index range."""
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    manifest=project/'myo-rig-process/bone-colliders-batched.json'
    source=build('navigable')
    if manifest.exists():
        record=json.loads(manifest.read_text(encoding='utf-8'))
        if record['source_collision']!=source or any(source_file(r['asset'])!=r['file'] for r in record['parts']):
            raise RuntimeError('The batched collision checkpoint changed')
        return record
    original=next(r for r in source['parts'] if r['source_component']==21)
    simple=unreal.GeometryScript_Collision.get_simple_collision_from_static_mesh(unreal.load_asset(original['asset']))
    mesh=unreal.DynamicMesh()
    unreal.GeometryScript_Primitives.append_simple_collision_shapes(mesh,
        unreal.GeometryScriptPrimitiveOptions(),unreal.Transform(),simple,
        unreal.GeometryScriptSimpleCollisionTriangulationOptions())
    _,parts=mesh.split_mesh_by_components(unreal.DynamicMeshPool())
    if len(parts)!=original['convex_shapes']:raise RuntimeError('Navigable hull topology changed')
    rows=[]
    for batch,start in enumerate(range(0,len(parts),110)):
        path=ROOT+f'/Batched/SM_HumerusBatch{batch:02d}'
        asset=unreal.load_asset(path);selected=parts[start:start+110]
        if asset is None:
            combined=unreal.DynamicMesh();shapes=[]
            for part in selected:
                part.compact_mesh();combined.append_mesh(part,unreal.Transform())
                shape=unreal.GeometryScript_Collision.generate_collision_from_mesh(part,
                    unreal.GeometryScriptCollisionFromMeshOptions(
                        method=unreal.GeometryScriptCollisionGenerationMethod.CONVEX_HULLS,
                        auto_detect_spheres=False,auto_detect_boxes=False,auto_detect_capsules=False,
                        min_thickness=.00001,simplify_hulls=False,max_convex_hulls_per_mesh=1,emit_transaction=False))
                if unreal.GeometryScript_Collision.get_simple_collision_shape_count(shape)!=1:
                    raise RuntimeError('A navigable convex hull could not be preserved individually')
                shapes.append(shape)
            collision=unreal.GeometryScript_Collision.combine_simple_collision_array(shapes)
            asset,outcome=unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
                combined,path,unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
            if asset is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
                raise RuntimeError('Cannot create a bounded native collision batch')
            unreal.GeometryScript_Collision.set_simple_collision_of_static_mesh(collision,asset,
                unreal.GeometryScriptSetSimpleCollisionOptions(emit_transaction=False))
            unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
        count=unreal.GeometryScript_Collision.get_simple_collision_shape_count(
            unreal.GeometryScript_Collision.get_simple_collision_from_static_mesh(asset))
        if count!=len(selected) or count>126:raise RuntimeError('Collision batching lost hulls or exceeded the native index limit')
        rows.append(dict(source_component=21,bone='humerus_r',asset=path,file=source_file(path),
            convex_shapes=count,source_vertices=sum(p.get_vertex_count() for p in selected),
            source_hull_range=[start,start+len(selected)]))
    rows.extend(r for r in source['parts'] if r['source_component']!=21)
    record=dict(source=source['source'],source_file=source['source_file'],source_collision=source,parts=rows,
        native_component_hull_limit=126,scope='Same navigable bone hulls in <=110-shape batches; no tissue or displayed bone edits',
        collision_accuracy_accepted=False)
    manifest.write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def build_merged():
    """Compress fitted hulls while preserving sampled negative space."""
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    manifest=project/'myo-rig-process/bone-colliders-merged.json'
    source=build('navigable')
    if manifest.exists():
        record=json.loads(manifest.read_text(encoding='utf-8'))
        if record['source_collision']!=source or any(source_file(r['asset'])!=r['file'] for r in record['parts']):
            raise RuntimeError('The merged collision checkpoint changed')
        return record
    original=next(r for r in source['parts'] if r['source_component']==21)
    original_asset=unreal.load_asset(original['asset'])
    simple=unreal.GeometryScript_Collision.get_simple_collision_from_static_mesh(original_asset)
    options=unreal.GeometryScriptMergeSimpleCollisionOptions(max_shape_count=96,error_tolerance=0.,
        compute_negative_space=True,compute_negative_space_options=unreal.ComputeNegativeSpaceOptions(
            sample_method=unreal.NegativeSpaceSampleMethod.VOXEL_SEARCH,require_search_sample_coverage=True,
            only_connected_to_hull=False,max_voxels_per_dim=128,target_num_samples=0,
            min_sample_spacing=0.,negative_space_tolerance=.02,min_radius=.1))
    merged,changed=unreal.GeometryScript_Collision.merge_simple_collision_shapes(simple,options)
    count=unreal.GeometryScript_Collision.get_simple_collision_shape_count(merged)
    path=ROOT+'/Merged/SM_Humerus'
    if unreal.EditorAssetLibrary.does_asset_exist(path):raise RuntimeError('Inspect the unfinished merged collision checkpoint')
    mesh=copy_dynamic(original_asset)
    asset,outcome=unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
        mesh,path,unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
    if asset is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:raise RuntimeError('Cannot preserve the merged proxy source')
    unreal.GeometryScript_Collision.set_simple_collision_of_static_mesh(merged,asset,
        unreal.GeometryScriptSetSimpleCollisionOptions(emit_transaction=False))
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    rows=[dict(source_component=21,bone='humerus_r',asset=path,file=source_file(path),
        source_vertices=mesh.get_vertex_count(),convex_shapes=count)]
    rows.extend(r for r in source['parts'] if r['source_component']!=21)
    record=dict(source=source['source'],source_file=source['source_file'],source_collision=source,parts=rows,
        changed=changed,target_humerus_hulls=96,negative_space=dict(min_radius_cm=.1,tolerance_cm=.02),
        native_component_limit_exceeded=[r['asset'] for r in rows if r['convex_shapes']>126],
        scope='Native hull merging with protected negative space; requires independent rest-fit and motion checks',
        collision_accuracy_accepted=False)
    manifest.write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def attach(world,bone_component,solver_actor,variant=''):
    if variant=='fields':
        from emil_process_bone_fields import attach as attach_fields
        return attach_fields(world,bone_component,solver_actor)
    record=build(variant)
    if any(r['convex_shapes']>126 for r in record['parts']):
        raise RuntimeError('Split the collision hulls into <=126-shape components before native simulation')
    from emil_process_source_audit import reference
    rig={r['name']:r for r in reference(bone_component.get_skinned_asset())}
    actors=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    collision_actor=actors.spawn_actor_from_class(unreal.DeformableCollisionsActor,unreal.Vector())
    collision_actor.tags=[unreal.Name('MyoNativeBoneCollisionManager')]
    component=collision_actor.get_editor_property('deformable_collisions_component')
    for row in record['parts']:
        actor=actors.spawn_actor_from_class(unreal.StaticMeshActor,unreal.Vector())
        actor.tags=[unreal.Name('MyoNativeBoneCollider')]
        mesh=actor.static_mesh_component
        mesh.set_mobility(unreal.ComponentMobility.MOVABLE)
        mesh.set_static_mesh(unreal.load_asset(row['asset']))
        mesh.set_visibility(False)
        mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        actor.attach_to_component(bone_component,unreal.Name(row['bone']),unreal.AttachmentRule.KEEP_WORLD,
            unreal.AttachmentRule.KEEP_WORLD,unreal.AttachmentRule.KEEP_WORLD,False)
        # Mesh vertices already use the common source frame. Do not rely on
        # KeepWorld sampling an editor socket whose pose may not be evaluated:
        # explicitly serialize inverse(reference bone) as the socket offset.
        bone=rig[row['bone']]
        rest=unreal.Transform(location=unreal.Vector(*bone['global_position_cm']),
            rotation=unreal.Quat(*bone['global_rotation_xyzw']).rotator())
        local=unreal.MathLibrary.invert_transform(rest)
        mesh.set_editor_property('relative_location',local.translation)
        mesh.set_editor_property('relative_rotation',local.rotation.rotator())
        mesh.set_editor_property('relative_scale3d',local.scale3d)
        component.add_static_mesh_component(mesh)
    collision_actor.enable_simulation(solver_actor)
    return dict(record,runtime_inverse_reference_offsets=True)


def initialize_runtime_offsets(world,bone_component,rig,record):
    """Restore socket offsets after PIE construction, before the solver starts."""
    reference={r['name']:r for r in rig}
    parts={r['asset']:r for r in record['parts']}
    actors=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoNativeBoneCollider'))
    if len(actors)!=len(parts):raise RuntimeError('A runtime bone collider is missing during initialization')
    for actor in actors:
        mesh=actor.static_mesh_component;asset=mesh.get_editor_property('static_mesh')
        bone=reference[parts[asset.get_path_name().split('.')[0]]['bone']]
        rest=unreal.Transform(location=unreal.Vector(*bone['global_position_cm']),
            rotation=unreal.Quat(*bone['global_rotation_xyzw']).rotator())
        mesh.set_relative_transform(unreal.MathLibrary.invert_transform(rest),False,False)
    return runtime_frame_audit(world,bone_component,rig,record)


def runtime_frame_audit(world,bone_component,rig,record):
    """Check real evaluated socket/shape transforms; never change the pose."""
    reference={r['name']:r for r in rig}
    parts={r['asset']:r for r in record['parts']}
    actors=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoNativeBoneCollider'))
    if len(actors)!=len(parts):raise RuntimeError('A runtime bone collider is missing')
    rows=[]
    for actor in actors:
        mesh=actor.static_mesh_component;asset=mesh.get_editor_property('static_mesh')
        part=parts[asset.get_path_name().split('.')[0]];bone=reference[part['bone']]
        rest=unreal.Transform(location=unreal.Vector(*bone['global_position_cm']),
            rotation=unreal.Quat(*bone['global_rotation_xyzw']).rotator())
        socket=bone_component.get_socket_transform(unreal.Name(part['bone']),unreal.RelativeTransformSpace.RTS_WORLD)
        actual=mesh.get_world_transform();error=0.
        for point in (unreal.Vector(),unreal.Vector(10,0,0),unreal.Vector(0,10,0),unreal.Vector(0,0,10)):
            expected=unreal.MathLibrary.transform_location(socket,unreal.MathLibrary.inverse_transform_location(rest,point))
            error=max(error,expected.distance(unreal.MathLibrary.transform_location(actual,point)))
        rows.append(dict(asset=part['asset'],bone=part['bone'],max_error_cm=error))
    return dict(passed=all(r['max_error_cm']<.002 for r in rows),parts=rows,
        scope='Actual running-world collision component transforms compared with evaluated source-bone delta')


def validate(world,bone_component,clip,rows,record):
    """Validate saved offsets; editor animation sampling is not a motion test."""
    from emil_process_source_audit import reference
    rig={r['name']:r for r in reference(bone_component.get_skinned_asset())}
    parts={r['asset']:r for r in record['parts']}
    actors=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoNativeBoneCollider'))
    if len(actors)!=len(parts):raise RuntimeError('A bone collider actor is missing')
    checks=[]
    for actor in actors:
        component=actor.static_mesh_component
        asset=component.get_editor_property('static_mesh')
        part=parts[asset.get_path_name().split('.')[0]];bone=rig[part['bone']]
        rest=unreal.Transform(location=unreal.Vector(*bone['global_position_cm']),
            rotation=unreal.Quat(*bone['global_rotation_xyzw']).rotator())
        expected=unreal.MathLibrary.invert_transform(rest)
        actual=component.get_relative_transform();error=0.
        for point in (unreal.Vector(),unreal.Vector(10,0,0),unreal.Vector(0,10,0),unreal.Vector(0,0,10)):
            error=max(error,unreal.MathLibrary.transform_location(expected,point).distance(
                unreal.MathLibrary.transform_location(actual,point)))
        checks.append(dict(asset=part['asset'],bone=part['bone'],offset_error_cm=error))
    if any(c['offset_error_cm']>.002 for c in checks):
        raise RuntimeError('Saved source-frame collider offsets are incorrect: '+str(checks))
    return dict(passed=True,fem_run=False,parts=checks,convex_shapes=sum(r['convex_shapes'] for r in record['parts']),
        scope='Saved inverse-reference socket offsets only; evaluated motion must pass the separate native running-world preflight')


def native_probe():
    """One tiny deliberate overlap proves actual solver collision response."""
    import numpy as np
    from emil_process_bone_footprints import prepare
    from emil_process_muscles import native_scene, store
    from scripts.analyze_emil_inversions import NativeCollection
    baseline=prepare();info=baseline['active']
    native=NativeCollection(info['derived_file']['path'])
    rest=native.read('Vertices','Vertex',1,3)
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    faces=native.read('Faces','Indices',2,3,'<i4')
    counts=[g['VertexCount'] for g in info['native_audit']['geometries']]
    group=np.searchsorted(np.cumsum(counts),np.arange(len(rest)),side='right')
    candidates=np.unique(faces[(group[faces]==24).all(1)])
    candidates=candidates[~fixed[candidates]]
    centre=rest[group==24].mean(0)
    selected=int(candidates[np.linalg.norm(rest[candidates]-centre,axis=1).argmin()])
    scene=native_scene(info,suffix='ColliderProbe',states=baseline['states'][:1],
        contact=False,use_sor=True,bone_colliders=False)
    world=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    actors=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    solver=unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0]
    manager=actors.spawn_actor_from_class(unreal.DeformableCollisionsActor,unreal.Vector())
    sphere=actors.spawn_actor_from_class(unreal.StaticMeshActor,unreal.Vector(*rest[selected].tolist()))
    sphere.static_mesh_component.set_static_mesh(unreal.load_asset('/Engine/BasicShapes/Sphere'))
    sphere.static_mesh_component.set_visibility(False)
    sphere.static_mesh_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    sphere.set_actor_scale3d(unreal.Vector(.002,.002,.002))
    manager.get_editor_property('deformable_collisions_component').add_static_mesh_component(sphere.static_mesh_component)
    manager.enable_simulation(solver)
    scene['collision_probe']=dict(particle=selected,position_cm=rest[selected].tolist(),radius_cm=.1,
        scope='Deliberate diagnostic sphere overlap at one free boundary particle; never a production obstacle')
    unreal.EditorLoadingAndSavingUtils.save_map(world,scene['level'])
    store('sceneColliderProbe',scene)
    return scene


def export_shapes(variant=''):
    """Export the actual saved simple hulls, not the displayed bone surfaces."""
    import numpy as np
    from emil_process_muscles import store
    from emil_tutorial_ml import _NativeTrainingAPI
    api=_NativeTrainingAPI()
    record=build(variant);points=[];faces=[];rows=[];face_shape=[];transforms=[]
    for bone in record['parts']:
        asset=unreal.load_asset(bone['asset'])
        transforms.append({'asset':bone['asset'],'hull_transforms':[
            api.property_text(asset,f'BodySetup.AggGeom.ConvexElems[{i}].Transform')
            for i in range(bone['convex_shapes'])]})
        simple=unreal.GeometryScript_Collision.get_simple_collision_from_static_mesh(asset)
        mesh=unreal.DynamicMesh()
        unreal.GeometryScript_Primitives.append_simple_collision_shapes(mesh,
            unreal.GeometryScriptPrimitiveOptions(),unreal.Transform(),simple,
            unreal.GeometryScriptSimpleCollisionTriangulationOptions())
        _,parts=mesh.split_mesh_by_components(unreal.DynamicMeshPool())
        if len(parts)!=bone['convex_shapes']:
            raise RuntimeError('The saved collision hull components differ from the source checkpoint')
        for part in parts:
            part.compact_mesh();_,positions,gaps=part.get_all_vertex_positions(False)
            _,triangles,face_gaps=part.get_all_triangle_indices(False)
            if gaps or face_gaps:raise RuntimeError('Unexpected collision mesh index gaps')
            start=len(points);shape=len(rows)
            cloud=[p.to_tuple() for p in positions.convert_vector_list_to_array()]
            points.extend(cloud)
            faces.extend([[start+i for i in t.to_tuple()] for t in triangles.convert_triangle_list_to_array()])
            face_shape.extend([shape]*part.get_triangle_count())
            rows.append(dict(shape=shape,source_component=bone['source_component'],bone=bone['bone'],
                vertices=part.get_vertex_count(),triangles=part.get_triangle_count()))
        if source_file(bone['asset'])!=bone['file']:raise RuntimeError('Collision export modified a saved hull asset')
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    key='bone-collision-shapes'+('-'+variant if variant else '')
    archive=project/('myo-rig-process/muscles/'+key+'.npz')
    np.savez_compressed(archive,points=np.array(points),faces=np.array(faces),face_shape=np.array(face_shape))
    return store(key,dict(source=record,archive=str(archive),shapes=rows,element_transforms=transforms,
        scope='Actual saved simple collision hull meshes in the source reference frame; no changes or FEM'))
