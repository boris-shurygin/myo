"""Frozen, fingerprinted authoring checkpoints for the new right-arm process."""

import json
import math
import os
from pathlib import Path
import sys
import traceback

import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'.cache/unreal/python311'))
import numpy as np
from emil_process_source_audit import source_file
from emil_process_right_bones import verify_reference, TARGET as BONES
from emil_flesh import Graph
from prepare_emil import copy_dynamic

ROOT='/Game/MyoArmRigProcess/Muscles'
SOURCE='/Game/ExampleContent/5_5_ChaosFlesh/Characters/Emil/Meshes/SKM_Emil_upperBodyMuscles'
TARGET=ROOT+'/SK_RightMuscleSurfaces'
# Whole components audited in the original, fingerprinted tutorial source.
# 90/91 are isolated triangles, not volumes. Do not repair them by inventing caps.
COMPONENTS=(16,17,18,*range(69,74),*range(77,101))
OMITTED=(90,91)
ACTIVE={95:('Biceps','clavicle_r'),96:('Brachialis','humerus_r'),
    98:('TricepsLateral','humerus_r'),99:('TricepsLong','clavicle_r'),100:('TricepsMedial','humerus_r')}
CURVES=tuple(label+'Activation' for label,_ in ACTIVE.values())


def store(name,record):
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    directory=project/'myo-rig-process/muscles'
    directory.mkdir(parents=True,exist_ok=True)
    (directory/(name+'.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def source():
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    manifest=project/'myo-rig-process/muscles/source.json'
    original=unreal.load_asset(SOURCE)
    fingerprint=source_file(SOURCE)
    if unreal.EditorAssetLibrary.does_asset_exist(TARGET):
        record=json.loads(manifest.read_text(encoding='utf-8'))
        if record['source_file']!=fingerprint or record['derived_file']!=source_file(TARGET):
            raise RuntimeError('Source muscle checkpoint changed')
        verify_reference(original,unreal.load_asset(TARGET))
        return record
    raw=copy_dynamic(original)
    _,bone_info=unreal.GeometryScript_BoneWeights.get_all_bones_info(raw)
    names={row.index:str(row.name) for row in bone_info}
    _,parts=raw.split_mesh_by_components(unreal.DynamicMeshPool())
    combined=unreal.DynamicMesh()
    unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,combined)
    combined.mesh_create_bone_weights()
    rows=[]
    for index in COMPONENTS:
        part=parts[index]
        part.compact_mesh()
        if index in OMITTED:
            if part.get_vertex_count()!=3 or part.get_triangle_count()!=1:
                raise RuntimeError('Previously inspected nonvolumetric fragment changed')
            continue
        _,positions,_=part.get_all_vertex_positions(False)
        points=[v.to_tuple() for v in positions.convert_vector_list_to_array()]
        weights=set()
        for vertex in range(part.get_vertex_count()):
            _,values,valid=unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(part,vertex)
            if not valid:raise RuntimeError('Missing original muscle skin weights')
            weights.update(names[v.bone_index] for v in values if v.weight>0)
        if any(name.endswith('_l') or '_l_' in name for name in weights):
            raise RuntimeError('The selected muscle contains left-arm weights')
        rows.append({'source_component':index,'vertices':len(points),'triangles':part.get_triangle_count(),
            'min_cm':[min(p[k] for p in points) for k in range(3)],
            'max_cm':[max(p[k] for p in points) for k in range(3)],
            'influencing_bones':sorted(weights)})
        unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,part)
        combined.append_mesh(part,unreal.Transform())
    combined.compact_mesh()
    derived,outcome=unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
        combined,original.skeleton,TARGET,unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
            enable_recompute_normals=False,enable_recompute_tangents=False,
            materials={'Surface':original.materials[0].material_interface},use_mesh_bone_proportions=True))
    if derived is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError('Cannot preserve original muscle surfaces')
    error=verify_reference(original,derived)
    unreal.EditorAssetLibrary.save_loaded_asset(derived,only_if_is_dirty=False)
    if source_file(SOURCE)!=fingerprint:raise RuntimeError('Original muscle input changed')
    return store('source',{'source':SOURCE,'source_file':fingerprint,'derived':TARGET,
        'derived_file':source_file(TARGET),'components':rows,'omitted_nonvolumetric_components':list(OMITTED),
        'vertices':combined.get_vertex_count(),'triangles':combined.get_triangle_count(),
        'max_reference_translation_error_cm':error,'weights_recomputed':False,'geometry_edits':False,
        'selection_scope':'Inspected complete tutorial components; side checked against original skin influences',
        'solver_accepted':False,'activation_accepted':False})


def volume():
    inputs=source()
    path=ROOT+'/Flesh_RestVolumes'
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    manifest=project/'myo-rig-process/muscles/volume.json'
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        record=json.loads(manifest.read_text(encoding='utf-8'))
        if record['derived_file']!=source_file(path) or record['source_file']!=inputs['derived_file']:
            raise RuntimeError('Frozen tetrahedral checkpoint changed')
        return record
    graph=Graph(ROOT,'RestVolumes')
    bones=graph.node('FSkeletalMeshToCollectionDataflowNode','OriginalReferenceTransforms',
        SkeletalMesh=BONES,bImportTransformOnly='True')
    muscles=graph.node('FSkeletalMeshToCollectionDataflowNode','OriginalMuscleSurfaces',SkeletalMesh=TARGET)
    tet=graph.node('FCreateTetrahedronDataflowNode','TutorialTetWild',Method='TetWild')
    graph.wire(bones,tet)
    graph.wire(muscles,tet,input='SourceCollection')
    asset=graph.save('RestVolumes',tet)
    from emil_tutorial_diagnostics import audit
    topology=audit(asset.get_path_name(),ROOT,'RestVolumes',details=True)
    return store('volume',{'flesh':asset.get_path_name(),'derived_file':source_file(path),
        'source':TARGET,'source_file':inputs['derived_file'],'native_audit':topology,
        'tetwild_parameters':'Installed native node defaults, Method=TetWild; no coarsening/iteration overrides',
        'solver_accepted':False,'production_cache_allowed':False,'ml_training_allowed':False})


def attachments():
    from scripts.analyze_emil_inversions import NativeCollection
    from emil_process_source_audit import reference
    from emil_bench_rig import build_tracks
    from scripts.emil_attachment_plan import hard_pin_sweep, source_guided_frontier
    from emil_tutorial_painted_attachments import bone_driver
    info=volume()
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    checkpoint=project/'myo-rig-process/muscles/attachments.json'
    if checkpoint.exists():
        record=json.loads(checkpoint.read_text(encoding='utf-8'))
        if record['source_file']!=info['derived_file'] or record['derived_file']!=source_file(record['flesh'].split('.')[0]):
            raise RuntimeError('The verified attachment checkpoint changed')
        return record
    original=unreal.load_asset(info['flesh'])
    bones=unreal.load_asset(BONES)
    rig_reference=reference(bones)
    names=[b['name'] for b in rig_reference]
    _,mapping=build_tracks(rig_reference,[0.])
    graph=Graph(ROOT,'AutomaticBoneBinding')
    seed=graph.node('FGetFleshAssetDataflowNode','FrozenVolumes',FleshAsset=info['flesh'])
    material=graph.node('FSetFleshDefaultPropertiesNode','TutorialMuscleMaterial',Density=1000,VertexStiffness=100000)
    graph.wire(seed,material,'Output')
    attach=graph.node('FSetFleshBonePositionTargetBindingDataflowNode_v2','TutorialSearch',
        SkeletalMeshIn=BONES,SearchRadius=.8,SkeletalBindingMode='Dataflow_SkeletalBinding_Kinematic')
    graph.wire(material,attach)
    automatic=graph.save('AutomaticBoneBinding',attach)
    auto=NativeCollection(source_file(automatic.get_path_name().split('.')[0])['path'])
    rest=auto.read('Vertices','Vertex',1,3)
    fixed=auto.read('Vertices','KinematicWeight',9).ravel()==1.
    bb=auto.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    ww=auto.read('Vertices','BoneWeights',38,nested=True)
    # A hard attachment can follow one rigid bone, not an incompatible blended
    # skin transform. Preserve automatically found pure pins; release the rest.
    release=np.array([i for i in np.flatnonzero(fixed)
        if sum(float(w)>.0001 for w in ww[i])!=1],dtype=int)
    cells=auto.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    frontier,_,_=source_guided_frontier(cells,fixed,bb,ww,rig_reference)
    release=np.union1d(release,frontier)
    selected=[i for i in COMPONENTS if i not in OMITTED]
    counts=[g['VertexCount'] for g in info['native_audit']['geometries']]
    if len(counts)!=len(selected):raise RuntimeError('A source muscle was lost during tetrahedralization')
    ends=np.cumsum(counts);starts=np.r_[0,ends[:-1]]
    origin=np.array(next(b['global_position_cm'] for b in rig_reference if b['name']=='humerus_r'))
    elbow=np.array(mapping['hinge_position_cm'])
    axis=elbow-origin;axis/=np.linalg.norm(axis)
    regions=[]
    freed=set(release.tolist())
    for component,(label,bone) in ACTIVE.items():
        group=selected.index(component);indices=np.arange(starts[group],ends[group])
        cloud=rest[indices];projection=cloud@axis
        lo,hi=float(projection.min()),float(projection.max())
        if label=='Biceps':
            # Retain the previously reviewed source-surface brush footprint,
            # evaluated on this newly generated topology, not old tet IDs.
            brushes=(([-16.5,1.6,138.5],[4.5,3.5,3.5]),([-39.8,.3,113.],[2.2,1.8,2.8]))
            caps=[indices[(((cloud-center)/radius)**2).sum(axis=1)<=1.] for center,radius in brushes]
        else:
            caps=[indices[projection<=lo+.12*(hi-lo)],indices[projection>=hi-.12*(hi-lo)]]
        if any(len(c)==0 for c in caps) or np.intersect1d(*caps).size:
            raise RuntimeError('Empty/overlapping attachment footprints: '+label)
        freed.update(indices.tolist())
        for cap,ids,target in zip(('Origin','Insertion'),caps,(bone,'ulna_r')):
            regions.append({'muscle':label,'source_component':component,'geometry':group,'cap':cap,
                'bone':target,'indices':ids.tolist(),'authoring':('Explicit reviewed source brush' if label=='Biceps' else 'Proximal/distal 12 percent along humeral axis; requires rendered review')})
    graph=Graph(ROOT,'ExplicitAttachmentsV2')
    seed=graph.node('FGetFleshAssetDataflowNode','AutomaticPurePins',FleshAsset=automatic.get_path_name())
    delta=np.zeros(len(rest));delta[list(freed)]=-fixed[list(freed)].astype(float)
    free=graph.node('FDataflowCollectionAddScalarVertexPropertyNode','FreeActiveBelliesAndMixedPins',
        Name='KinematicWeight',TargetGroup='(Name="Vertices")',OverrideType='AddDifference',
        VertexWeights='('+','.join(map(str,delta.tolist()))+')')
    graph.wire(seed,free,'Output');last=free
    drivers={name:bone_driver(ROOT+'/AttachmentDrivers',bones,name,names.index(name))
        for name in sorted({r['bone'] for r in regions})}
    expected=fixed.copy();expected[list(freed)]=False
    for region in regions:
        label=region['muscle']+region['cap']
        select=graph.node('FCollectionVertexSelectionCustomDataflowNode',label+'Region',
            VertexIndicies=' '.join(map(str,region['indices'])))
        graph.wire(last,select)
        bind=graph.node('FSetFleshBonePositionTargetBindingDataflowNode_v2',label+'Bone',
            SkeletalMeshIn=drivers[region['bone']].get_path_name(),SearchRadius=12.,
            SkeletalBindingMode='Dataflow_SkeletalBinding_Kinematic')
        graph.wire(last,bind);graph.wire(select,bind,'VertexSelection','VertexSelection');last=bind
        expected[region['indices']]=True
    # Tutorial fascia coupling, kept separate from anatomical bone attachments.
    springs=graph.node('FSetVertexTrianglePositionTargetBindingDataflowNode','InterMuscleSprings',
        PositionTargetStiffness=10,SearchRadius=1)
    graph.wire(last,springs)
    asset=graph.save('ExplicitAttachmentsV2',springs)
    asset.set_editor_property('skeletal_mesh',bones)
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    frozen=source_file(asset.get_path_name().split('.')[0])
    current=NativeCollection(frozen['path'])
    actual=current.read('Vertices','KinematicWeight',9).ravel()==1.
    if not np.array_equal(expected,actual):raise RuntimeError('Native attachments did not retain every selected footprint')
    cb=current.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    cw=current.read('Vertices','BoneWeights',38,nested=True)
    for row in regions:
        if any(list(cb[i])!=[names.index(row['bone'])] or not np.allclose(cw[i],[1.]) for i in row['indices']):
            raise RuntimeError('Wrong native attachment bone: '+row['muscle']+row['cap'])
    sweep=hard_pin_sweep(current,{'reference':rig_reference,'mapping':mapping})
    store('hard-pin-preflight',sweep)
    if not sweep['passed']:raise RuntimeError('Hard attachments prescribe inverted cells; inspect preflight')
    return store('attachments',{'flesh':asset.get_path_name(),'derived_file':frozen,'source_file':info['derived_file'],
        'regions':regions,'released_mixed_auto_pins':len(release),'hard_pins':int(actual.sum()),
        'released_transition_scope':'Automatic pins touching a cell constrained to both rigid elbow groups become free tissue; no extra springs or markers',
        'rig':{'reference':rig_reference,'mapping':mapping},'hard_pin_preflight':sweep,
        'solver_accepted':False,'production_cache_allowed':False,'ml_training_allowed':False})


def active():
    info=attachments()
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    checkpoint=project/'myo-rig-process/muscles/active.json'
    if checkpoint.exists():
        record=json.loads(checkpoint.read_text(encoding='utf-8'))
        if record['source_file']!=info['derived_file'] or record['derived_file']!=source_file(record['flesh'].split('.')[0]):
            raise RuntimeError('The verified activation checkpoint changed')
        verify_activation_coverage(record)
        return record
    # Native TransformSource keys include the mesh basename, so preserve it.
    driver_path=ROOT+'/Driver/'+BONES.rsplit('/',1)[1]
    driver=unreal.load_asset(driver_path)
    if driver is None:
        driver=unreal.EditorAssetLibrary.duplicate_asset(BONES,driver_path)
        import emil_tutorial_interactive_assets as helper
        previous=helper.CURVES
        try:
            helper.CURVES=CURVES
            helper.metadata(driver)
        finally:helper.CURVES=previous
        unreal.EditorAssetLibrary.save_loaded_asset(driver,only_if_is_dirty=False)
    graph=Graph(ROOT,'ActiveMuscles')
    seed=graph.node('FGetFleshAssetDataflowNode','VerifiedAttachmentVolumes',FleshAsset=info['flesh'])
    selections={}
    for cap in ('Origin','Insertion'):
        indices=[i for r in info['regions'] if r['cap']==cap for i in r['indices']]
        choose=graph.node('FCollectionVertexSelectionCustomDataflowNode','Painted'+cap,
            VertexIndicies=' '.join(map(str,indices)))
        graph.wire(seed,choose,'Output')
        convert=graph.node('FSelectionToVertexListDataflowNode',cap+'Indices')
        graph.wire(choose,convert,'VertexSelection','VertexSelection')
        selections[cap]=convert
    field=graph.node('FComputeFiberFieldNode','NativeFiberField',MaxIterations=500)
    activation=graph.node('FComputeMuscleActivationDataNode_v2','FiveIndependentMuscles')
    graph.wire(seed,field,'Output');graph.wire(field,activation)
    for cap,node in selections.items():
        graph.wire(node,field,'VertexList',cap+'Indices')
        graph.wire(node,activation,'VertexList',cap+'IndicesIn')
    parameters=graph.node('FSetMuscleActivationParameterNode','NativeDefaultContraction')
    graph.wire(activation,parameters)
    volume_info=volume()
    rows=[]
    for component,(label,_) in ACTIVE.items():
        geometry=next(r['geometry'] for r in info['regions'] if r['source_component']==component)
        muscle=volume_info['native_audit']['geometries'][geometry]['name']
        rows.append((label+'Activation',muscle))
    read=graph.node('FReadSkeletalMeshCurvesDataflowNode','ExplicitPhysicalChannels',SkeletalMesh=driver_path,
        CurveMuscleNameArray='('+','.join('(CurveName="'+curve+'",MuscleName="'+muscle+'")' for curve,muscle in rows)+')')
    graph.wire(parameters,read)
    asset=graph.save('ActiveMuscles',read)
    asset.set_editor_property('skeletal_mesh',driver)
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    from emil_tutorial_diagnostics import audit
    topology=audit(asset.get_path_name(),ROOT,'ActiveMuscles',details=True)
    if topology['counts']['MuscleActivation']!=5:
        raise RuntimeError('Native activation field did not define all five muscles')
    from scripts.analyze_emil_inversions import NativeCollection
    before=NativeCollection(info['derived_file']['path'])
    after=NativeCollection(source_file(asset.get_path_name().split('.')[0])['path'])
    for group,name,kind,columns,dtype in (('Vertices','Vertex',1,3,'<f4'),('Tetrahedral','Tetrahedron',33,4,'<i4'),
        ('Vertices','KinematicWeight',9,1,'<f4'),('Vertices','Mass',9,1,'<f4'),('Vertices','Stiffness',9,1,'<f4')):
        if not np.array_equal(before.read(group,name,kind,columns,dtype),after.read(group,name,kind,columns,dtype)):
            raise RuntimeError('Adding activation changed physical arrays: '+name)
    result={'flesh':asset.get_path_name(),'derived_file':source_file(asset.get_path_name().split('.')[0]),
        'source_file':info['derived_file'],'driver':driver_path,'driver_file':source_file(driver_path),
        'curves':CURVES,'curve_muscles':rows,'native_audit':topology,'rig':info['rig'],
        'solver_accepted':False,'production_cache_allowed':False,'ml_training_allowed':False}
    verify_activation_coverage(result)
    return store('active',result)


def verify_activation_coverage(info):
    from scripts.analyze_emil_inversions import NativeCollection
    native=NativeCollection(info['derived_file']['path'])
    cells=native.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    geometries=native.read('MuscleActivation','GeometryGroupIndex',5,dtype='<i4').ravel()
    elements=native.read('MuscleActivation','MuscleActivationElement',37,dtype='<i4',nested=True,max_nested_count=len(cells))
    counts=[g['TetrahedronCount'] for g in info['native_audit']['geometries']]
    ends=np.cumsum(counts);starts=np.r_[0,ends[:-1]]
    expected={next(r['geometry'] for r in attachments()['regions'] if r['source_component']==component) for component in ACTIVE}
    if set(geometries)!=expected:raise RuntimeError('The active geometry IDs differ from the authored muscle map')
    rows=[]
    for group,indices in zip(geometries,elements):
        if not np.array_equal(np.sort(indices),np.arange(starts[group],ends[group])):
            raise RuntimeError('Only part of an intended muscle received native contraction data')
        rows.append({'geometry':int(group),'contractile_tets':len(indices),'complete':True})
    return store('activation-coverage',{'native_file':info['derived_file'],'rows':rows,'all_complete':True})


def native_scene(info=None, *, suffix='', states=None, contact=False, contact_radius=.2,
        contact_stiffness=500.,use_sor=None,bone_colliders=False,early_inversion_stop=True,minimum_volume_j=None,
        surface_contact_cm=None,ramp_angle_deg=2.,surface_contact_gia=False,
        minimum_volume_passes=1,surface_contact_relaxation=1.,surface_contact_passes=1,
        surface_contact_stable_order=False,closed_solid_contact=False,solver_iterations=100):
    if not 1<=minimum_volume_passes<=64 or not 1<=surface_contact_passes<=64 or not 0<surface_contact_relaxation<=1:
        raise ValueError('Invalid bounded native projection/contact settings')
    if not 1<=solver_iterations<=100 or (closed_solid_contact and surface_contact_cm is None):
        raise ValueError('Invalid solver batch or missing closed-solid contact surface')
    from emil_bench_rig import build_tracks
    info=active() if info is None else info
    reference=info['rig']['reference']
    rest_angle=math.degrees(info['rig']['mapping']['rest_flexion_rad'])
    rows=[{'angle_deg':q,'activations':list(a)} for q,a in (
        (rest_angle,(0,0,0,0,0)),(75.,(0,0,0,0,0)),(120.,(0,0,0,0,0)),
        (142.4,(0,0,0,0,0)),(160.,(0,0,0,0,0)),(160.,(1,0,0,0,0)),
        (160.,(0,0,0,0,0)),(75.,(0,0,0,0,0)),(75.,(1,1,1,1,1)),(75.,(0,0,0,0,0)))]
    if states is not None:rows=states
    path=ROOT+'/A_NativeMuscleProbe'+suffix
    clip=unreal.load_asset(path)
    driver=unreal.load_asset(info['driver'])
    if clip is None:
        factory=unreal.AnimSequenceFactory();factory.set_editor_property('target_skeleton',driver.skeleton)
        clip=unreal.AssetToolsHelpers.get_asset_tools().create_asset(path.rsplit('/',1)[1],ROOT,unreal.AnimSequence,factory)
    records=rows+[rows[-1]]
    tracks,_=build_tracks(reference,[math.radians(r['angle_deg']) for r in records])
    controller=clip.get_editor_property('controller')
    controller.open_bracket('Owned native muscle validation poses and independent activations',False)
    try:
        controller.set_frame_rate(unreal.FrameRate(60,1),False)
        controller.set_frame_rate(unreal.FrameRate(30,1),False)
        controller.set_number_of_frames(unreal.FrameNumber(len(rows)),False)
        for name,track in tracks.items():
            controller.add_bone_curve(name,False)
            if not controller.set_bone_track_keys(name,[unreal.Vector(*track['position_cm'])]*len(records),
                [unreal.Quat(*q) for q in track['rotations_xyzw']],[unreal.Vector(*track['scale'])]*len(records),False):
                raise RuntimeError('Cannot author native probe bone track')
        for column,name in enumerate(CURVES):
            identifier=unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
                unreal.AnimationCurveIdentifier(),name,unreal.RawCurveTrackTypes.RCT_FLOAT)
            controller.add_curve(identifier,0,False)
            if not controller.set_curve_keys(identifier,[unreal.RichCurveKey(time=i/30.,value=row['activations'][column],
                interp_mode=unreal.RichCurveInterpMode.RCIM_LINEAR) for i,row in enumerate(records)],False):
                raise RuntimeError('Cannot author native probe activation')
    finally:controller.close_bracket(False)
    # Reuse the verified native codec APIs, with paths redirected to this project.
    import emil_tutorial_standalone as standalone
    old_root,old_package=standalone.ROOT,standalone.package_file
    standalone.ROOT=ROOT
    def package_file(p,extension='.uasset'):
        return Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))/(p.removeprefix('/Game/')+extension)
    standalone.package_file=package_file
    import emil_tutorial_interactive_dataset as dataset
    previous=dataset.ROOT,dataset.ANIMATION,dataset.BENCH_ANIMATION
    try:
        clip.set_editor_property('bone_compression_settings',standalone._lossless_bone_settings())
        dataset.ROOT,dataset.ANIMATION,dataset.BENCH_ANIMATION=ROOT,path,ROOT+'/A_UnusedBenchmark'
        clip.set_editor_property('curve_compression_settings',dataset._uniform_curve_settings())
        dataset._finish_interactive_compression(clip)
    finally:
        standalone.ROOT,standalone.package_file=old_root,old_package
        dataset.ROOT,dataset.ANIMATION,dataset.BENCH_ANIMATION=previous
    unreal.EditorAssetLibrary.save_loaded_asset(clip,only_if_is_dirty=False)
    # A native Blueprint component serializes reliably into both editor/SIE worlds.
    blueprint_path=ROOT+'/BP_NativeArm'
    blueprint=unreal.load_asset(blueprint_path)
    if blueprint is None:
        factory=unreal.BlueprintFactory();factory.set_editor_property('parent_class',unreal.FleshActor)
        blueprint=unreal.AssetToolsHelpers.get_asset_tools().create_asset('BP_NativeArm',ROOT,unreal.Blueprint,factory)
        sub=unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        handle,reason=sub.add_new_subobject(unreal.AddNewSubobjectParams(
            parent_handle=sub.k2_gather_subobject_data_for_blueprint(blueprint)[0],
            new_class=unreal.SkeletalMeshComponent,blueprint_context=blueprint))
        if not sub.rename_subobject(handle,'Bones'):raise RuntimeError('Cannot name native bone component')
        component=unreal.SubobjectDataBlueprintFunctionLibrary.get_object(unreal.SubobjectDataBlueprintFunctionLibrary.get_data(handle))
        component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        component.set_editor_property('visibility_based_anim_tick_option',unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        unreal.BlueprintEditorLibrary.compile_blueprint(blueprint)
        unreal.EditorAssetLibrary.save_loaded_asset(blueprint,only_if_is_dirty=False)
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    world=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    actors=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    arm=actors.spawn_actor_from_class(blueprint.generated_class(),unreal.Vector())
    arm.tags=[unreal.Name('MyoNativeMuscleProbe')]
    mesh=next(c for c in arm.get_components_by_class(unreal.SkeletalMeshComponent) if c.get_name()=='Bones')
    mesh.set_skeletal_mesh_asset(driver)
    mesh.override_animation_data(clip,False,False,0.,1.)
    mesh.call_method('SetMeshDeformer',(None,))
    body=arm.get_editor_property('flesh_component');body.set_rest_collection(unreal.load_asset(info['flesh']))
    solver_actor=actors.spawn_actor_from_class(unreal.DeformableSolverActor,unreal.Vector())
    from emil_tutorial import solver as tutorial_solver
    solver=tutorial_solver(solver_actor,'curves')
    timing=solver.get_editor_property('solver_timing');timing.set_editor_property('NumSolverIterations',solver_iterations)
    if minimum_volume_j is not None or surface_contact_cm is not None:timing.set_editor_property('bDoThreadedAdvance',False)
    solver.set_editor_property('solver_timing',timing)
    constraints=solver.get_editor_property('solver_constraints');gs=constraints.get_editor_property('gauss_seidel_constraints')
    gs.set_editor_property('use_gs_neohookean',True);constraints.set_editor_property('gauss_seidel_constraints',gs)
    if use_sor is not None:
        gs.set_editor_property('use_sor',use_sor)
        constraints.set_editor_property('gauss_seidel_constraints',gs)
    solver.set_editor_property('solver_constraints',constraints)
    if contact:
        constraints=solver.get_editor_property('solver_constraints');gs=constraints.get_editor_property('gauss_seidel_constraints')
        collision=gs.get_editor_property('spring_collision')
        collision.set_editor_property('do_spring_collision',True)
        collision.set_editor_property('collision_search_radius',contact_radius)
        collision.set_editor_property('spring_collision_stiffness',contact_stiffness)
        inside=collision.get_editor_property('InComponentSpringCollision')
        inside.set_editor_property('do_in_component_spring_collision',True)
        inside.set_editor_property('NRingExcluded',3)
        collision.set_editor_property('InComponentSpringCollision',inside)
        gs.set_editor_property('spring_collision',collision)
        constraints.set_editor_property('gauss_seidel_constraints',gs);solver.set_editor_property('solver_constraints',constraints)
    solver.set_editor_property('auto_activate',False)
    from emil_tutorial_ml import _NativeTrainingAPI
    if not _NativeTrainingAPI().import_property(solver,'PrimaryComponentTick.bStartWithTickEnabled','False'):
        raise RuntimeError('Cannot disable solver before exact reference initialization')
    body.enable_simulation_from_actor(solver_actor)
    collider_info=None
    if bone_colliders:
        from emil_process_colliders import attach,validate
        mesh.get_anim_instance().set_animation_asset(clip,False,1.)
        mesh.override_animation_data(clip,False,False,0.,1.)
        collider_info=attach(world,mesh,solver_actor,bone_colliders if isinstance(bone_colliders,str) else '')
        collider_info=dict(collider_info,kinematic_check=validate(world,mesh,clip,rows,collider_info))
    level=ROOT+'/L_NativeMuscles'+suffix
    unreal.EditorLoadingAndSavingUtils.save_map(world,level)
    return store('scene'+suffix,{'level':level,'animation':path,'states':rows,'active':info,
        'budget_gs_sweeps':100000 if suffix else 50000,
        'diagnostic_scope':'All original muscle volumes' if info['native_audit']['counts']['MuscleActivation']>1 else 'Isolated original biceps; no inter-muscle springs',
        'stop_on_surface_crossings':True,
        'early_inversion_stop':early_inversion_stop,
        'ramp_angle_deg':ramp_angle_deg,
        'surface_contact':({'thickness_per_surface_cm':surface_contact_cm,'excluded_rings':3,
            'global_intersection_analysis':surface_contact_gia,
            'relaxation':surface_contact_relaxation,
            'projection_passes':surface_contact_passes,'stable_order':surface_contact_stable_order,
            'closed_solid_inter':closed_solid_contact,
            'implementation':('Closest closed-solid inter contact plus native cloth self contact' if closed_solid_contact else
                'Native Chaos PBD contact on compact volume-boundary particles, before minimum volume')}
            if surface_contact_cm is not None else None),
        'minimum_volume':({'minimum_J':minimum_volume_j,'compliance':0.,
            'projection_passes':minimum_volume_passes,
            'implementation':'MyoFleshNative unilateral signed-volume constraint inside Chaos evolution'}
            if minimum_volume_j is not None else None),
        'self_contact':{'enabled':contact,'radius_cm':contact_radius if contact else None,
            'stiffness':contact_stiffness if contact else None,'excluded_rings':3 if contact else None},
        'solver_use_sor':use_sor if use_sor is not None else 'Native default True, omega1.6',
        'bone_colliders':collider_info,
        'solver':f'Native Flesh quasistatic Neo-Hookean, 5x{solver_iterations} GS, no gravity; material recorded in frozen active asset',
        'geometry_accepted':False,'production_cache_allowed':False,'ml_training_allowed':False})


def biceps_control(contact=False, variant=''):
    """Isolate the same frozen biceps to separate coupling from self-contact."""
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    checkpoint=project/'myo-rig-process/muscles/sceneBicepsAlone.json'
    if checkpoint.exists():
        original=json.loads(checkpoint.read_text(encoding='utf-8'))
        info=original['active']
        if source_file(info['flesh'].split('.')[0])!=info['derived_file']:
            raise RuntimeError('The isolated original biceps control changed')
        return native_scene(info,suffix=variant or ('BicepsContact' if contact else 'BicepsAlone'),
            states=original['states'][:1] if variant=='BicepsContactZero' else original['states'],
            contact=contact,contact_radius=0. if variant=='BicepsContactZero' else .2,
            use_sor=False if variant=='BicepsContactNoSOR' else None)
    from scripts.analyze_emil_inversions import NativeCollection
    original=active();attached=attachments();volumes_info=volume()
    count_rows=volumes_info['native_audit']['geometries']
    ends=np.cumsum([g['VertexCount'] for g in count_rows]);start=np.r_[0,ends[:-1]][24];end=ends[24]
    graph=Graph(ROOT+'/BicepsControl','RestBiceps')
    seed=graph.node('FGetFleshAssetDataflowNode','UnchangedOriginalVolumes',FleshAsset=volumes_info['flesh'])
    selected=np.r_[np.arange(start),np.arange(end,ends[-1])]
    choose=graph.node('FCollectionVertexSelectionCustomDataflowNode','OtherMuscles',VertexIndicies=' '.join(map(str,selected)))
    graph.wire(seed,choose,'Output')
    remove=graph.node('FDeleteFleshVerticesDataflowNode','IsolateBiceps')
    graph.wire(seed,remove,'Output');graph.wire(choose,remove,'VertexSelection','VertexSelection')
    isolated=graph.save('RestBiceps',remove)
    frozen=NativeCollection(source_file(isolated.get_path_name().split('.')[0])['path'])
    full=NativeCollection(volumes_info['derived_file']['path'])
    cells=full.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    expected_cells=cells[((cells>=start)&(cells<end)).all(1)]-start
    if not np.array_equal(frozen.read('Vertices','Vertex',1,3),full.read('Vertices','Vertex',1,3)[start:end]) or not np.array_equal(frozen.read('Tetrahedral','Tetrahedron',33,4,'<i4'),expected_cells):
        raise RuntimeError('Isolating the control changed the original biceps rest geometry')
    graph=Graph(ROOT+'/BicepsControl','ActiveBiceps')
    seed=graph.node('FGetFleshAssetDataflowNode','FrozenOriginalBiceps',FleshAsset=isolated.get_path_name())
    mat=graph.node('FSetFleshDefaultPropertiesNode','SameNativeMaterial',Density=1000,VertexStiffness=100000)
    graph.wire(seed,mat,'Output');last=mat;selections={}
    for row in (r for r in attached['regions'] if r['muscle']=='Biceps'):
        indices=np.asarray(row['indices'])-start
        choose=graph.node('FCollectionVertexSelectionCustomDataflowNode',row['cap']+'Footprint',VertexIndicies=' '.join(map(str,indices)))
        graph.wire(last,choose)
        bind=graph.node('FSetFleshBonePositionTargetBindingDataflowNode_v2',row['cap']+'Bone',
            SkeletalMeshIn=ROOT+'/AttachmentDrivers/SK_AttachmentWeightSurface_'+row['bone'],
            SearchRadius=12.,SkeletalBindingMode='Dataflow_SkeletalBinding_Kinematic')
        graph.wire(last,bind);graph.wire(choose,bind,'VertexSelection','VertexSelection');last=bind
        convert=graph.node('FSelectionToVertexListDataflowNode',row['cap']+'Indices')
        graph.wire(choose,convert,'VertexSelection','VertexSelection');selections[row['cap']]=convert
    field=graph.node('FComputeFiberFieldNode','OriginalFiberField',MaxIterations=500)
    activation=graph.node('FComputeMuscleActivationDataNode_v2','OriginalActivation')
    graph.wire(last,field);graph.wire(field,activation)
    for cap,selection in selections.items():
        graph.wire(selection,field,'VertexList',cap+'Indices')
        graph.wire(selection,activation,'VertexList',cap+'IndicesIn')
    params=graph.node('FSetMuscleActivationParameterNode','NativeDefaults');graph.wire(activation,params)
    muscle=count_rows[24]['name']
    read=graph.node('FReadSkeletalMeshCurvesDataflowNode','SameBicepsChannel',SkeletalMesh=original['driver'],
        CurveMuscleNameArray='((CurveName="BicepsActivation",MuscleName="'+muscle+'"))')
    graph.wire(params,read)
    asset=graph.save('ActiveBiceps',read)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(original['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    from emil_tutorial_diagnostics import audit
    topology=audit(asset.get_path_name(),ROOT+'/BicepsControl','ActiveBiceps',details=True)
    if topology['counts']['Vertices']!=end-start or topology['counts']['Tetrahedral']!=len(expected_cells) or topology['counts']['MuscleActivation']!=1:
        raise RuntimeError('The isolated native control changed its expected muscle counts')
    result=dict(original,flesh=asset.get_path_name(),derived_file=source_file(asset.get_path_name().split('.')[0]),native_audit=topology,
        source_file=volumes_info['derived_file'],curve_muscles=[['BicepsActivation',muscle]],
        control='Exact isolated source biceps tetrahedra and endpoint footprints; no fascia springs or other tissues')
    rest_angle=math.degrees(original['rig']['mapping']['rest_flexion_rad'])
    rows=[{'angle_deg':q,'activations':[a,0,0,0,0]} for q,a in ((rest_angle,0),(75.,0),(120.,0),(160.,0),(160.,1),(160.,0))]
    return native_scene(result,suffix='BicepsContact' if contact else 'BicepsAlone',states=rows,contact=contact)


def biceps_masked_contact():
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.emil_contact_mask import reference_contact_mask
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    original=json.loads((project/'myo-rig-process/muscles/sceneBicepsAlone.json').read_text(encoding='utf-8'))
    info=original['active'];before=source_file(info['flesh'].split('.')[0])
    if before!=info['derived_file']:raise RuntimeError('The source biceps control changed')
    native=NativeCollection(before['path'])
    points=native.read('Vertices','Vertex',1,3)
    faces=native.read('Faces','Indices',2,3,'<i4')
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    mask,review=reference_contact_mask(points,faces,fixed,radius=.2,excluded_rings=3)
    graph=Graph(ROOT+'/BicepsControl','ReferenceSafeContactMask')
    seed=graph.node('FGetFleshAssetDataflowNode','UnchangedOriginalBiceps',FleshAsset=info['flesh'])
    choose=graph.node('FCollectionVertexSelectionCustomDataflowNode','FreeNonProximateSurfacePoints',
        VertexIndicies=' '.join(map(str,np.flatnonzero(mask))))
    graph.wire(seed,choose,'Output')
    collide=graph.node('FSetCollidableVerticesDataflowNode','SourceSpaceContactEligibility')
    graph.wire(seed,collide,'Output');graph.wire(choose,collide,'VertexSelection','VertexSelection')
    asset=graph.save('ReferenceSafeContactMask',collide)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(info['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    after=NativeCollection(source_file(asset.get_path_name().split('.')[0])['path'])
    if not np.array_equal(after.read('Vertices','IsCollisionEnabled',6,dtype='u1').ravel(),mask):
        raise RuntimeError('Native collision eligibility differs from the reference mask')
    for group,name,kind,columns,dtype in (('Vertices','Vertex',1,3,'<f4'),('Faces','Indices',2,3,'<i4'),
        ('Tetrahedral','Tetrahedron',33,4,'<i4'),('Vertices','Mass',9,1,'<f4'),('Vertices','KinematicWeight',9,1,'<f4'),
        ('Vertices','Stiffness',9,1,'<f4'),('Vertices','Incompressibility',9,1,'<f4'),('Vertices','Inflation',9,1,'<f4')):
        if not np.array_equal(native.read(group,name,kind,columns,dtype),after.read(group,name,kind,columns,dtype)):
            raise RuntimeError('Contact eligibility changed physical arrays: '+name)
    store('biceps-reference-contact-mask',dict(review,source_file=before,derived_file=source_file(asset.get_path_name().split('.')[0]),
        enabled_vertices=np.flatnonzero(mask).tolist(),rest_geometry_changed=False,attachments_changed=False))
    masked=dict(info,flesh=asset.get_path_name(),derived_file=source_file(asset.get_path_name().split('.')[0]),
        source_file=before,reference_contact_mask=review,curve_muscles=[['BicepsActivation',info['curve_muscles'][0][1]]])
    return native_scene(masked,suffix='BicepsContactMasked',states=original['states'],contact=True,use_sor=False)


def biceps_bones(sor=False):
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    original=json.loads((project/'myo-rig-process/muscles/sceneBicepsContactMasked.json').read_text(encoding='utf-8'))
    return native_scene(original['active'],suffix='BicepsBonesSOR' if sor else 'BicepsBones',
        states=original['states'],contact=True,use_sor=sor,bone_colliders=True)


def full_contact_rig():
    """Combined candidate: source topology, compatible pins, volume and contacts."""
    from scripts.analyze_emil_inversions import NativeCollection
    original=active()
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    mask_plan=json.loads((project/'myo-rig-process/muscles/full-contact-mask-plan.json').read_text(encoding='utf-8'))
    if mask_plan['source']!=original['derived_file']:raise RuntimeError('Full reference contact plan belongs to another rig')
    source=NativeCollection(original['derived_file']['path'])
    count=len(source.read('Vertices','Vertex',1,3))
    graph=Graph(ROOT+'/ContactRig','VolumeAndContact')
    seed=graph.node('FGetFleshAssetDataflowNode','UnchangedOriginalActiveRig',FleshAsset=original['flesh'])
    bulk=graph.node('FDataflowCollectionAddScalarVertexPropertyNode','NearIncompressibleMuscleControl',
        Name='Incompressibility',TargetGroup='(Name="Vertices")',OverrideType='ReplaceAll',
        VertexWeights='('+','.join(['0.49']*count)+')')
    graph.wire(seed,bulk,'Output')
    choose=graph.node('FCollectionVertexSelectionCustomDataflowNode','ReferenceSafeFreeSurface',
        VertexIndicies=' '.join(map(str,mask_plan['enabled_vertices'])))
    graph.wire(bulk,choose)
    collide=graph.node('FSetCollidableVerticesDataflowNode','ExplicitContactQueries')
    graph.wire(bulk,collide);graph.wire(choose,collide,'VertexSelection','VertexSelection')
    asset=graph.save('VolumeAndContact',collide)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(original['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    record=source_file(asset.get_path_name().split('.')[0]);current=NativeCollection(record['path'])
    mask=np.zeros(count,dtype=bool);mask[mask_plan['enabled_vertices']]=True
    if not np.array_equal(current.read('Vertices','IsCollisionEnabled',6,dtype='u1').ravel(),mask):
        raise RuntimeError('The full native collision mask changed')
    if not np.allclose(current.read('Vertices','Incompressibility',9),.49,rtol=0,atol=1e-6):
        raise RuntimeError('The native muscle bulk control changed')
    for group,name,kind,columns,dtype in (('Vertices','Vertex',1,3,'<f4'),('Faces','Indices',2,3,'<i4'),
        ('Tetrahedral','Tetrahedron',33,4,'<i4'),('Vertices','Mass',9,1,'<f4'),('Vertices','KinematicWeight',9,1,'<f4'),
        ('Vertices','Stiffness',9,1,'<f4'),('Vertices','Inflation',9,1,'<f4')):
        if not np.array_equal(source.read(group,name,kind,columns,dtype),current.read(group,name,kind,columns,dtype)):
            raise RuntimeError('The combined candidate changed '+name)
    info=dict(original,flesh=asset.get_path_name(),derived_file=record,source_file=original['derived_file'],
        reference_contact_mask=mask_plan,material_control='Only Poisson ratio0.3 ->0.49; not an anatomical material calibration',
        control='Original30 muscle volumes, fascia,5 active groups; source-safe contact mask and external bone colliders')
    store('contact-rig',info)
    return native_scene(info,suffix='FullContactRig',contact=True,use_sor=False,bone_colliders=True)


def full_bulk_control(sor=False):
    """Change no material/attachment data; isolate the contact contribution."""
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    original=json.loads((project/'myo-rig-process/muscles/sceneFullContactRig.json').read_text(encoding='utf-8'))
    rows=original['states']
    if sor:
        rows=rows[:2]+[dict(rows[1],activations=[1,0,0,0,0]),rows[1]]+rows[2:]
    return native_scene(original['active'],suffix='FullBulkSOR' if sor else 'FullBulk',states=rows,
        contact=False,use_sor=sor,bone_colliders=False)


def air_gap_control():
    """Native reference-gap volume constraints, independently of spring contacts."""
    from scripts.analyze_emil_inversions import NativeCollection
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    original=json.loads((project/'myo-rig-process/muscles/sceneFullBulkSOR.json').read_text(encoding='utf-8'))
    info=original['active'];before=source_file(info['flesh'].split('.')[0])
    if before!=info['derived_file']:raise RuntimeError('The near-incompressible baseline changed')
    native=NativeCollection(before['path'])
    graph=Graph(ROOT+'/AirGap','ReferenceGaps')
    seed=graph.node('FGetFleshAssetDataflowNode','UnchangedOriginalActiveRig',FleshAsset=info['flesh'])
    choose=graph.node('FCollectionVertexSelectionCustomDataflowNode','ReferenceSafeFreePoints',
        VertexIndicies=' '.join(map(str,info['reference_contact_mask']['enabled_vertices'])))
    graph.wire(seed,choose,'Output')
    gaps=graph.node('FCreateAirVolumeConstraintDataflowNode','NativeReferenceGapVolumes',SearchRadius=1.,Stiffness=100000.)
    graph.wire(seed,gaps,'Output');graph.wire(choose,gaps,'VertexSelection','VertexSelection')
    asset=graph.save('ReferenceGaps',gaps)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(info['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    record=source_file(asset.get_path_name().split('.')[0]);after=NativeCollection(record['path'])
    constraints=after.read('VolumeConstraints','VolumeIndex',33,4,'<i4')
    stiffness=after.read('VolumeConstraints','Stiffness',9).ravel()
    rest=native.read('Vertices','Vertex',1,3)
    from scripts.analyze_emil_surface_bindings import volumes
    reference=volumes(rest.astype(float),constraints)
    if not len(constraints) or (reference<=0).any() or not np.allclose(stiffness,100000.):
        raise RuntimeError('Invalid native reference-gap volume constraints')
    for group,name,kind,columns,dtype in (('Vertices','Vertex',1,3,'<f4'),('Faces','Indices',2,3,'<i4'),
        ('Tetrahedral','Tetrahedron',33,4,'<i4'),('Vertices','Mass',9,1,'<f4'),('Vertices','KinematicWeight',9,1,'<f4'),
        ('Vertices','Stiffness',9,1,'<f4'),('Vertices','Incompressibility',9,1,'<f4')):
        if not np.array_equal(native.read(group,name,kind,columns,dtype),after.read(group,name,kind,columns,dtype)):
            raise RuntimeError('Reference-gap authoring changed '+name)
    gap_info={'constraints':len(constraints),'search_radius_cm':1.,'stiffness':100000.,
        'minimum_rest_volume_cm3':float(reference.min()),
        'scope':'Native CreateAirVolumeConstraint; quadratic rest-gap-volume penalty, not an infinite inversion/contact barrier'}
    result=dict(info,flesh=asset.get_path_name(),derived_file=record,source_file=before,air_gap_control=gap_info)
    store('air-gap',result)
    return native_scene(result,suffix='AirGap',states=original['states'],contact=False,use_sor=True,bone_colliders=False)


def lumped_mass_control():
    """Correct the measured4x mass accumulation and its baked fascia scale."""
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.analyze_emil_surface_bindings import volumes
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    scene=json.loads((project/'myo-rig-process/muscles/sceneFullBulkSOR.json').read_text(encoding='utf-8'))
    info=scene['active'];before=source_file(info['flesh'].split('.')[0])
    if before!=info['derived_file']:raise RuntimeError('The mass control input changed')
    native=NativeCollection(before['path'])
    rest=native.read('Vertices','Vertex',1,3).astype(float)
    cells=native.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    mass=native.read('Vertices','Mass',9).ravel()
    expected=np.zeros(len(rest))
    np.add.at(expected,cells.ravel(),np.repeat(1000.*volumes(rest,cells)/4.,4))
    if not np.allclose(mass,4*expected,rtol=3e-5,atol=1e-5):
        raise RuntimeError('The control does not match the inspected4x mass accumulation')
    springs=native.read('PositionTargets','Stiffness',9).ravel()
    graph=Graph(ROOT+'/MassControl','LumpedMassV3')
    seed=graph.node('FGetFleshAssetDataflowNode','UnchangedOriginalRig',FleshAsset=info['flesh'])
    last=seed;pin='Output'
    for group,name,values in (('Vertices','Mass',mass),('PositionTargets','Stiffness',springs)):
        # PaintWeightMap clamps to[0,1]; use native typed arrays for physical
        # values. Multiply native typed arrays without weight-map clamping.
        read=graph.node('FGetCollectionAttributeDataTypedDataflowNode','Read'+group+name,
            GroupName='Dataflow_EStandardGroupNameEnum_Custom',CustomGroupName=group,AttrName=name)
        graph.wire(seed,read,'Output')
        factor=graph.node('FMakeFloatArrayDataflowNode','Quarter'+group+name,NumElements=len(values),Value=.25)
        scale=graph.node('FSumScalarFieldDataflowNode','Scale'+group+name,
            Operation='Dataflow_FloatFieldOperationType_Multiply')
        graph.wire(read,scale,'FloatAttributeData','FieldFloatLeft')
        graph.wire(factor,scale,'FloatArray','FieldFloatRight')
        node=graph.node('FSetCollectionAttributeDataTypedDataflowNode','Correct'+group+name,
            GroupName='Dataflow_EStandardGroupNameEnum_Custom',CustomGroupName=group,AttrName=name)
        graph.wire(scale,node,'FieldFloatResult','FloatAttributeData')
        graph.wire(last,node,pin);last=node;pin='Collection'
    asset=graph.save('LumpedMassV3',last)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(info['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    record=source_file(asset.get_path_name().split('.')[0]);after=NativeCollection(record['path'])
    if not np.allclose(after.read('Vertices','Mass',9).ravel(),expected,rtol=3e-5,atol=1e-5):
        raise RuntimeError('The corrected native mass differs from standard vertex lumping')
    if not np.allclose(after.read('PositionTargets','Stiffness',9).ravel(),springs*.25,rtol=3e-6,atol=1e-5):
        raise RuntimeError('The baked fascia scale was not corrected consistently')
    for group,name,kind,columns,dtype in (('Vertices','Vertex',1,3,'<f4'),('Faces','Indices',2,3,'<i4'),
        ('Tetrahedral','Tetrahedron',33,4,'<i4'),('Vertices','KinematicWeight',9,1,'<f4'),
        ('Vertices','Stiffness',9,1,'<f4'),('Vertices','Incompressibility',9,1,'<f4')):
        if not np.array_equal(native.read(group,name,kind,columns,dtype),after.read(group,name,kind,columns,dtype)):
            raise RuntimeError('The mass control changed '+name)
    result=dict(info,flesh=asset.get_path_name(),derived_file=record,source_file=before,
        mass_control={'density_in_existing_visual_units':1000.,'source_total':float(mass.sum()),
            'corrected_total':float(expected.sum()),'fascia_stiffness_factor':.25,
            'scope':'Remove4x accumulation verified against every standard lumped tet mass; not SI mass/anatomical calibration or a MuJoCo dynamics change'})
    store('lumped-mass',result)
    return native_scene(result,suffix='LumpedMass',states=scene['states'],contact=False,use_sor=True,bone_colliders=False)


def sliding_fascia_control(guided=False,passive_origins=False):
    """Change only fascia sliding; test deep flexion before contraction cycles."""
    from scripts.analyze_emil_inversions import NativeCollection
    from emil_tutorial_attachment_rebuild import Arrays,setter
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    scene_name='scenePassiveHumeralOrigins.json' if passive_origins else ('sceneBoneFootprintsGuided.json' if guided else 'sceneFullBulkSOR.json')
    scene=json.loads((project/'myo-rig-process/muscles'/scene_name).read_text(encoding='utf-8'))
    info=scene['active'];before=source_file(info['flesh'].split('.')[0])
    if before!=info['derived_file']:raise RuntimeError('The fascia control input changed')
    native=NativeCollection(before['path'])
    flags=native.read('PositionTargets','IsAnisotropic',6,dtype='u1').ravel()
    if flags.any():raise RuntimeError('This control expects the original isotropic fascia')
    graph=Graph(ROOT+('/PassiveOriginsSliding' if passive_origins else '/FootprintSliding' if guided else '/SlidingFascia'),'NormalGapSprings')
    seed=graph.node('FGetFleshAssetDataflowNode','UnchangedOriginalRig',FleshAsset=info['flesh'])
    values=Arrays(graph).repeated_bool(True,len(flags))
    last=setter(graph,seed,values,'PositionTargets','IsAnisotropic','BoolAttributeData','Output')
    asset=graph.save('NormalGapSprings',last)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(info['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    record=source_file(asset.get_path_name().split('.')[0]);after=NativeCollection(record['path'])
    if not after.read('PositionTargets','IsAnisotropic',6,dtype='u1').all():
        raise RuntimeError('The native fascia sliding flag was not changed')
    checks=[('Vertices','Vertex',1,3,'<f4',False),('Faces','Indices',2,3,'<i4',False),
        ('Tetrahedral','Tetrahedron',33,4,'<i4',False)]
    checks += [('Vertices',name,9,1,'<f4',False) for name in ('Mass','Stiffness','Incompressibility','KinematicWeight')]
    checks += [('PositionTargets',name,kind,1,dtype,nested) for name,kind,dtype,nested in
        (('Stiffness',9,'<f4',False),('IsZeroRestLength',6,'u1',False),('SourceIndex',37,'<i4',True),
         ('TargetIndex',37,'<i4',True),('SourceWeights',38,'<f4',True),('TargetWeights',38,'<f4',True))]
    for args in checks:
        a,b=[n.read(*args) for n in (native,after)]
        same=len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:raise RuntimeError('Sliding changed '+args[0]+'.'+args[1])
    result=dict(info,flesh=asset.get_path_name(),derived_file=record,source_file=before,
        fascia_control='Only11908 IsAnisotropic flags false->true; native signed normal gap springs allow sliding')
    store('passive-origins-sliding' if passive_origins else 'footprint-sliding' if guided else 'sliding-fascia',result)
    rows=scene['states'] if guided else [scene['states'][i] for i in (0,1,4,5,6,7,8,9,2,3,10,11)]
    return native_scene(result,suffix='PassiveOriginsSliding' if passive_origins else 'FootprintSliding' if guided else 'FasciaSliding',states=rows,
        contact=False,use_sor=True,bone_colliders='fields' if passive_origins else guided)


def full_bones_control():
    """Isolate external bone collision from the failed spring-contact branch."""
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    scene=json.loads((project/'myo-rig-process/muscles/sceneFullBulkSOR.json').read_text(encoding='utf-8'))
    rows=[scene['states'][i] for i in (0,1,4,5,6,7,8,9,2,3,10,11)]
    return native_scene(scene['active'],suffix='FullBones',states=rows,contact=False,use_sor=True,bone_colliders=True)


def settled_inversion_control():
    """Determine whether the observed2 inverted cells recover at equilibrium.

    Keep full raw sign reporting and the production gate. This is diagnostic
    continuation through negative intermediate volumes, not an accepted teacher.
    """
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    scene=json.loads((project/'myo-rig-process/muscles/sceneFullBulkSOR.json').read_text(encoding='utf-8'))
    return native_scene(scene['active'],suffix='FullBulkSettled',states=[scene['states'][i] for i in (0,1,4)],
        contact=False,use_sor=True,bone_colliders=False,early_inversion_stop=False)


def source_transition_control():
    """Use original muscle skinning, not automatic bone weights, at the hinge."""
    import hashlib
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.emil_attachment_plan import hard_pin_sweep
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    folder=project/'myo-rig-process/muscles'
    scene=json.loads((folder/'sceneFullBulkSOR.json').read_text(encoding='utf-8'))
    plan=json.loads((folder/'source-transition-plan.json').read_text(encoding='utf-8'))
    info=scene['active'];before=source_file(info['flesh'].split('.')[0])
    if before!=info['derived_file'] or plan['native_source']!=before:
        raise RuntimeError('The source transition plan belongs to another native rig')
    if source_file(TARGET)!=plan['source_skin_mesh'] or hashlib.sha256(Path(plan['source_archive']).read_bytes()).hexdigest()!=plan['source_archive_sha256']:
        raise RuntimeError('The original muscle skinning changed after planning')
    old=NativeCollection(before['path'])
    fixed=old.read('Vertices','KinematicWeight',9).ravel()==1.
    released=np.array(plan['release_indices'],dtype=int)
    caps=json.loads((folder/'attachments.json').read_text(encoding='utf-8'))['regions']
    protected=set(i for c in caps for i in c['indices'])
    if len(set(released))!=len(released) or not fixed[released].all() or protected.intersection(released):
        raise RuntimeError('The transition release would change explicit active endpoints')
    graph=Graph(ROOT+'/SourceTransition','OriginalSkinTransition')
    seed=graph.node('FGetFleshAssetDataflowNode','UnchangedOriginalActiveRig',FleshAsset=info['flesh'])
    delta=np.zeros(len(fixed));delta[released]=-1.
    free=graph.node('FDataflowCollectionAddScalarVertexPropertyNode','ReleaseOriginalSkinBlendPins',
        Name='KinematicWeight',TargetGroup='(Name="Vertices")',OverrideType='AddDifference',
        VertexWeights='('+','.join(map(str,delta.tolist()))+')')
    graph.wire(seed,free,'Output')
    asset=graph.save('OriginalSkinTransition',free)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(info['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    record=source_file(asset.get_path_name().split('.')[0]);after=NativeCollection(record['path'])
    expected=fixed.copy();expected[released]=False
    if not np.array_equal(after.read('Vertices','KinematicWeight',9).ravel()==1.,expected):
        raise RuntimeError('The native source-guided transition differs from the explicit plan')
    checks=[('Vertices','Vertex',1,3,'<f4',False),('Faces','Indices',2,3,'<i4',False),
        ('Tetrahedral','Tetrahedron',33,4,'<i4',False)]
    checks += [('Vertices',name,9,1,'<f4',False) for name in ('Mass','Stiffness','Incompressibility','Inflation')]
    checks += [(group,name,kind,1,dtype,nested) for group,name,kind,dtype,nested in
        (('Vertices','BoneIndices',37,'<i4',True),('Vertices','BoneWeights',38,'<f4',True),
         ('PositionTargets','Stiffness',9,'<f4',False),('PositionTargets','IsZeroRestLength',6,'u1',False),
         ('PositionTargets','IsAnisotropic',6,'u1',False))]
    for args in checks:
        a,b=[n.read(*args) for n in (old,after)]
        same=len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:raise RuntimeError('Releasing the transition changed '+args[0]+'.'+args[1])
    preflight=hard_pin_sweep(after,info['rig'])
    if not preflight['passed']:raise RuntimeError('The corrected source transition prescribes inverted hard cells')
    store('source-transition-preflight',preflight)
    result=dict(info,flesh=asset.get_path_name(),derived_file=record,source_file=before,
        source_transition={'released':len(released),'retained_hard_pins':int(expected.sum()),
            'protected_explicit_endpoint_vertices':len(protected),'plan':str(folder/'source-transition-plan.json'),
            'source_archive_sha256':plan['source_archive_sha256'],
            'scope':'Only source-blended/mismatched automatic pins released; original artist weights guide compliance, not anatomical attachment ground truth'})
    store('source-transition',result)
    rows=[scene['states'][i] for i in (0,1,4,5,6,7,8,9,2,3,10,11)]
    return native_scene(result,suffix='SourceTransition',states=rows,contact=False,use_sor=True,bone_colliders=False)


if __name__=='__main__':
    output=Path(os.environ['MYO_RIG_OUTPUT'])
    try:
        from emil_process_source_weights import export as export_source_weights,export_bones,export_hinge_motion
        from emil_process_bone_footprints import prepare as bone_footprints, bone_contact as footprint_bones, corrected_bone_contact, corrected_sliding_contact
        from emil_process_layers import fat_source
        from emil_process_colliders import native_probe,export_shapes
        from emil_process_collision_planes import export as export_collision_planes
        from emil_process_bone_fields import audit as bone_field_audit, prepare as prepare_bone_fields
        from emil_process_passive_origins import prepare as prepare_passive_origins, no_sor as passive_origins_no_sor, minimum_volume as minimum_volume_control, surface_contact
        from emil_process_wrist_cut import prepare as wrist_cut, reference_contact as wrist_contact
        from emil_process_fascia_clearance import prepare as bone_visible_fascia, closed_solid_reference
        result={'muscle-volume':volume,'muscle-source':source,'muscle-attachments':attachments,
            'muscle-active':active,'muscle-scene':native_scene,'biceps-alone':biceps_control,
            'biceps-contact':lambda:biceps_control(True),
            'biceps-contact-zero':lambda:biceps_control(True,'BicepsContactZero'),
            'biceps-contact-no-sor':lambda:biceps_control(True,'BicepsContactNoSOR'),
            'biceps-contact-masked':biceps_masked_contact,'biceps-bones':biceps_bones,
            'biceps-bones-sor':lambda:biceps_bones(True),'full-contact-rig':full_contact_rig,
            'full-bulk-control':full_bulk_control,
            'full-bulk-sor':lambda:full_bulk_control(True),'air-gap-control':air_gap_control,
            'lumped-mass-control':lumped_mass_control,'sliding-fascia-control':sliding_fascia_control,
            'full-bones-control':full_bones_control,'settled-inversion-control':settled_inversion_control,
            'source-skin-weights':export_source_weights,'bone-surface-audit':export_bones,
            'source-hinge-audit':export_hinge_motion,
            'source-transition-control':source_transition_control,
            'bone-footprints':bone_footprints,'footprint-bones':footprint_bones,
            'footprint-guided':lambda:bone_footprints(True),
            'footprint-sliding':lambda:sliding_fascia_control(True),
            'footprint-sliding-merged':corrected_sliding_contact,
            'footprint-colliders-v2':corrected_bone_contact,
            'footprint-colliders-fitted':lambda:corrected_bone_contact(True),
            'footprint-colliders-merged':lambda:corrected_bone_contact(merged=True),
            'fat-source':fat_source,'collider-probe':native_probe,
            'collider-shape-audit':export_shapes,
            'collider-refined-audit':lambda:export_shapes('refined16'),
            'collider-navigable-audit':lambda:export_shapes('navigable'),
            'collider-batched-audit':lambda:export_shapes('batched'),
            'collider-merged-audit':lambda:export_shapes('merged'),
            'collider-native-planes':export_collision_planes,
            'bone-field-audit':bone_field_audit,'bone-field-scene':prepare_bone_fields,
            'bone-field-sliding':lambda:prepare_bone_fields(sliding=True),
            'passive-humeral-origins':prepare_passive_origins,
            'passive-origins-sliding':lambda:sliding_fascia_control(guided=True,passive_origins=True),
            'passive-origins-no-sor':passive_origins_no_sor,
            'minimum-volume-control':minimum_volume_control,
            'minimum-volume-no-sor':lambda:minimum_volume_control(use_sor=False),
            'minimum-volume-isotropic':lambda:minimum_volume_control(use_sor=False,sliding=False),
            'surface-contact-control':surface_contact,
            'surface-contact-gia':lambda:surface_contact(gia=True),
            'wrist-cut-boundary':wrist_cut,'wrist-cut-contact-reference':wrist_contact,
            'wrist-cut-contact-half':lambda:wrist_contact(relaxation=.5),
            'wrist-cut-contact-block':lambda:wrist_contact(contact_passes=32),
            'wrist-cut-contact-block-volume':lambda:wrist_contact(contact_passes=32,projection_passes=8),
            'bone-visible-fascia':bone_visible_fascia,
            'closed-solid-reference':closed_solid_reference,
            'closed-solid-reference-volume16':lambda:closed_solid_reference(16),
            'wrist-cut-contact-multipass':lambda:wrist_contact(projection_passes=8)}[os.environ['MYO_RIG_AUTHOR_STAGE']]()
        (output/'process-author.json').write_text(json.dumps({'ok':True,**result},indent=2),encoding='utf-8')
    except Exception:
        (output/'process-error.json').write_text(json.dumps({'error':traceback.format_exc()},indent=2),encoding='utf-8')
        raise
