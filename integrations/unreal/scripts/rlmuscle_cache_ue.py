"""Native USD import and ML ground-truth check; isolated RLM project only."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import unreal

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'integrations/unreal/scripts'))
SOURCE=Path(os.environ['MYO_RLM_CACHE_INPUT'])
OUT=Path(os.environ['MYO_RLM_CACHE_OUTPUT'])
ASSETS='/Game/RLMuscleCache/'+OUT.name.replace('-','_')


def write(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2),encoding='utf-8')


def import_usd(name):
    task=unreal.AssetImportTask()
    task.filename=str(SOURCE/(name+'.usda'));task.destination_path=ASSETS+'/'+name
    task.automated=True;task.save=True;task.replace_existing=False
    task.factory=unreal.UsdStageAssetImportFactory()
    options=unreal.UsdStageImportOptions()
    for prop,value in dict(import_actors=False,import_geometry=True,import_materials=False,
                            import_skeletal_animations=True,import_level_sequences=False).items():
        options.set_editor_property(prop,value)
    task.options=options
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths=unreal.EditorAssetLibrary.list_assets(task.destination_path,recursive=True,include_folder=False)
    assets=[unreal.load_asset(p) for p in paths]
    write(name+'-import.json',[dict(path=o.get_path_name(),type=o.get_class().get_name()) for o in assets if o])
    return assets


def render_positions(mesh):
    dynamic=unreal.DynamicMesh()
    _,result=unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(mesh,dynamic,
        unreal.GeometryScriptCopyMeshFromAssetOptions(apply_build_settings=False),
        unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.RENDER_DATA,lod_index=0))
    if result!=unreal.GeometryScriptOutcomePins.SUCCESS:raise RuntimeError('Read native render LOD failed')
    _,positions,gaps=dynamic.get_all_vertex_positions(False)
    if gaps:raise RuntimeError('Noncompact render mesh')
    return np.array([[v.x,v.y,v.z] for v in positions.convert_vector_list_to_array()],np.float32)


def nearest(points,reference):
    indices=[];dist=[]
    for start in range(0,len(points),64):
        d=np.sum((points[start:start+64,None,:].astype(float)-reference[None,:,:])**2,axis=2)
        ids=d.argmin(1);indices.extend(ids);dist.extend(np.sqrt(d[np.arange(len(ids)),ids]))
    return np.array(indices),float(max(dist))


def verify_carrier(before,after):
    # This fixture has ONE root, unlike the 87-bone Emil verification helper.
    if [r['name'] for r in before['reference']]!=['root'] or after['reference']!=before['reference']:
        raise RuntimeError('FBX changed the fixed-root hierarchy/reference pose')
    index,error=nearest(np.asarray(after['positions']),np.asarray(before['positions']))
    if error>1e-4 or len(np.unique(index))!=len(before['positions']):
        raise RuntimeError('FBX source positions changed or source vertices were lost')
    for i,weights in enumerate(after['weights']):
        expected=before['weights'][index[i]]
        if set(weights)!=set(expected) or max(abs(weights[k]-expected[k]) for k in weights)>2/65535+1e-7:
            raise RuntimeError('FBX skinning weights changed')
    def canonical(triangles):
        t=np.sort(np.asarray(triangles),axis=1)
        return t[np.lexsort(t.T[::-1])]
    np.testing.assert_array_equal(canonical(before['triangles']),canonical(index[np.asarray(after['triangles'])]))
    return dict(ok=True,source_vertices=len(before['positions']),imported_vertices=len(after['positions']),
        triangles=len(after['triangles']),position_error_cm=error,weights_verified=True,
        fixed_root_exact=True,triangle_topology_exact=True)


def cache_from_render(template,mesh,frames,base_count):
    from emil_native_geometry_cache import API,Config,Array,View
    api=API()
    asset=unreal.EditorAssetLibrary.duplicate_asset(template.get_path_name(),ASSETS+'/GC_Native')
    if not asset:raise RuntimeError('Cannot create private native cache')
    api.import_property(asset,'AssetImportData','None')
    storage=ctypes.create_string_buffer(4096+64);address=(ctypes.addressof(storage)+31)//16*16
    ctypes.memset(address-16,0xA7,16);ctypes.memset(address+4096,0xC9,16)
    arrays=(Array*len(frames))();config=Config(30.,.0005,16);constructed=False
    try:
        api.construct(address,api.pointer(asset),ctypes.byref(config));constructed=True
        index=api.add(address,api.pointer(mesh))
        if index!=0:raise RuntimeError('Skinned-asset track identity failed')
        for array,frame in zip(arrays,frames):
            frame=np.ascontiguousarray(frame,np.float32)
            buffer=api.malloc(frame.nbytes,16)
            if not buffer:raise MemoryError('Native cache allocation')
            array.data,array.num,array.capacity=buffer,len(frame),len(frame)
            ctypes.memmove(buffer,frame.ctypes.data,frame.nbytes)
        if not api.write(api.track(address,index),View(ctypes.addressof(arrays),len(arrays))):
            raise RuntimeError('Native writer rejected frames')
        if any(a.data or a.num or a.capacity for a in arrays):raise RuntimeError('Native frame ownership')
    finally:
        for a in arrays:
            if a.data:api.free(a.data)
        if constructed:api.destroy(address)
    if ctypes.string_at(address-16,16)!=b'\xa7'*16 or ctypes.string_at(address+4096,16)!=b'\xc9'*16:
        raise RuntimeError('Native writer storage guard changed')
    actual=api.count_imported(api.pointer(asset))
    if actual!=base_count:raise RuntimeError('Imported source IDs differ: '+str((actual,base_count)))
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    return asset


def main():
    if '/ue-cache/' not in unreal.Paths.get_project_file_path().replace('\\','/').lower():
        raise RuntimeError('Only the independent RLM cache project may be changed')
    resume=os.environ.get('MYO_RLM_CACHE_RESUME')
    if resume:
        resume=Path(resume)
        info=json.loads((resume/'ground-truth.json').read_text())
        if not info['ok']:raise RuntimeError('Resume requires verified native ground truth')
        decoded=np.load(resume/'native-ground-truth.npz')['positions']
        c=np.load(SOURCE/'native-cache.npz')
        return prepare_training(unreal.load_asset(info['skeletal_mesh']),unreal.load_asset(info['cache']),
                                decoded,c,decoded,decoded.shape[1])
    export_carrier=os.environ.get('MYO_RLM_EXPORT_CARRIER')
    if export_carrier:
        from emil_tutorial_ml import _isolated_ml_desktop,_snapshot
        desktop=_isolated_ml_desktop()
        if export_carrier=='auto':
            candidates=[o for o in import_usd('carrier') if isinstance(o,unreal.SkeletalMesh)]
            if len(candidates)!=1:raise RuntimeError('Expected one imported carrier')
            mesh=candidates[0];export_carrier=mesh.get_path_name()
        else:
            if not export_carrier.startswith('/Game/RLMuscleCache/'):
                raise RuntimeError('Export only an owned RLM carrier')
            mesh=unreal.load_asset(export_carrier)
        if not isinstance(mesh,unreal.SkeletalMesh):raise RuntimeError('No skeletal carrier')
        write('source-snapshot.json',_snapshot(mesh))
        task=unreal.AssetExportTask();task.object=mesh;task.filename=str(OUT/'carrier.fbx')
        task.exporter=unreal.SkeletalMeshExporterFBX();task.options=unreal.FbxExportOption()
        for prop,value in dict(level_of_detail=False,collision=False,export_morph_targets=False,
                               force_front_x_axis=False,vertex_color=True).items():
            task.options.set_editor_property(prop,value)
        task.automated=True;task.prompt=False;task.replace_identical=False
        if not unreal.Exporter.run_asset_export_task(task):raise RuntimeError('Carrier FBX export failed')
        write('result.json',dict(ok=True,fbx=task.filename,desktop=desktop,source=export_carrier,
                                phase='graphics FBX export only',training_started=False))
        return
    carrier=import_usd('carrier');deformed=import_usd('deformation')
    meshes=[o for o in carrier if isinstance(o,unreal.SkeletalMesh)]
    templates=[o for o in deformed if isinstance(o,unreal.GeometryCache)]
    if len(meshes)!=1 or len(templates)!=1:raise RuntimeError('Expected exactly one skeletal carrier and geometry cache')
    mesh=meshes[0];template=templates[0]
    from emil_tutorial_ml import source_geometry_part_count,_NativeTrainingAPI
    source_parts=source_geometry_part_count(mesh)
    # UE USD skeletal import lacks SourceGeometryParts. The verified native FBX
    # roundtrip supplies importer metadata, without inventing a VertexMap.
    if source_parts==0:
        from emil_tutorial_ml import _import_fbx_native,_snapshot
        fbx=Path(os.environ.get('MYO_RLM_CARRIER_FBX',''))
        if not fbx.is_file() or not fbx.resolve().is_relative_to(ROOT/'.cache/unreal'):
            raise RuntimeError('Export the private carrier with --export-carrier first; native FBX export requires rendering')
        before=_snapshot(mesh)
        imported=_import_fbx_native(mesh,fbx,ASSETS,'SK_MusclesImported')
        verification=verify_carrier(before,_snapshot(imported))
        write('fbx-roundtrip.json',verification)
        if not verification['ok']:raise RuntimeError('FBX geometry/weights verification failed')
        mesh=imported
    parts=source_geometry_part_count(mesh)
    if parts<1:raise RuntimeError('No native source geometry metadata after import')
    api=_NativeTrainingAPI();count_model=unreal.new_object(unreal.NeuralMorphModel)
    count_model.set_editor_property('skeletal_mesh',mesh);api.update_base_vertices(api.pointer(count_model))
    base_count=int(api.property_text(count_model,'NumBaseMeshVerts'))
    d=np.load(SOURCE/'topology.npz');c=np.load(SOURCE/'native-cache.npz')
    ids=d['surface_ids'];rest=d['rest'][ids].copy()*100;frames=c['positions'][:,ids].copy()*100
    # Z-up USD->UE changes handedness by Y reflection; no scale fitting.
    rest[:,1]*=-1;frames[:,:,1]*=-1
    rendered=render_positions(mesh);render_ids,error=nearest(rendered,rest)
    if error>.001:raise RuntimeError('USD carrier coordinate mismatch cm '+str(error))
    cache=cache_from_render(template,mesh,frames[:,render_ids],base_count)
    from emil_native_geometry_cache import sample_ground_truth
    info={};decoded=sample_ground_truth(cache,mesh,list(range(len(frames))),base_count,info)
    imported_to_source,error=nearest(decoded[0],frames[0])
    np.savez_compressed(OUT/'decoded-debug.npz',decoded=decoded,expected=frames,
                        rendered=rendered,render_ids=render_ids,imported_to_source=imported_to_source)
    write('mapping-debug.json',dict(error_cm=error,unique_ids=len(np.unique(imported_to_source)),
        expected=len(rest),decoded_zero=int((np.linalg.norm(decoded[0],axis=1)==0).sum()),
        render_error_cm=float(np.linalg.norm(rendered-rest[render_ids],axis=1).max())))
    if error>.002 or len(np.unique(imported_to_source))!=len(rest):
        raise RuntimeError('Native imported IDs are not bijective source points')
    maximum=float(np.linalg.norm(decoded-frames[:,imported_to_source],axis=2).max())
    if maximum>.002:raise RuntimeError('ML ground truth differs from native solver cm '+str(maximum))
    np.savez_compressed(OUT/'native-ground-truth.npz',positions=decoded,source_ids=imported_to_source,
                        activation=c['activation'])
    write('ground-truth.json',dict(ok=True,skeletal_mesh=mesh.get_path_name(),cache=cache.get_path_name(),
        frames=len(frames),source_vertices=len(rest),render_vertices=len(rendered),
        max_render_carrier_error_cm=float(np.linalg.norm(rendered-rest[render_ids],axis=1).max()),max_ml_ground_truth_error_cm=maximum,
        source_geometry_parts=parts,usd_source_geometry_parts=source_parts,
        every_source_vertex_covered=True,imported_id_bijection=base_count==len(rest),**info))
    prepare_training(mesh,cache,frames,c,decoded,base_count)


def prepare_training(mesh,cache,frames,c,decoded,base_count):
    # Native animation evaluation filters out curves absent from curve metadata.
    # Author it on a PRIVATE duplicate; keep the imported checkpoint read-only.
    mesh=unreal.EditorAssetLibrary.duplicate_asset(mesh.get_path_name(),ASSETS+'/SK_CurveCarrier')
    host=unreal.new_object(unreal.Skeleton)
    if not host.add_curve_meta_data(unreal.Name('BicepsActivation'),False):raise RuntimeError('Native curve metadata')
    metadata_class=unreal.load_class(None,'/Script/Engine.AnimCurveMetaData')
    source=next(value for value in host.get_editor_property('asset_user_data') if value.get_class()==metadata_class)
    metadata=unreal.SystemLibrary.duplicate_object(source,mesh,unreal.Name('BicepsCurveMetadata'))
    mesh.set_editor_property('asset_user_data',
        [v for v in mesh.get_editor_property('asset_user_data') if v.get_class()!=metadata_class]+[metadata])
    unreal.EditorAssetLibrary.save_loaded_asset(mesh,only_if_is_dirty=False)
    # A true AnimSequence curve is required: fixed bones alone cannot distinguish activations.
    factory=unreal.AnimSequenceFactory();factory.target_skeleton=mesh.skeleton
    clip=unreal.AssetToolsHelpers.get_asset_tools().create_asset('A_Activation',ASSETS,unreal.AnimSequence,factory)
    ctrl=clip.get_editor_property('controller');ctrl.open_bracket('Actual native solver activation',False)
    try:
        ctrl.set_frame_rate(unreal.FrameRate(30,1),False)
        ctrl.set_number_of_frames(unreal.FrameNumber(len(frames)-1),False)
        ctrl.add_bone_curve('root',False)
        ctrl.set_bone_track_keys('root',[unreal.Vector(0,0,0)]*len(frames),
            [unreal.Quat(0,0,0,1)]*len(frames),[unreal.Vector(1,1,1)]*len(frames),False)
        ident=unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
            unreal.AnimationCurveIdentifier(),'BicepsActivation',unreal.RawCurveTrackTypes.RCT_FLOAT)
        if not ctrl.add_curve(ident,0,False):raise RuntimeError('Cannot create activation curve')
        ctrl.set_curve_keys(ident,[unreal.RichCurveKey(time=i/30,value=float(a),
            interp_mode=unreal.RichCurveInterpMode.RCIM_LINEAR) for i,a in enumerate(c['activation'])],False)
    finally:ctrl.close_bracket(False)
    settings=unreal.AssetToolsHelpers.get_asset_tools().create_asset('CCS_Uniform',ASSETS,
        unreal.AnimCurveCompressionSettings,unreal.AnimCurveCompressionSettingsFactory())
    codec=unreal.new_object(unreal.load_class(None,'/Script/Engine.AnimCurveCompressionCodec_UniformIndexable'),
        outer=settings,name='UniformIndexable')
    settings.set_editor_property('codec',codec)
    unreal.EditorAssetLibrary.save_loaded_asset(settings,only_if_is_dirty=False)
    clip.set_editor_property('curve_compression_settings',settings)
    from emil_tutorial_standalone import _finish_compression
    _finish_compression(clip)
    # Inspect the actual authored and compressed values before initializing ML.
    if not hasattr(unreal,'AnimPoseExtensions'):unreal.load_module('AnimationBlueprintLibrary')
    curve_checks={}
    for label,kind in [('raw',unreal.AnimDataEvalType.RAW),('compressed',unreal.AnimDataEvalType.COMPRESSED)]:
        options=unreal.AnimPoseEvaluationOptions(optional_skeletal_mesh=mesh,evaluate_curves=True,
            evaluation_type=kind,incorporate_root_motion_into_pose=False)
        curve_checks[label]=[float(unreal.AnimPoseExtensions.get_anim_pose_at_time(clip,i/30,options).
            get_curve_weight('BicepsActivation')) for i in range(len(frames))]
    write('animation-curves.json',curve_checks)
    unreal.EditorAssetLibrary.save_loaded_asset(clip,only_if_is_dirty=False)
    from emil_tutorial_ml import _create,_model,_NativeTrainingAPI
    asset=_create(ASSETS,'MLD_Interop');model=_model(asset);api=_NativeTrainingAPI()
    model.set_editor_property('skeletal_mesh',mesh)
    model.set_editor_property('mode',unreal.NeuralMorphMode.GLOBAL)
    model.set_editor_property('num_iterations',1000)
    if os.environ.get('MYO_RLM_TRAIN_SMOKE')=='1':
        import torch
        torch.set_num_threads(6)
        for prop,value in dict(num_iterations=200,global_num_morph_targets=8,
            global_num_hidden_layers=1,global_num_neurons_per_layer=32,batch_size=8,
            training_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU').items():
            model.set_editor_property(prop,value)
    entry=unreal.MLDeformerGeomCacheTrainingInputAnim()
    for prop,value in dict(anim_sequence=clip,geometry_cache=cache,enabled=True,
                            use_custom_range=True,start_frame=0,end_frame=len(frames)-1).items():
        entry.set_editor_property(prop,value)
    model.set_editor_property('training_input_anims',[entry])
    if not api.import_property(model,'BoneIncludeList','((BoneName="root"))'):raise RuntimeError('Bone input')
    if not api.import_property(model,'CurveIncludeList','((CurveName="BicepsActivation"))'):raise RuntimeError('Curve input')
    curve_text=api.property_text(model,'CurveIncludeList')
    if 'CurveName=BicepsActivation' not in curve_text and 'CurveName="BicepsActivation"' not in curve_text:
        raise RuntimeError('Native curve reference did not retain the exact name: '+curve_text)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    # Exercise the actual training sampler, not only the visualization decoder.
    from emil_tutorial_ml import _isolated_ml_desktop,_register_native_trainer,_native_training_context
    desktop=_isolated_ml_desktop();trainer_class=_register_native_trainer()
    context=_native_training_context()
    if not unreal.get_editor_subsystem(unreal.AssetEditorSubsystem).open_editor_for_assets([asset]):
        raise RuntimeError('Cannot initialize native ML editor/sampler')
    editor_model=context.editor_models.get(model.get_path_name())
    if not editor_model:raise RuntimeError('Native ML editor context missing')
    api.update_inputs(editor_model);api.update_ready(editor_model)
    probe=unreal.new_object(trainer_class)
    api.init_trainer(api.pointer(probe),editor_model)
    probe.set_needs_resampling(True);probe.reset_sampling()
    counts=dict(bones=probe.get_number_sample_transforms(),curves=probe.get_number_sample_curves(),
                vertices=probe.get_number_sample_deltas(),frames=probe.num_samples())
    write('sampler-counts.json',dict(**counts,ready=bool(api.ready(api.toolkit(asset)))))
    if counts!=dict(bones=1,curves=1,vertices=base_count,frames=len(frames)):
        raise RuntimeError('Native training sample dimensions differ '+str(counts))
    deltas=[];curves=[];bones=[]
    for i in range(len(frames)):
        # UE5.8 SampleNextFrame populates the LAST sample, then returns false
        # because FindNextAnimToSample finds no subsequent frame. Consume it.
        more=probe.next_sample()
        if not more and i!=len(frames)-1:raise RuntimeError('Native training sample ended early '+str(i))
        deltas.append(np.asarray(probe.sample_deltas,np.float32).reshape(-1,3))
        curves.append(list(probe.sample_curve_values));bones.append(list(probe.sample_bone_rotations))
    deltas=np.asarray(deltas);curves=np.asarray(curves);bones=np.asarray(bones)
    curve_error=float(np.max(np.abs(curves[:,0]-c['activation'])))
    delta_error=float(np.linalg.norm(deltas-(decoded-decoded[0]),axis=2).max())
    np.savez_compressed(OUT/'native-training-samples.npz',deltas_cm=deltas,curves=curves,bone_rotations=bones)
    write('sample-errors.json',dict(curve_error=curve_error,delta_error_cm=delta_error,
                                    curve_min=float(curves.min()),curve_max=float(curves.max())))
    if curve_error>1e-5 or delta_error>.003:raise RuntimeError('Native ML inputs/targets mismatch '+str((curve_error,delta_error)))
    np.savez_compressed(OUT/'native-training-samples.npz',deltas_cm=deltas,curves=curves,bone_rotations=bones)
    write('training-sampler.json',dict(ok=True,counts=counts,max_curve_error=curve_error,
        max_delta_error_cm=delta_error,bone_input_variation=float(np.max(np.abs(bones-bones[0]))),
        ready_for_training=bool(api.ready(api.toolkit(asset))),desktop=desktop,
        accepted_teacher=False,optimizer_started=False))
    trained=False
    if os.environ.get('MYO_RLM_TRAIN_SMOKE')=='1':
        from emil_tutorial_ml import validate_float_transfer
        transfer=validate_float_transfer(ASSETS)
        if not transfer['ok']:raise RuntimeError('Native morph float transfer validation failed')
        report=dict(status='running',iterations=200,diagnostic_only=True,accepted_teacher=False)
        context.active_training=dict(journal=OUT/'training.json',report=report,checkpoint=OUT/'checkpoint',
            provenance=dict(source_cache=str(SOURCE),skeletal_mesh=mesh.get_path_name(),
                animation=clip.get_path_name(),cache=cache.get_path_name(),accepted_teacher=False))
        context.resume_checkpoint=None
        try:
            succeeded=bool(api.train(api.toolkit(asset),True))
            unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
            data=unreal.EditorAssetLibrary.find_asset_data(asset.get_path_name())
            tags={k:data.get_tag_value(unreal.Name(k)) for k in ('MLDeformer.IsTrained',
                'MLDeformer.MorphModel.NumMorphTargets','MLDeformer.Trained.NumCurves',
                'MLDeformer.Trained.NumBaseMeshVertices')}
            trained=succeeded and tags['MLDeformer.IsTrained']=='True'
            report.update(status='complete' if trained else 'failed',native_tags=tags)
            write('training.json',report)
            if not trained:raise RuntimeError('Native training did not save a trained model')
            directory=OUT/'checkpoint'
            manifest=json.loads((directory/'checkpoint.json').read_text())
            hashes={k:hashlib.sha256((directory/k).read_bytes()).hexdigest()==v['sha256']
                    for k,v in manifest['files'].items()}
            inputs=np.load(directory/'inputs.npy')
            outputs=np.fromfile(directory/'outputs.bin',dtype=np.float32).reshape(len(frames),-1)
            actual_curve_error=float(np.max(np.abs(inputs[:,-1]-curves[:,0])))
            actual_delta_error=float(np.max(np.abs(outputs-deltas.reshape(len(frames),-1))))
            if not all(hashes.values()) or actual_curve_error>1e-6 or actual_delta_error>1e-6:
                raise RuntimeError('Actual optimizer data differ from verified native sampler')
            write('optimizer-data-check.json',dict(ok=True,checkpoint_hashes=hashes,
                input_shape=list(inputs.shape),output_shape=list(outputs.shape),
                actual_optimizer_curve_error=actual_curve_error,
                actual_optimizer_delta_error_cm=actual_delta_error,accepted_teacher=False))
        finally:context.active_training=None
    write('result.json',dict(ok=True,ground_truth_verified=True,training_asset=asset.get_path_name(),
        animation=clip.get_path_name(),frames=len(frames),fps=30,curve='BicepsActivation',
        curve_include_list=api.property_text(model,'CurveIncludeList'),
        num_base_vertices=api.property_text(model,'NumBaseMeshVerts'),
        native_training_sampler_verified=True,accepted_teacher=False,training_started=trained,diagnostic_trained=trained,
        scope='native import, activation curve, ML sampler inputs and ground-truth interoperability'))


try:main()
except BaseException:
    write('error.json',dict(error=traceback.format_exc()))
    raise
finally:
    subsystem=unreal.get_editor_subsystem(unreal.AssetEditorSubsystem)
    for data in unreal.AssetRegistryHelpers.get_asset_registry().get_assets_by_path(ASSETS+'/ML',recursive=True):
        asset=unreal.find_object(None,str(data.object_path)) if hasattr(data,'object_path') else unreal.load_asset(str(data.package_name))
        if isinstance(asset,unreal.MLDeformerAsset):subsystem.close_all_editors_for_asset(asset)
    # Leave several editor ticks between preview destruction and engine shutdown.
    # ExecutePythonScript's immediate shutdown can destroy the preview too late.
    EXIT_TICKS=0
    def finish_tick(delta):
        global EXIT_TICKS
        EXIT_TICKS+=1
        if EXIT_TICKS>=8:
            unreal.unregister_slate_post_tick_callback(EXIT_HANDLE)
            unreal.SystemLibrary.quit_editor()
    EXIT_HANDLE=unreal.register_slate_post_tick_callback(finish_tick)
