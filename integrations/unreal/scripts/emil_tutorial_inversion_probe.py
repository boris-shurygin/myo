"""One-variable native controls; preserve every existing probe and user viewer."""
import importlib,itertools,json,sys
from pathlib import Path
import unreal
from emil_tutorial_aligned import DATA,ROOT,write,protected_inputs,assert_protected
from emil_tutorial_interactive_assets import editor_only,file_record
from emil_tutorial_ml import _NativeTrainingAPI

variant=REQUEST.get('variant','NoDynamicSprings')
if variant not in ('NoDynamicSprings','NoSOR','FatSliding'):
    raise RuntimeError('Unowned inversion diagnostic')
root=ROOT+'/'+variant
directory=DATA/variant
level=root+'/L_NativeGeometryProbe'
action=REQUEST.get('action','start')
if action=='start':
    editor_only()
    if (directory/'dataset/report.json').exists():
        raise RuntimeError('Preserve the completed or interrupted diagnostic checkpoint')
    before=protected_inputs()
    world=unreal.EditorLoadingAndSavingUtils.load_map(ROOT+'/AttachmentsBound/L_NativeGeometryProbe')
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,level):
        raise RuntimeError('Cannot save the private diagnostic map')
    world=unreal.EditorLoadingAndSavingUtils.load_map(level)
    for name in ('SK_RightDriver',):
        target=root+'/'+name
        if not unreal.EditorAssetLibrary.does_asset_exist(target):
            asset=unreal.EditorAssetLibrary.duplicate_asset(ROOT+'/AttachmentsBound/'+name,target)
            if asset is None or not unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False):
                raise RuntimeError('Cannot save private animation authoring carrier')
    from emil_tutorial import actors
    body=actors(world).get_editor_property('flesh_component')
    # Keep the exact original native physical collection. Rendering is irrelevant
    # in this NullRHI control; do not rebuild or retetrahedralize anything.
    source=json.loads((DATA/'attachments-bound/coupled.json').read_text())
    if variant=='FatSliding':
        sys.path.insert(0,str(DATA.parents[4]))
        import numpy as np
        from scripts.analyze_emil_inversions import NativeCollection
        from emil_flesh import Graph
        original=unreal.load_asset(source['flesh'])
        previous=NativeCollection(file_record(original)['path'])
        target=previous.read('PositionTargets','TargetIndex',37,dtype='<i4',nested=True)
        first=sum(g['VertexCount'] for g in source['native_audit']['geometries'][:-1])
        end=first+source['native_audit']['geometries'][-1]['VertexCount']
        mask=np.array([len(row)==1 and first<=row[0]<end for row in target])
        old=previous.read('PositionTargets','IsAnisotropic',6,dtype='u1').ravel()
        if old.any() or mask.sum()!=4880:
            raise RuntimeError('Unexpected original static spring layout')
        g=Graph(root,'FatSliding')
        original_node=g.node('FGetFleshAssetDataflowNode','UnchangedNativeParticles',FleshAsset=source['flesh'])
        serial=iter(range(1000))
        def append(left,right):
            node=g.node('FDataflowMakeArrayNode','Join'+str(next(serial)))
            g.wire(left,node,'Array','Elements[0]');g.wire(right,node,'Array','Elements[1]')
            return node
        def repeated(value,count):
            literal=g.node('FMakeLiteralBoolDataflowNode_v2','Bool'+str(next(serial)),Bool=value)
            power=g.node('FDataflowConvertToArrayNode','One'+str(next(serial)))
            g.wire(literal,power,'Bool','Element')
            result=None
            while count:
                if count&1:result=power if result is None else append(result,power)
                count//=2
                if count:power=append(power,power)
            return result
        mask_node=None
        for value,run in itertools.groupby(mask.tolist()):
            part=repeated(value,len(list(run)))
            mask_node=part if mask_node is None else append(mask_node,part)
        change=g.node('FSetCollectionAttributeDataTypedDataflowNode','AllowFatTriangleSliding',
            GroupName='Dataflow_EStandardGroupNameEnum_Custom',CustomGroupName='PositionTargets',AttrName='IsAnisotropic')
        g.wire(original_node,change,'Output');g.wire(mask_node,change,'Array','BoolAttributeData')
        asset=g.save('FatSliding',change)
        asset.set_editor_property('skeletal_mesh',original.get_editor_property('skeletal_mesh'))
        asset.set_editor_property('target_deformation_skeleton',None)
        if not unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False):
            raise RuntimeError('Cannot save owned sliding control')
        current=NativeCollection(file_record(asset)['path'])
        if not np.array_equal(current.read('PositionTargets','IsAnisotropic',6,dtype='u1').ravel(),mask):
            raise RuntimeError('The native Fat spring flag mask did not match')
        for group,attribute,kind,columns,dtype,nested in [
            ('Vertices','Vertex',1,3,'<f4',False),('Tetrahedral','Tetrahedron',33,4,'<i4',False),
            *[('Vertices',key,9,1,'<f4',False) for key in ('Mass','KinematicWeight','Stiffness','Incompressibility','Inflation')],
            ('PositionTargets','Stiffness',9,1,'<f4',False),('PositionTargets','IsZeroRestLength',6,1,'u1',False),
            *[('PositionTargets',key,kind,1,dtype,True) for key,kind,dtype in
              [('SourceIndex',37,'<i4'),('TargetIndex',37,'<i4'),('SourceWeights',38,'<f4'),('TargetWeights',38,'<f4')]]]:
            a,b=(reader.read(group,attribute,kind,columns,dtype,nested) for reader in (previous,current))
            if nested:
                same=len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b))
            else:same=np.array_equal(a,b)
            if not same:raise RuntimeError('The one-property control changed '+group+'.'+attribute)
        source=dict(source,flesh=asset.get_path_name(),diagnostic_change='Only 4880 Fat point-triangle springs allow sliding; all 11953 other flags unchanged')
    body.set_rest_collection(unreal.load_asset(source['flesh']))
    solver=unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0].get_editor_property('solver_component')
    constraints=solver.get_editor_property('solver_constraints')
    gs=constraints.get_editor_property('gauss_seidel_constraints')
    if variant=='NoDynamicSprings':
        gs.set_editor_property('enable_dynamic_springs',False)
    elif variant=='NoSOR':
        gs.set_editor_property('use_sor',False)
    constraints.set_editor_property('gauss_seidel_constraints',gs)
    solver.set_editor_property('solver_constraints',constraints)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,level):
        raise RuntimeError('Cannot save native control configuration')
    api=_NativeTrainingAPI()
    settings={key:api.property_text(solver,key) for key in ('SolverConstraints','SolverTiming','SolverEvolution')}
    # Property text omits zero-valued fields. Record the actual contact flags
    # explicitly; EnableDynamicSprings alone does not enable any collision mode.
    collision=gs.get_editor_property('spring_collision')
    repulsion=gs.get_editor_property('sphere_repulsion')
    settings['explicit_switches']={
        'dynamic_springs':bool(gs.get_editor_property('enable_dynamic_springs')),
        'inter_component_contacts':bool(collision.get_editor_property('do_spring_collision')),
        'in_component_contacts':bool(collision.get_editor_property('InComponentSpringCollision').get_editor_property('bDoInComponentSpringCollision')),
        'collision_radius':float(collision.get_editor_property('collision_search_radius')),
        'sphere_repulsion':bool(repulsion.get_editor_property('do_sphere_repulsion')),
        'sphere_radius':float(repulsion.get_editor_property('sphere_repulsion_radius')),
        'use_sor':bool(gs.get_editor_property('use_sor')),
        'omega_sor':float(gs.get_editor_property('OmegaSOR'))}
    write(directory,'coupled.json',source)
    write(directory,'rig.json',json.loads((DATA/'attachments-bound/rig.json').read_text()))
    write(directory,'protected-inputs.json',before)
    write(directory,'control.json',{'variant':variant,'settings':settings,
        'flesh_record':file_record(body.get_rest_collection()),'geometry_changed':False,
        'attachment_model_changed':variant=='FatSliding',
        'geometry_accepted':False,'production_cache_allowed':False,'ml_training_allowed':False})
    import emil_tutorial_interactive_dataset as pipeline
    pipeline.stop();pipeline=importlib.reload(pipeline)
    pipeline.ROOT,pipeline.DATA,pipeline.LEVEL=root,directory,level
    pipeline.ANIMATION=root+'/A_NativeInversionProbe'
    pipeline.BENCH_ANIMATION=root+'/A_NativeInversionBenchmark'
    pipeline.POSE_STEP_DEGREES=2.
    pipeline.REVIEW_HOLD=False
    pipeline.write=lambda name,value:write(directory,name,value)
    pipeline.plan=lambda benchmark=False:[{'angle_deg':q,'activations':[0.,0.,0.]} for q in (75.,142.4,160.)]
    RESULT=pipeline.start(False)
    pipeline.REPORT['diagnostic_control']={'variant':variant,'native_settings':settings,
        'geometry_accepted':False,'production_cache_allowed':False,'ml_training_allowed':False}
    pipeline.save()
    assert_protected(before)
elif action=='finalize':
    editor_only()
    report=json.loads((directory/'dataset/report.json').read_text())
    if not report.get('finished') or not report.get('ok'):
        raise RuntimeError('Only a completed converged native control can be finalized')
    import emil_tutorial_interactive_cache as pipeline
    pipeline=importlib.reload(pipeline)
    pipeline.ROOT,pipeline.DATA,pipeline.LEVEL=root,directory,level
    pipeline.MANIFEST=directory/'cache.json'
    result=pipeline.finalize(expected_solver_timing=(5,20))
    result.update(diagnostic_only=True,geometry_accepted=False,ml_training_allowed=False)
    write(directory,'cache.json',result)
    unreal.load_module('ChaosCachingUSD')
    from pxr import Usd,Tf
    import numpy as np
    Tf.Type.FindByName('UEUsdGeomTetMesh')
    stage=Usd.Stage.Open(result['training_usd']['usd_path'])
    prim=next(p for p in stage.Traverse() if p.HasAttribute('tetVertexIndices'))
    attr=prim.GetAttribute('points')
    report=json.loads((directory/'dataset/report.json').read_text())
    np.savez_compressed(directory/'native-particles.npz',
        rest=np.asarray(attr.Get(Usd.TimeCode.Default()),dtype=np.float32),
        positions=np.asarray([np.asarray(attr.Get(t),dtype=np.float32) for t in attr.GetTimeSamples()[:len(report['states'])]]),
        tet=np.asarray(prim.GetAttribute('tetVertexIndices').Get(),dtype=np.int32),
        faces=np.asarray(prim.GetAttribute('faceVertexIndices').Get(),dtype=np.int32).reshape(-1,3))
    assert_protected(json.loads((directory/'protected-inputs.json').read_text()))
    RESULT={'finalized_native_states':len(report['states']),'directory':str(directory),
        'geometry_accepted':False,'ml_training_allowed':False}
else:
    raise RuntimeError('Unknown diagnostic action')
