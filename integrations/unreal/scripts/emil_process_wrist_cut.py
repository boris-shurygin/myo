"""Declare a rigid distal continuation for cropped forearm tendon surfaces."""

import json
from pathlib import Path

import numpy as np
import unreal

from emil_flesh import Graph
from emil_process_source_audit import source_file


def reference_contact(*,projection_passes=1,relaxation=1.,contact_passes=1):
    """Test the complete boundary conditions with GIA before any flexion."""
    from emil_process_muscles import native_scene
    folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    scene=json.loads((folder/'sceneWristCutBoundary.json').read_text(encoding='utf-8'))
    info=scene['active']
    if source_file(info['flesh'].split('.')[0])!=info['derived_file']:
        raise RuntimeError('The wrist-cut collection changed')
    suffix='WristCutGIAReference' if projection_passes==1 else 'WristCutGIAReferenceMulti'
    if relaxation!=1.:
        if projection_passes!=1 or relaxation!=.5:
            raise ValueError('Keep named controls isolated: half contact uses one volume pass')
        suffix='WristCutGIAReferenceHalf'
    if contact_passes!=1:
        if projection_passes not in (1,8) or relaxation!=1. or contact_passes!=32:
            raise ValueError('Contact32 controls use explicit floor1/8 and default relaxation')
        suffix='WristCutGIAReferenceContact32'+('Volume8' if projection_passes==8 else '')
    return native_scene(info,suffix=suffix,states=scene['states'][:1],
        contact=False,use_sor=False,bone_colliders='fields',minimum_volume_j=.2,
        surface_contact_cm=.02,ramp_angle_deg=.25,surface_contact_gia=True,
        minimum_volume_passes=projection_passes,surface_contact_relaxation=relaxation,
        surface_contact_passes=contact_passes)


def prepare():
    from emil_process_muscles import ROOT,store,native_scene
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.emil_attachment_plan import hard_pin_sweep
    folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    scene=json.loads((folder/'scenePassiveOriginsMinVolumeIsotropic.json').read_text(encoding='utf-8'))
    info=scene['active'];plan=json.loads((folder/'wrist-cut-plan.json').read_text(encoding='utf-8'))
    if plan['native_source']!=info['derived_file'] or source_file(info['flesh'].split('.')[0])!=info['derived_file']:
        raise RuntimeError('The declared wrist-cut boundary source changed')
    indices=sorted(i for r in plan['regions'] for i in r['indices'])
    native=NativeCollection(info['derived_file']['path'])
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    if fixed[indices].any() or len(indices)!=len(set(indices)):
        raise RuntimeError('A cropped wrist endpoint is already bound')
    graph=Graph(ROOT+'/WristCutBoundary','RigidWristContinuation')
    seed=graph.node('FGetFleshAssetDataflowNode','FrozenPassiveOrigins',FleshAsset=info['flesh'])
    select=graph.node('FCollectionVertexSelectionCustomDataflowNode','DeclaredWristCut',
        VertexIndicies=' '.join(map(str,indices)))
    graph.wire(seed,select,'Output')
    bind=graph.node('FSetFleshBonePositionTargetBindingDataflowNode_v2','FixedContinuationAtWrist',
        SkeletalMeshIn=ROOT+'/AttachmentDrivers/SK_AttachmentWeightSurface_ulna_r',
        SearchRadius=12.,SkeletalBindingMode='Dataflow_SkeletalBinding_Kinematic')
    graph.wire(seed,bind,'Output');graph.wire(select,bind,'VertexSelection','VertexSelection')
    asset=graph.save('WristCutBoundary',bind)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(info['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    record=source_file(asset.get_path_name().split('.')[0]);after=NativeCollection(record['path'])
    expected=fixed.copy();expected[indices]=True
    if not np.array_equal(after.read('Vertices','KinematicWeight',9).ravel()==1.,expected):
        raise RuntimeError('The wrist-cut constraint mask differs')
    reference=info['rig']['reference'];ulna=next(i for i,b in enumerate(reference) if b['name']=='ulna_r')
    bb=after.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    ww=after.read('Vertices','BoneWeights',38,nested=True)
    if any(bb[i].tolist()!=[ulna] or not np.allclose(ww[i],[1.],rtol=0,atol=1e-6) for i in indices):
        raise RuntimeError('A wrist-cut point has the wrong rigid frame')
    checks=[('Vertices','Vertex',1,3,'<f4',False),('Faces','Indices',2,3,'<i4',False),
        ('Tetrahedral','Tetrahedron',33,4,'<i4',False)]
    checks += [('Vertices',name,9,1,'<f4',False) for name in ('Mass','Stiffness','Incompressibility','Inflation')]
    checks += [('PositionTargets',name,kind,1,dtype,nested) for name,kind,dtype,nested in
        (('Stiffness',9,'<f4',False),('IsAnisotropic',6,'u1',False),('IsZeroRestLength',6,'u1',False),
         ('SourceIndex',37,'<i4',True),('TargetIndex',37,'<i4',True),
         ('SourceWeights',38,'<f4',True),('TargetWeights',38,'<f4',True))]
    checks += [('MuscleActivation','GeometryGroupIndex',5,1,'<i4',False)]
    for args in checks:
        a,b=[n.read(*args) for n in (native,after)]
        same=len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:raise RuntimeError('Wrist boundary changed '+args[0]+'.'+args[1])
    before_bb=native.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    before_ww=native.read('Vertices','BoneWeights',38,nested=True)
    keep=np.ones(len(fixed),dtype=bool);keep[indices]=False
    if any(not np.array_equal(before_bb[i],bb[i]) or not np.array_equal(before_ww[i],ww[i]) for i in np.flatnonzero(keep)):
        raise RuntimeError('The wrist continuation changed another attachment')
    preflight=hard_pin_sweep(after,info['rig']);store('wrist-cut-preflight',preflight)
    if not preflight['passed']:raise RuntimeError('The wrist cut prescribes inverted hard cells')
    result=dict(info,flesh=asset.get_path_name(),derived_file=record,source_file=info['derived_file'],
        hard_pins=int(expected.sum()),wrist_cut_boundary=plan)
    store('wrist-cut-boundary',result)
    return native_scene(result,suffix='WristCutBoundary',states=scene['states'],
        contact=False,use_sor=False,bone_colliders='fields',minimum_volume_j=.2)
