"""Explicit humeral footprint control for passive forearm volumes.

These are our authoring assignments, not attachment labels shipped by Epic.
No bad-tetrahedron index or pose-dependent geometry correction is used.
"""

import json
from pathlib import Path

import numpy as np
import unreal

from emil_flesh import Graph
from emil_process_source_audit import source_file

# Forearm components spanning the distal humerus and forearm in the original
# source anatomy. Names remain source IDs until anatomical labels are verified.
HUMERAL_ORIGINS=(78,79,80,81,82,85,86,87,92,93,94)


def no_sor():
    """Same frozen normal-gap rig; isolate numerical over-relaxation."""
    from emil_process_muscles import native_scene
    folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    scene=json.loads((folder/'scenePassiveOriginsSliding.json').read_text(encoding='utf-8'))
    info=scene['active']
    if source_file(info['flesh'].split('.')[0])!=info['derived_file']:
        raise RuntimeError('The numerical control source changed')
    return native_scene(info,suffix='PassiveOriginsNoSOR',states=scene['states'],
        contact=False,use_sor=False,bone_colliders='fields')


def minimum_volume(*, use_sor=True, sliding=True):
    """Add the solver inequality to a fingerprinted passive-origin rig."""
    from emil_process_muscles import native_scene
    folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    name='scenePassiveOriginsSliding.json' if sliding else 'scenePassiveHumeralOrigins.json'
    scene=json.loads((folder/name).read_text(encoding='utf-8'))
    info=scene['active']
    if source_file(info['flesh'].split('.')[0])!=info['derived_file']:
        raise RuntimeError('The minimum-volume control source changed')
    if not sliding and use_sor:
        raise ValueError('The isotropic control currently isolates fascia with SOR disabled')
    suffix=('PassiveOriginsMinVolume' if use_sor else 'PassiveOriginsMinVolumeNoSOR') if sliding else 'PassiveOriginsMinVolumeIsotropic'
    return native_scene(info,suffix=suffix,states=scene['states'],
        contact=False,use_sor=use_sor,bone_colliders='fields',minimum_volume_j=.2)


def surface_contact(*,gia=False):
    """Native PBD contacts plus the verified volume inequality; no geometry edits."""
    from emil_process_muscles import native_scene
    folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    scene=json.loads((folder/'scenePassiveOriginsMinVolumeIsotropic.json').read_text(encoding='utf-8'))
    info=scene['active']
    if source_file(info['flesh'].split('.')[0])!=info['derived_file']:
        raise RuntimeError('The surface-contact control source changed')
    return native_scene(info,suffix='PassiveOriginsSurfaceContactGIA' if gia else 'PassiveOriginsSurfaceContact',states=scene['states'],
        contact=False,use_sor=False,bone_colliders='fields',minimum_volume_j=.2,
        surface_contact_cm=.02,ramp_angle_deg=.25,surface_contact_gia=gia)


def prepare():
    from emil_process_muscles import ROOT,store,native_scene
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.emil_attachment_plan import hard_pin_sweep
    folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    baseline=json.loads((folder/'sceneFootprintBoneFields.json').read_text(encoding='utf-8'))
    info=baseline['active']
    audit=json.loads((folder/'passive-anchor-audit.json').read_text(encoding='utf-8'))
    if audit['native_source']!=info['derived_file'] or source_file(info['flesh'].split('.')[0])!=info['derived_file']:
        raise RuntimeError('The passive footprint audit belongs to another native source')
    rows=[r for r in audit['rows'] if r['source_component'] in HUMERAL_ORIGINS]
    if len(rows)!=len(HUMERAL_ORIGINS):raise RuntimeError('Missing explicit source-component assignment')
    indices=sorted(i for r in rows for i in r['near_original_humerus']['indices'])
    if len(indices)!=len(set(indices)) or any(not r['near_original_humerus']['count'] for r in rows):
        raise RuntimeError('Unsupported or competing passive humeral footprints')
    for r in rows:
        if r['near_original_humerus']['already_hard_count']:
            raise RuntimeError('Inspect existing bindings before replacing a rigid group')
    key='passive-humeral-origins';checkpoint=folder/(key+'.json')
    if checkpoint.exists():
        frozen=json.loads(checkpoint.read_text(encoding='utf-8'))
        if frozen['passive_origins']['audit']!=audit or source_file(frozen['flesh'].split('.')[0])!=frozen['derived_file']:
            raise RuntimeError('The frozen passive-origin checkpoint changed')
        return native_scene(frozen,suffix='PassiveHumeralOrigins',states=baseline['states'],
            contact=False,use_sor=True,bone_colliders='fields')
    native=NativeCollection(info['derived_file']['path'])
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    graph=Graph(ROOT+'/PassiveHumeralOrigins','PassiveHumeralOrigins')
    seed=graph.node('FGetFleshAssetDataflowNode','FrozenGuidedActiveRig',FleshAsset=info['flesh'])
    select=graph.node('FCollectionVertexSelectionCustomDataflowNode','ExplicitPassiveHumeralFootprints',
        VertexIndicies=' '.join(map(str,indices)))
    graph.wire(seed,select,'Output')
    bind=graph.node('FSetFleshBonePositionTargetBindingDataflowNode_v2','OriginalHumerusAttachment',
        SkeletalMeshIn=ROOT+'/AttachmentDrivers/SK_AttachmentWeightSurface_humerus_r',
        SearchRadius=12.,SkeletalBindingMode='Dataflow_SkeletalBinding_Kinematic')
    graph.wire(seed,bind,'Output');graph.wire(select,bind,'VertexSelection','VertexSelection')
    asset=graph.save('PassiveHumeralOrigins',bind)
    asset.set_editor_property('skeletal_mesh',unreal.load_asset(info['driver']))
    asset.set_editor_property('target_deformation_skeleton',None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    record=source_file(asset.get_path_name().split('.')[0]);after=NativeCollection(record['path'])
    expected=fixed.copy();expected[indices]=True
    if not np.array_equal(after.read('Vertices','KinematicWeight',9).ravel()==1.,expected):
        raise RuntimeError('The explicit passive anchor mask differs')
    reference=info['rig']['reference'];humerus=next(i for i,b in enumerate(reference) if b['name']=='humerus_r')
    bb=after.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    ww=after.read('Vertices','BoneWeights',38,nested=True)
    if any(bb[i].tolist()!=[humerus] or not np.allclose(ww[i],[1.],rtol=0,atol=1e-6) for i in indices):
        raise RuntimeError('A passive footprint is attached to the wrong bone')
    # Native binding is allowed to change only the selected kinematic bindings.
    for group,name,kind,columns,dtype,nested in (
        ('Vertices','Vertex',1,3,'<f4',False),('Faces','Indices',2,3,'<i4',False),
        ('Tetrahedral','Tetrahedron',33,4,'<i4',False),
        *[('Vertices',n,9,1,'<f4',False) for n in ('Mass','Stiffness','Incompressibility','Inflation')],
        *[('PositionTargets',n,k,1,d,False) for n,k,d in
            (('Stiffness',9,'<f4'),('IsAnisotropic',6,'u1'),('IsZeroRestLength',6,'u1'))],
        ('MuscleActivation','GeometryGroupIndex',5,1,'<i4',False)):
        if not np.array_equal(native.read(group,name,kind,columns,dtype,nested),after.read(group,name,kind,columns,dtype,nested)):
            raise RuntimeError('Passive binding changed '+group+'.'+name)
    before_bb=native.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    before_ww=native.read('Vertices','BoneWeights',38,nested=True)
    keep=np.ones(len(fixed),dtype=bool);keep[indices]=False
    if any(not np.array_equal(before_bb[i],bb[i]) or not np.array_equal(before_ww[i],ww[i]) for i in np.flatnonzero(keep)):
        raise RuntimeError('Passive binding changed an unselected bone binding')
    preflight=hard_pin_sweep(after,info['rig']);store(key+'-preflight',preflight)
    if not preflight['passed']:raise RuntimeError('The passive footprints prescribe inverted hard cells')
    result=dict(info,flesh=asset.get_path_name(),derived_file=record,source_file=info['derived_file'],
        hard_pins=int(expected.sum()),passive_origins={'audit':audit,'source_components':HUMERAL_ORIGINS,
            'indices':indices,'bone':'humerus_r','count':len(indices),'anatomical_origin_verified':False,
            'scope':'Explicit authored humeral origin hypothesis, <=0.4cm to original bone triangles. '
                    'No vertex motion, retetrahedralization, source-weight-as-anatomy or bad-cell whitelist.'})
    store(key,result)
    return native_scene(result,suffix='PassiveHumeralOrigins',states=baseline['states'],
        contact=False,use_sor=True,bone_colliders='fields')
