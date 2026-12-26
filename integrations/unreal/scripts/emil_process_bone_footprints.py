"""Rebuild real native anchors and fiber fields from measured bone footprints."""

import json
from pathlib import Path

import numpy as np
import unreal

from emil_flesh import Graph
from emil_process_source_audit import source_file


def prepare(guided=False):
    from emil_process_muscles import ROOT, BONES, CURVES, store, native_scene
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.emil_attachment_plan import hard_pin_sweep
    project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    folder = project/'myo-rig-process/muscles'
    original = json.loads((folder/'attachments.json').read_text(encoding='utf-8'))
    active = json.loads((folder/'active.json').read_text(encoding='utf-8'))
    key = 'bone-footprints-guided' if guided else 'bone-footprints'
    suffix = 'BoneFootprintsGuided' if guided else 'BoneFootprints'
    name = 'SourceBoneFootprintsGuided' if guided else 'SourceBoneFootprints'
    plan = json.loads((folder/(key+'-plan.json')).read_text(encoding='utf-8'))
    transition = json.loads((folder/'source-transition-plan.json').read_text(encoding='utf-8'))
    if source_file(original['flesh'].split('.')[0]) != plan['source'] or plan['source'] != original['derived_file']:
        raise RuntimeError('The footprint plan has a different native rest input')
    if source_file(BONES) != plan['bones']:
        raise RuntimeError('The anatomical bone surface used for footprint distances changed')
    checkpoint = folder/(key+'.json')
    scene_path = folder/('scene'+suffix+'.json')
    if checkpoint.exists():
        frozen = json.loads(checkpoint.read_text(encoding='utf-8'))
        if frozen['bone_footprints'] != plan or frozen['derived_file'] != source_file(frozen['flesh'].split('.')[0]):
            raise RuntimeError('The frozen footprint checkpoint changed; author a new named revision')
        scene = json.loads(scene_path.read_text(encoding='utf-8'))
        if scene['active']['derived_file'] != frozen['derived_file']:
            raise RuntimeError('The frozen footprint scene belongs to another native asset')
        return scene
    old = NativeCollection(plan['source']['path'])
    rest = old.read('Vertices', 'Vertex', 1, 3)
    fixed = old.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    counts = [g['VertexCount'] for g in active['native_audit']['geometries']]
    group = np.searchsorted(np.cumsum(counts), np.arange(len(rest)), side='right')
    new_fixed = fixed.copy()
    active_groups = {r['geometry'] for r in plan['regions']}
    new_fixed[np.isin(group, list(active_groups))] = False
    new_fixed[transition['release_indices']] = False
    before_binding = new_fixed.copy()
    for row in plan['regions']:
        new_fixed[row['indices']] = True
    graph = Graph(ROOT+'/'+suffix, name)
    seed = graph.node('FGetFleshAssetDataflowNode', 'FrozenPassiveAttachmentRig', FleshAsset=original['flesh'])
    # Native binding retains existing kinematic weights. Free the old active
    # anchors first; setting the desired final mask here would preserve an old
    # wrong bone on a reselected particle instead of rebinding it.
    delta = before_binding.astype(float)-fixed
    free = graph.node('FDataflowCollectionAddScalarVertexPropertyNode', 'ExplicitCompatibleFootprints',
        Name='KinematicWeight', TargetGroup='(Name="Vertices")', OverrideType='AddDifference',
        VertexWeights='('+','.join(map(str, delta.tolist()))+')')
    graph.wire(seed, free, 'Output')
    last = free
    for row in plan['regions']:
        label = row['muscle']+row['cap']
        select = graph.node('FCollectionVertexSelectionCustomDataflowNode', label+'Region',
            VertexIndicies=' '.join(map(str, row['indices'])))
        graph.wire(last, select)
        driver = ROOT+'/AttachmentDrivers/SK_AttachmentWeightSurface_'+row['bone']
        bind = graph.node('FSetFleshBonePositionTargetBindingDataflowNode_v2', label+'RigidGroup',
            SkeletalMeshIn=driver, SearchRadius=12., SkeletalBindingMode='Dataflow_SkeletalBinding_Kinematic')
        graph.wire(last, bind)
        graph.wire(select, bind, 'VertexSelection', 'VertexSelection')
        last = bind
    bulk = graph.node('FDataflowCollectionAddScalarVertexPropertyNode', 'SameNearIncompressibleMaterial',
        Name='Incompressibility', TargetGroup='(Name="Vertices")', OverrideType='ReplaceAll',
        VertexWeights='('+','.join(['0.49']*len(rest))+')')
    graph.wire(last, bulk)
    selections = {}
    for cap in ('Origin', 'Insertion'):
        choose = graph.node('FCollectionVertexSelectionCustomDataflowNode', 'SourceBone'+cap,
            VertexIndicies=' '.join(str(i) for r in plan['regions'] if r['cap'] == cap for i in r['indices']))
        graph.wire(bulk, choose)
        convert = graph.node('FSelectionToVertexListDataflowNode', cap+'Indices')
        graph.wire(choose, convert, 'VertexSelection', 'VertexSelection')
        selections[cap] = convert
    field = graph.node('FComputeFiberFieldNode', 'RecomputedNativeFiberField', MaxIterations=500)
    activation = graph.node('FComputeMuscleActivationDataNode_v2', 'FiveRecomputedMuscles')
    graph.wire(bulk, field)
    graph.wire(field, activation)
    for cap, node in selections.items():
        graph.wire(node, field, 'VertexList', cap+'Indices')
        graph.wire(node, activation, 'VertexList', cap+'IndicesIn')
    parameters = graph.node('FSetMuscleActivationParameterNode', 'NativeDefaultContraction')
    graph.wire(activation, parameters)
    read = graph.node('FReadSkeletalMeshCurvesDataflowNode', 'SamePhysicalActivationChannels',
        SkeletalMesh=active['driver'], CurveMuscleNameArray='('+','.join(
            '(CurveName="'+curve+'",MuscleName="'+muscle+'")' for curve, muscle in active['curve_muscles'])+')')
    graph.wire(parameters, read)
    asset = graph.save(name, read)
    asset.set_editor_property('skeletal_mesh', unreal.load_asset(active['driver']))
    asset.set_editor_property('target_deformation_skeleton', None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    record = source_file(asset.get_path_name().split('.')[0])
    after = NativeCollection(record['path'])
    if not np.array_equal(after.read('Vertices', 'KinematicWeight', 9).ravel() == 1., new_fixed):
        raise RuntimeError('Native hard anchors differ from the measured plan')
    names = [b['name'] for b in active['rig']['reference']]
    bb = after.read('Vertices', 'BoneIndices', 37, dtype='<i4', nested=True)
    ww = after.read('Vertices', 'BoneWeights', 38, nested=True)
    for row in plan['regions']:
        if any(list(bb[i]) != [names.index(row['bone'])] or not np.allclose(ww[i], [1.]) for i in row['indices']):
            raise RuntimeError('An endpoint is attached to the wrong rigid group')
    for group_name, name, kind, columns, dtype in (
            ('Vertices', 'Vertex', 1, 3, '<f4'), ('Faces', 'Indices', 2, 3, '<i4'),
            ('Tetrahedral', 'Tetrahedron', 33, 4, '<i4'), ('Vertices', 'Mass', 9, 1, '<f4'),
            ('Vertices', 'Stiffness', 9, 1, '<f4'), ('PositionTargets', 'Stiffness', 9, 1, '<f4')):
        if not np.array_equal(old.read(group_name, name, kind, columns, dtype), after.read(group_name, name, kind, columns, dtype)):
            raise RuntimeError('Footprint authoring changed frozen '+group_name+'.'+name)
    if after.read('MuscleActivation', 'GeometryGroupIndex', 5, dtype='<i4').ravel().tolist() != sorted(active_groups):
        raise RuntimeError('Recomputed native activation groups are incomplete')
    preflight = hard_pin_sweep(after, active['rig'])
    store(key+'-preflight', preflight)
    if not preflight['passed']:
        raise RuntimeError('Measured bone footprints prescribe inverted hard cells')
    info = dict(active, flesh=asset.get_path_name(), derived_file=record, source_file=plan['source'],
        regions=plan['regions'], bone_footprints=plan, hard_pins=int(new_fixed.sum()),
        control='Original particles and tet topology; bone-proximity endpoints and freshly recomputed native fibers. Same material/fascia, no anatomical accuracy claim.')
    store(key, info)
    rest_angle = np.degrees(active['rig']['mapping']['rest_flexion_rad'])
    states = [dict(angle_deg=float(q), activations=list(a)) for q, a in (
        (rest_angle, (0,0,0,0,0)), (75., (0,0,0,0,0)), (120., (0,0,0,0,0)),
        (142.4, (0,0,0,0,0)), (160., (0,0,0,0,0)), (160., (1,0,0,0,0)),
        (160., (0,0,0,0,0)), (75., (0,0,0,0,0)), (75., (1,0,0,0,0)),
        (75., (0,0,0,0,0)), (75., (1,1,1,1,1)), (75., (0,0,0,0,0)))]
    return native_scene(info, suffix=suffix, states=states, contact=False, use_sor=True, bone_colliders=guided)


def bone_contact():
    """Keep the frozen measured anchors; isolate external bone collision."""
    from emil_process_muscles import native_scene
    original = prepare()
    return native_scene(original['active'], suffix='BoneFootprintsBones', states=original['states'],
        contact=False, use_sor=True, bone_colliders=True)


def corrected_bone_contact(fitted=False,merged=False):
    """Same frozen guided rig; explicit source-frame collider socket offsets."""
    from emil_process_muscles import native_scene
    original=prepare(True)
    suffix='FootprintCollidersMerged' if merged else ('FootprintCollidersFitted' if fitted else 'FootprintCollidersV2')
    return native_scene(original['active'],suffix=suffix,states=original['states'],
        contact=False,use_sor=True,bone_colliders='merged' if merged else ('batched' if fitted else True))


def corrected_sliding_contact():
    """Existing normal-gap fascia control, now with validated bone frames/proxies."""
    from emil_process_muscles import native_scene
    from scripts.analyze_emil_inversions import NativeCollection
    original=prepare(True)
    folder=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    record=json.loads((folder/'footprint-sliding.json').read_text(encoding='utf-8'))
    if record['source_file']!=original['active']['derived_file']:
        raise RuntimeError('The sliding control does not belong to the current guided rig')
    if source_file(record['flesh'].split('.')[0])!=record['derived_file']:
        raise RuntimeError('The frozen sliding control changed')
    native=NativeCollection(record['derived_file']['path'])
    flags=native.read('PositionTargets','IsAnisotropic',6,dtype='u1').ravel()
    if len(flags)!=11908 or not flags.all():
        raise RuntimeError('Expected the verified normal-gap fascia control')
    return native_scene(record,suffix='FootprintSlidingMerged',states=original['states'],
        contact=False,use_sor=True,bone_colliders='merged')
