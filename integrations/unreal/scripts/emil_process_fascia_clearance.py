"""Disable our radius-created fascia springs whose rest chords cross bone."""

import hashlib
import json
from pathlib import Path

import numpy as np
import unreal

from emil_flesh import Graph
from emil_process_source_audit import source_file


def prepare():
    from emil_process_muscles import ROOT, BONES, native_scene, store
    from scripts.analyze_emil_inversions import NativeCollection
    folder = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    baseline = json.loads((folder/'sceneWristCutBoundary.json').read_text(encoding='utf-8'))
    info = baseline['active']
    plan = json.loads((folder/'fascia-bone-clearance.json').read_text(encoding='utf-8'))
    if plan['native_source'] != info['derived_file'] or source_file(info['flesh'].split('.')[0]) != info['derived_file']:
        raise RuntimeError('Fascia clearance belongs to another frozen muscle collection')
    if source_file(BONES) != plan['bone_source'] or hashlib.sha256((folder/'bone-reference-surfaces.npz').read_bytes()).hexdigest() != plan['bone_archive_sha256']:
        raise RuntimeError('The bone surfaces used to reject fascia chords changed')
    selected = sorted({r['spring'] for b in plan['bones'] for r in b['crossings'] if r['bone_chord_cm'] > .01})
    if not selected or not any(r['free_involved'] and r['bone_chord_cm'] > .01 for b in plan['bones'] for r in b['crossings']):
        raise RuntimeError('No supported free-tissue bone-crossing fascia links')
    checkpoint = folder/'bone-visible-fascia.json'
    if checkpoint.exists():
        result = json.loads(checkpoint.read_text(encoding='utf-8'))
        if result['fascia_bone_clearance'] != plan or source_file(result['flesh'].split('.')[0]) != result['derived_file']:
            raise RuntimeError('The frozen fascia-clearance revision changed')
    else:
        old = NativeCollection(info['derived_file']['path'])
        expected = old.read('PositionTargets', 'Stiffness', 9).ravel().copy()
        expected[selected] = 0.
        factors = np.ones(len(expected), dtype=np.float32)
        factors[selected] = 0.
        # The rejected first graph has an old terminal topology. Keep it as
        # evidence and author this typed-array revision on a fresh small graph.
        graph = Graph(ROOT+'/BoneVisibleFasciaV2', 'BoneVisibleFasciaV2')
        seed = graph.node('FGetFleshAssetDataflowNode', 'FrozenWristBoundary', FleshAsset=info['flesh'])
        mask = graph.node('FDataflowCollectionAddScalarVertexPropertyNode', 'DisableBoneCrossingFascia',
                          Name='MyoBoneVisibleMask', TargetGroup='(Name="PositionTargets")', OverrideType='ReplaceAll',
                          VertexWeights='('+','.join(str(float(v)) for v in factors)+')')
        graph.wire(seed, mask, 'Output')
        original_k = graph.node('FGetCollectionAttributeDataTypedDataflowNode', 'OriginalPhysicalStiffness',
                                GroupName='Dataflow_EStandardGroupNameEnum_Custom', CustomGroupName='PositionTargets', AttrName='Stiffness')
        read_mask = graph.node('FGetCollectionAttributeDataTypedDataflowNode', 'VisibilityMaskValues',
                               GroupName='Dataflow_EStandardGroupNameEnum_Custom', CustomGroupName='PositionTargets', AttrName='MyoBoneVisibleMask')
        graph.wire(seed, original_k, 'Output')
        graph.wire(mask, read_mask)
        scale = graph.node('FSumScalarFieldDataflowNode', 'ApplyGeometricVisibility',
                           Operation='Dataflow_FloatFieldOperationType_Multiply')
        graph.wire(original_k, scale, 'FloatAttributeData', 'FieldFloatLeft')
        graph.wire(read_mask, scale, 'FloatAttributeData', 'FieldFloatRight')
        write_k = graph.node('FSetCollectionAttributeDataTypedDataflowNode', 'PreservePhysicalStiffnessScale',
                             GroupName='Dataflow_EStandardGroupNameEnum_Custom', CustomGroupName='PositionTargets', AttrName='Stiffness')
        # Store only K into the original collection; the temporary0/1 mask
        # remains on its own Dataflow branch, outside the final physical asset.
        graph.wire(seed, write_k, 'Output')
        graph.wire(scale, write_k, 'FieldFloatResult', 'FloatAttributeData')
        asset = graph.save('BoneVisibleFasciaV2', write_k)
        asset.set_editor_property('skeletal_mesh', unreal.load_asset(info['driver']))
        asset.set_editor_property('target_deformation_skeleton', None)
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
        record = source_file(asset.get_path_name().split('.')[0])
        after = NativeCollection(record['path'])
        if not np.array_equal(after.read('PositionTargets', 'Stiffness', 9).ravel(), expected):
            raise RuntimeError('Native fascia stiffness differs from the geometric mask')
        checks = [('Vertices','Vertex',1,3,'<f4',False), ('Faces','Indices',2,3,'<i4',False),
                  ('Tetrahedral','Tetrahedron',33,4,'<i4',False)]
        checks += [('Vertices',name,9,1,'<f4',False) for name in ('Mass','Stiffness','Incompressibility','KinematicWeight','Inflation')]
        checks += [('Vertices',name,kind,1,dtype,True) for name,kind,dtype in
                   (('BoneIndices',37,'<i4'),('BoneWeights',38,'<f4'))]
        checks += [('PositionTargets',name,kind,1,dtype,nested) for name,kind,dtype,nested in
                   (('IsAnisotropic',6,'u1',False),('IsZeroRestLength',6,'u1',False),
                    ('SourceIndex',37,'<i4',True),('TargetIndex',37,'<i4',True),
                    ('SourceWeights',38,'<f4',True),('TargetWeights',38,'<f4',True))]
        checks += [('MuscleActivation','GeometryGroupIndex',5,1,'<i4',False)]
        for args in checks:
            a, b = [n.read(*args) for n in (old, after)]
            same = len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
            if not same:
                raise RuntimeError('Fascia clearance changed '+args[0]+'.'+args[1])
        result = dict(info, flesh=asset.get_path_name(), derived_file=record, source_file=info['derived_file'],
                      fascia_bone_clearance=plan, disabled_fascia_springs=selected,
                      fascia_disable_rule='Both rest endpoints outside original bone; straight chord through bone longer than0.01cm. Stiffness zero; no particle or tet edit.')
        store('bone-visible-fascia', result)
    return native_scene(result, suffix='BoneVisibleFasciaReference', states=baseline['states'][:1],
                        contact=False, use_sor=False, bone_colliders='fields', minimum_volume_j=.2,
                        surface_contact_cm=.02, surface_contact_gia=True)


def closed_solid_reference(volume_passes=1):
    """Keep the frozen cleared-fascia rig; replace only its inter-contact path.

    A smaller iteration batch keeps complete readback/resource monitoring
    responsive while the first unoptimized closest-solid implementation runs.
    Equilibrium budgets and comparisons count actual GS sweeps, not callbacks.
    """
    from emil_process_muscles import native_scene
    folder = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))/'myo-rig-process/muscles'
    baseline = json.loads((folder/'sceneBoneVisibleFasciaReference.json').read_text(encoding='utf-8'))
    info = baseline['active']
    if source_file(info['flesh'].split('.')[0]) != info['derived_file']:
        raise RuntimeError('The frozen cleared-fascia source changed')
    suffix='ClosedSolidReference' if volume_passes==1 else f'ClosedSolidReferenceVolume{volume_passes}'
    return native_scene(info, suffix=suffix, states=baseline['states'][:1],
                        contact=False, use_sor=False, bone_colliders='fields', minimum_volume_j=.2,
                        surface_contact_cm=.02, surface_contact_gia=True, closed_solid_contact=True,
                        solver_iterations=1,minimum_volume_passes=volume_passes)
