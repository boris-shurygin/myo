"""Finite read-only fixtures against the compiled public native Chaos API."""

import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import unreal

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(REPO/'.cache/unreal/python311'))
import numpy as np


def run():
    unreal.load_module('MyoFleshNative')
    api=unreal.EmilNativeChecks
    cube=[unreal.Vector(x,y,z) for x in (-1.,1.) for y in (-2.,2.) for z in (-3.,3.)]
    control=json.loads(api.convex_plane_audit(cube,[unreal.Vector(),unreal.Vector(2,0,0),unreal.Vector(1,0,0)],0))
    if not np.allclose(control['query_phi'],[-1,1,0],atol=1e-5,rtol=0):
        raise RuntimeError('Native convex fixture failed its analytic cube check')
    hessian=json.loads(api.contact_hessian_audit())
    for row in hessian['rows']:
        if abs(row['native_residual_derivative']-1000.)>1.:
            raise RuntimeError('The fixture residual differs from its analytic quadratic')
    hessian['consistent']=all(abs(r['native_Hzz']-r['native_residual_derivative'])<1. for r in hessian['rows'])
    # A separate material fixture uses the actual three-fixed/one-free BRA
    # failure, not a reconstruction from an old published surface snapshot.
    elastic_source=REPO/'.cache/unreal/rig-process-passive-origins-sliding-solve-01'
    elastic_report=json.loads((elastic_source/'native-solve.json').read_text(encoding='utf-8'))
    from scripts.analyze_emil_inversions import NativeCollection
    elastic_native=NativeCollection(elastic_report['native_source']['path'])
    if hashlib.sha256(elastic_native.path.read_bytes()).hexdigest()!=elastic_report['native_source']['sha256']:
        raise RuntimeError('The elastic fixture native source changed')
    elastic_rest=elastic_native.read('Vertices','Vertex',1,3)
    elastic_cell=elastic_native.read('Tetrahedral','Tetrahedron',33,4,'<i4')[42184]
    elastic_failed=np.load(elastic_source/'failed-particles.npy')
    elastic_rows=[];minimum_volume_rows=[]
    for label,points in [('rest',elastic_rest),('held75',np.load(elastic_source/'state-001-particles.npy')),('failed120',elastic_failed)]:
        row=json.loads(api.elastic_tet_audit([unreal.Vector(*p.tolist()) for p in elastic_rest[elastic_cell]],
            [unreal.Vector(*p.tolist()) for p in points[elastic_cell]],1))
        row['label']=label
        if 'error' in row or row['maximum_relative_error']>.01:
            raise RuntimeError('Native elastic Hessian disagrees with residual derivatives: '+str(row))
        elastic_rows.append(row)
        guard=json.loads(api.minimum_volume_fixture([unreal.Vector(*p.tolist()) for p in elastic_rest[elastic_cell]],
            [unreal.Vector(*p.tolist()) for p in points[elastic_cell]],1,.2))
        guard['label']=label
        if ('error' in guard or guard['fixed_point_error_cm']>1e-6 or
            guard['state']['minimum_current_J']<.1998 or
            (label!='failed120' and guard['free_movement_cm']>1e-6)):
            raise RuntimeError('The solver-side minimum-volume fixture failed: '+str(guard))
        minimum_volume_rows.append(guard)
    surface_contact=[]
    for pinned,relaxation,stable in ((False,1.,False),(True,1.,False),(False,.5,False),(True,.5,False),
                                   (False,1.,True),(True,1.,True)):
        contact=json.loads(api.surface_contact_fixture(pinned,relaxation,stable))
        contact['requested_stable_order']=stable
        if (contact.get('contacts',0)<1 or contact['minimum_gap_cm']<.0395 or
            contact['fixed_point_error_cm']>1e-6 or
            contact['interior_movement_cm']>1e-6 or
            (not pinned and contact['sum_displacement_cm']>1e-5) or contact['relaxation']!=relaxation):
            raise RuntimeError('Native PBD surface-contact fixture failed: '+str(contact))
        surface_contact.append(contact)
    surface_overlap=[]
    for reverse,gia in ((False,False),(False,True),(True,False),(True,True)):
        row=json.loads(api.surface_overlap_fixture(gia,reverse))
        row['requested_reverse_winding']=reverse
        surface_overlap.append(row)
    (Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'overlap-winding-fixture.json').write_text(
        json.dumps(surface_overlap,indent=2),encoding='utf-8')
    if (any(r['signed_outside_gap_cm']>=0 if not r['gia_requested'] else
            r['signed_outside_gap_cm']<.0395 or not r['gia_active'] for r in surface_overlap) or
        any(r['fixed_point_error_cm']>1e-6 for r in surface_overlap) or
        any((r['reference_boundary_signed_volume']<0)!=r['requested_reverse_winding'] for r in surface_overlap)):
        raise RuntimeError('Closed-volume repulsion direction fixture failed: '+str(surface_overlap))
    projection_source=Path(os.environ.get('MYO_NATIVE_PROJECTION_SOURCE',
        str(REPO/'.cache/unreal/rig-process-surface-contact-gia-solve-01'))).resolve()
    if not projection_source.is_relative_to(REPO/'.cache/unreal'):
        raise RuntimeError('Projection fixture requires an owned native diagnostic')
    projection_report=json.loads((projection_source/'native-solve.json').read_text(encoding='utf-8'))
    projection_native=NativeCollection(projection_report['native_source']['path'])
    if hashlib.sha256(projection_native.path.read_bytes()).hexdigest()!=projection_report['native_source']['sha256']:
        raise RuntimeError('The coupled projection fixture source changed')
    projection_rest=projection_native.read('Vertices','Vertex',1,3)
    projection_tets=projection_native.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    projection_failed=np.load(projection_source/'failed-particles.npy')
    projection_fixed=projection_native.read('Vertices','KinematicWeight',9).ravel()==1.
    projection_mass=projection_native.read('Vertices','Mass',9).ravel()
    if not np.isfinite(projection_mass).all() or (projection_mass<=0).any():
        raise RuntimeError('Unexpected mass in the coupled projection fixture')
    inverse=np.where(projection_fixed,0.,1./projection_mass)
    projection_rows=[]
    projection_partial=dict(source=projection_report['native_source'],
        snapshot=str(projection_source/'failed-particles.npy'),
        snapshot_sha256=hashlib.sha256((projection_source/'failed-particles.npy').read_bytes()).hexdigest(),
        rows=projection_rows,complete=False,geometry_accepted=False,
        scope='Native projection-only fixture on the real failed snapshot; no FEM equilibrium or production cache')
    projection_passes=tuple(int(p) for p in os.environ.get('MYO_NATIVE_PROJECTION_PASSES','1,2,8').split(','))
    if not projection_passes or tuple(sorted(set(projection_passes)))!=projection_passes or any(p<1 or p>64 for p in projection_passes):
        raise RuntimeError('Expected unique ascending native projection passes in1..64')
    for passes in projection_passes:
        row=json.loads(api.minimum_volume_mesh_fixture([unreal.Vector(*p.tolist()) for p in projection_rest],
            [unreal.Vector(*p.tolist()) for p in projection_failed],projection_tets.ravel().tolist(),inverse.tolist(),passes))
        projection_rows.append(row)
        # Preserve evidence even when a native check fails, rather than losing
        # the coupled response behind the top-level exception traceback.
        (Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'coupled-projection.json').write_text(
            json.dumps(projection_partial,indent=2),encoding='utf-8')
        if 'error' in row or row['fixed_point_error_cm']>1e-6:
            raise RuntimeError('Coupled volume projection fixture failed: '+str(row))
    if projection_rows[-1]['state']['minimum_current_J']<.1998:
        raise RuntimeError('The selected native projection budget did not recover the real failed snapshot: '+str(projection_rows))
    projection_partial['complete']=True
    (Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'coupled-projection.json').write_text(
        json.dumps(projection_partial,indent=2),encoding='utf-8')
    contact_source=REPO/'.cache/unreal/rig-process-wrist-contact-solve-02'
    contact_report=json.loads((contact_source/'native-solve.json').read_text(encoding='utf-8'))
    contact_native=NativeCollection(contact_report['native_source']['path'])
    if hashlib.sha256(contact_native.path.read_bytes()).hexdigest()!=contact_report['native_source']['sha256']:
        raise RuntimeError('The contact snapshot source changed')
    cr=contact_native.read('Vertices','Vertex',1,3)
    cf=contact_native.read('Faces','Indices',2,3,'<i4')
    cm=contact_native.read('Vertices','Mass',9).ravel()
    ck=contact_native.read('Vertices','KinematicWeight',9).ravel()==1.
    if not np.isfinite(cm).all() or (cm<=0).any():raise RuntimeError('Invalid native snapshot mass')
    with np.load(contact_source/'native-particles.npz') as data:
        if not np.array_equal(data['rest'],cr) or not np.array_equal(data['faces'],cf):
            raise RuntimeError('Contact snapshot topology changed')
        cp=data['positions'][-1]
    contact_snapshots=[]
    direction_probe=json.loads(api.surface_snapshot_fixture([unreal.Vector(*p.tolist()) for p in cr],
        [unreal.Vector(*p.tolist()) for p in cp],cf.ravel().tolist(),np.where(ck,0.,1./cm).tolist(),False,1,True))
    (Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'contact-directions.json').write_text(
        json.dumps(dict(source=contact_report['native_source'],snapshot=str(contact_source/'native-particles.npz'),
            native_probe=direction_probe,geometry_accepted=False,
            scope='Native contact deltas detected before projection on a positive-volume real snapshot; not FEM equilibrium'),indent=2),encoding='utf-8')
    if 'error' in direction_probe or direction_probe['fixed_point_error_cm']>1e-6:
        raise RuntimeError('Native contact direction probe failed: '+str(direction_probe))
    cg=np.searchsorted(np.cumsum([g['VertexCount'] for g in contact_report['scene']['active']['native_audit']['geometries']]),np.arange(len(cr)),side='right')
    volume_probe=json.loads(api.volume_surface_snapshot_fixture([unreal.Vector(*p.tolist()) for p in cr],
        [unreal.Vector(*p.tolist()) for p in cp],cf.ravel().tolist(),np.where(ck,0.,1./cm).tolist(),cg.tolist(),False,1))
    (Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'contact-directions-volume.json').write_text(
        json.dumps(dict(source=contact_report['native_source'],snapshot=str(contact_source/'native-particles.npz'),
            native_probe=volume_probe,geometry_accepted=False,
            scope='Candidate closest-closed-solid inter contact, ALL active inter deltas on the same positive real snapshot; not FEM acceptance'),indent=2),encoding='utf-8')
    if ('error' in volume_probe or volume_probe['fixed_point_error_cm']>1e-6 or
        volume_probe['before']['inter_contact_law']!='closest_closed_solid' or volume_probe['before']['geometry_groups']!=30):
        raise RuntimeError('Candidate volume contact snapshot API failed: '+str(volume_probe))
    trace_prefix=Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'fixture-contact-entry'
    previous_trace=os.environ.get('MYO_NATIVE_CONTACT_TRACE')
    os.environ['MYO_NATIVE_CONTACT_TRACE']=str(trace_prefix)
    try:
        prediction_probe=json.loads(api.volume_prediction_snapshot_fixture(
            [unreal.Vector(*p.tolist()) for p in cr],[unreal.Vector(*p.tolist()) for p in cp],
            [unreal.Vector(*p.tolist()) for p in cp],cf.ravel().tolist(),np.where(ck,0.,1./cm).tolist(),cg.tolist()))
        traced_floor=json.loads(api.minimum_volume_mesh_fixture(
            [unreal.Vector(*p.tolist()) for p in elastic_rest[elastic_cell]],
            [unreal.Vector(*p.tolist()) for p in points[elastic_cell]],[0,1,2,3],[0.,1.,0.,0.],8))
    finally:
        if previous_trace is None:os.environ.pop('MYO_NATIVE_CONTACT_TRACE',None)
        else:os.environ['MYO_NATIVE_CONTACT_TRACE']=previous_trace
    entry=trace_prefix.with_name(trace_prefix.name+'-1.bin').read_bytes()
    if entry[:8]!=b'MYOCNT39' or np.frombuffer(entry,dtype='<i4',count=2,offset=8).tolist()!=[1,len(cr)]:
        raise RuntimeError('Native contact-entry header changed')
    captured=np.frombuffer(entry,dtype='<f4',offset=16).reshape(2,len(cr),3)
    if not np.array_equal(captured[0],cp) or not np.array_equal(captured[1],cp):
        raise RuntimeError('Native pre-contact X/P capture differs from the real fixture input')
    def trace_state(stage,count):
        raw=trace_prefix.with_name(trace_prefix.name+stage+'-1.bin').read_bytes()
        if raw[:8]!=b'MYOCNT39' or np.frombuffer(raw,dtype='<i4',count=2,offset=8).tolist()!=[1,count]:
            raise RuntimeError('Invalid native stage capture '+stage)
        return np.frombuffer(raw,dtype='<f4',offset=16).reshape(2,count,3)
    pre_contact=trace_state('-apply',len(cr))
    post_contact=trace_state('-contact',len(cr))
    post_snapshot=trace_state('-snapshot',len(cr))
    before_floor=trace_state('-floor-input',4)
    after_floor=trace_state('-floor',4)
    if (not np.array_equal(pre_contact[1],cp) or not np.array_equal(post_contact,post_snapshot) or
        not np.array_equal(before_floor[1],points[elastic_cell]) or
        not np.array_equal(after_floor[1,[0,2,3]],before_floor[1,[0,2,3]]) or
        traced_floor.get('fixed_point_error_cm')!=0):
        raise RuntimeError('Native contact/floor stage capture is inconsistent')
    if ('error' in prediction_probe or prediction_probe['fixed_point_error_cm']>1e-6 or
        abs(prediction_probe['maximum_movement_cm']-volume_probe['maximum_movement_cm'])>1e-6 or
        prediction_probe['active_inter_pairs']!=volume_probe['active_inter_pairs']):
        raise RuntimeError('Explicit X/P replay changed the equal-X/P contact response')
    # Independent analytic contact: one moving tetrahedron enters a rigid one.
    # Check both boundary orientations, and preserve the native self path.
    vr=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[.25,.25,2],[1.25,.25,2],[.25,1.25,2],[.25,.25,3]],dtype=float)
    vd=vr.copy();vd[4:,2]-=1.51
    vf=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype=int);vf=np.r_[vf,vf+4]
    vv=np.r_[np.zeros(4),np.ones(4)].tolist();vg=[0]*4+[1]*4
    volume_controls=[]
    for reverse in (False,True):
        row=json.loads(api.volume_surface_snapshot_fixture([unreal.Vector(*p) for p in vr],
            [unreal.Vector(*p) for p in vd],(vf[:,[0,2,1]] if reverse else vf).ravel().tolist(),vv,vg,False,1))
        if ('error' in row or row['fixed_point_error_cm']>1e-6 or
            row['after']['maximum_cached_gap_violation_cm']>.0001 or row['active_inward_inter_pairs']!=0):
            raise RuntimeError('Analytic outward volume contact fixture failed: '+str(row))
        volume_controls.append(row)
    predicted_control=json.loads(api.volume_prediction_snapshot_fixture([unreal.Vector(*p) for p in vr],
        [unreal.Vector(*p) for p in vr],[unreal.Vector(*p) for p in vd],vf.ravel().tolist(),vv,vg))
    if ('error' in predicted_control or predicted_control['fixed_point_error_cm']>1e-6 or
        predicted_control['maximum_movement_cm']<.01 or predicted_control['after']['maximum_cached_gap_violation_cm']>.0001):
        raise RuntimeError('Distinct X/P replay did not use the actual predicted solid geometry')
    native_self=json.loads(api.surface_snapshot_fixture([unreal.Vector(*p) for p in vr],
        [unreal.Vector(*p) for p in vd],vf.ravel().tolist(),vv,False,1,False))
    self_control=json.loads(api.volume_surface_snapshot_fixture([unreal.Vector(*p) for p in vr],
        [unreal.Vector(*p) for p in vd],vf.ravel().tolist(),vv,[0]*8,False,1))
    if (abs(native_self['maximum_movement_cm']-self_control['maximum_movement_cm'])>1e-6 or
        abs(native_self['after']['maximum_cached_gap_violation_cm']-self_control['after']['maximum_cached_gap_violation_cm'])>1e-6):
        raise RuntimeError('Volume inter law changed the native self-contact path')
    contact_partial=dict(source=contact_report['native_source'],snapshot=str(contact_source/'native-particles.npz'),
        diagnostic_unconverged=True,complete=False,rows=contact_snapshots,geometry_accepted=False,
        scope='Native contact-only projection of an actual unconverged held state; no elastic/FEM solve')
    for stable,passes in ((False,1),(False,8),(False,32),(True,1),(True,8),(True,32)):
        row=json.loads(api.surface_snapshot_fixture([unreal.Vector(*p.tolist()) for p in cr],
            [unreal.Vector(*p.tolist()) for p in cp],cf.ravel().tolist(),np.where(ck,0.,1./cm).tolist(),stable,passes))
        contact_snapshots.append(row)
        (Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'surface-snapshot-fixtures.json').write_text(
            json.dumps(contact_partial,indent=2),encoding='utf-8')
        if 'error' in row or row['fixed_point_error_cm']>1e-6:
            raise RuntimeError('Native contact-only snapshot fixture failed: '+str(row))
    contact_partial['complete']=True
    (Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])/'surface-snapshot-fixtures.json').write_text(
        json.dumps(contact_partial,indent=2),encoding='utf-8')
    folder=REPO/'data/epic/MLDeformerSample/myo-rig-process/muscles'
    source=json.loads((folder/'bone-collision-planes-merged.json').read_text(encoding='utf-8'))
    archive_path=Path(source['archive'])
    if hashlib.sha256(archive_path.read_bytes()).hexdigest()!=source['archive_sha256']:
        raise RuntimeError('Saved convex inputs changed')
    for part in source['source']['parts']:
        if hashlib.sha256(Path(part['file']['path']).read_bytes()).hexdigest()!=part['file']['sha256']:
            raise RuntimeError('A source collision asset changed')
    data=np.load(archive_path)
    output=Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])
    baseline=REPO/'.cache/unreal/rig-process-collider-merged-solve-01'
    recording=json.loads((baseline/'native-solve.json').read_text(encoding='utf-8'))
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.audit_emil_native_bones import inverse_hinge
    native=NativeCollection(recording['native_source']['path'])
    rest=native.read('Vertices','Vertex',1,3).astype(float)
    faces=native.read('Faces','Indices',2,3,'<i4')
    raw_path=baseline/'native-particles.npz'
    raw=np.load(raw_path)
    quality=json.loads((baseline/'native-quality-audit.json').read_text(encoding='utf-8'))
    if not np.array_equal(rest,raw['rest']) or not np.array_equal(faces,raw['faces']):
        raise RuntimeError('Native query recording differs from its frozen source')
    query_ids=np.array([11738,11747,14371,14329,12095,12041,12108,14185,14190,14198,14178,13961,13741,12441,12402])
    states=[]
    for index,row in enumerate(recording['states']):
        points=raw['positions'][quality['states'][index]['raw_sample']].astype(float)
        if np.linalg.norm(points[faces.ravel()]-np.load(baseline/f'state-{index:03d}-boundary.npy'),axis=1).max()>.0005:
            raise RuntimeError('Held native query state has no matching raw particles')
        states.append(points[query_ids])
    rows=[];planes=[];plane_shape=[];query_phi=[]
    for shape in source['shapes']:
        vertices=data['points'][data['point_shape']==shape['shape']]
        queries=[]
        for points,state in zip(states,recording['states']):
            queries.extend(points if shape['source_component']==21 else
                inverse_hinge(points,recording['scene']['active']['rig']['mapping'],state['actual_angle_deg']))
        result=json.loads(api.convex_plane_audit([unreal.Vector(*p.tolist()) for p in vertices],
            [unreal.Vector(*p.tolist()) for p in queries],0))
        if 'error' in result:raise RuntimeError(result['error'])
        values=np.asarray(result['planes'])
        if values.ndim!=2 or values.shape[1]!=6 or not np.isfinite(values).all():
            raise RuntimeError('Invalid native convex planes')
        planes.extend(values);plane_shape.extend([shape['shape']]*len(values));query_phi.append(result['query_phi'])
        rows.append(dict(shape,constructed_vertices=result['vertices'],constructed_planes=len(values)))
    target=output/'native-convex.npz'
    np.savez_compressed(target,planes=np.asarray(planes),plane_shape=np.asarray(plane_shape),
        query_phi=np.asarray(query_phi),query_particles=query_ids,query_states=np.arange(len(states)),
        source_points=data['points'],source_point_shape=data['point_shape'])
    binary=REPO/'.cache/unreal/native-plugin-work/HostProject/Plugins/MyoFleshNative/Binaries/Win64/UnrealEditor-MyoFleshNative.dll'
    return dict(ok=True,engine=unreal.SystemLibrary.get_engine_version(),cube=control,
        contact_hessian=hessian,elastic_hessian=elastic_rows,minimum_volume_fixture=minimum_volume_rows,
        surface_contact_fixture=surface_contact,
        surface_overlap_fixture=surface_overlap,
        coupled_volume_projection_fixture=projection_rows,coupled_projection_source=str(projection_source),
        contact_snapshot_fixtures=contact_snapshots,contact_snapshot_source=str(contact_source),
        contact_direction_probe_inward_pairs=direction_probe['active_inward_inter_pairs'],
        volume_contact_controls=volume_controls,volume_contact_self_control=self_control,
        volume_prediction_probe=prediction_probe,volume_prediction_control=predicted_control,
        elastic_fixture_source=str(elastic_source),elastic_fixture_cell=42184,
        source=source,shapes=rows,archive=str(target),
        archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        plugin_binary=dict(path=str(binary),sha256=hashlib.sha256(binary.read_bytes()).hexdigest()),
        query_recording=str(baseline),
        query_source='All actual native particles, including interior, matched to held boundaries',
        query_archive_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        scope='Actual FConvex constructor and PhiWithNormal, with no simulation, source changes or binary patch. '
              'These are standalone shapes, not a readback of live solver geometry.',
        fem_run=False,geometry_accepted=False,ml_training_allowed=False)


if __name__ in ('__main__','<run_path>'):
    output=Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])
    try:report=run()
    except Exception:report={'ok':False,'error':traceback.format_exc()}
    (output/'native-checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
