"""Finite native Flesh muscle validation, with raw particles retained for review.

This diagnostic recording is not an accepted production cache or ML dataset.
"""

import json
import hashlib
import math
import os
from pathlib import Path
import sys
import time
import traceback

import unreal

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO));sys.path.insert(0,str(REPO/'integrations/unreal/scripts'))
sys.path.insert(0,str(REPO/'.cache/unreal/python311'))
import numpy as np
from emil_process_source_audit import source_file
from emil_process_muscles import ROOT,CURVES
from scripts.analyze_emil_inversions import NativeCollection
from scripts.analyze_emil_surface_bindings import volumes

OUTPUT=Path(os.environ['MYO_RIG_OUTPUT'])
PROJECT=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
SCENE=Path(os.environ.get('MYO_RIG_NATIVE_SCENE',str(PROJECT/'myo-rig-process/muscles/scene.json')))
INFO=json.loads(SCENE.read_text(encoding='utf-8'))
CACHE_ROOT=ROOT+'/NativeChecks/'+OUTPUT.name.replace('-','_')
REPORT={'ok':False,'finished':False,'geometry_accepted':False,'production_cache_allowed':False,
    'ml_training_allowed':False,'plan':INFO['states'],'states':[],'frame':0,'state':0,'phase':'startup',
    'solver':INFO['solver'],'curves':CURVES,'native_source':INFO['active']['derived_file']}
REPORT['scene']=INFO
REPORT['implementation_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
    for name in ('emil_process_native.py','emil_process_colliders.py','emil_process_muscles.py')}
START=time.perf_counter()
WORLD=BODY=MESH=SOLVER=MANAGER=BOUNDARY=None
PREVIOUS=None
SWEEPS=STABLE=0
RAMP=None
ENDING=False
HANDLE=None
SURFACE_CELLS=SOURCE_POINTS=SOURCE_FACES=SURFACE_REFERENCE=None
NATIVE_API=getattr(unreal,'EmilNativeChecks',None)
PREVIOUS_NATIVE=None
GS_PER_TICK=None


def save():
    temporary=OUTPUT/'native-solve.tmp'
    temporary.write_text(json.dumps(REPORT,indent=2,allow_nan=False),encoding='utf-8')
    for attempt in range(6):
        try:
            temporary.replace(OUTPUT/'native-solve.json');return
        except PermissionError:
            if attempt==5:raise
            time.sleep(.02*(attempt+1))


def heartbeat():
    """Keep small-batch diagnostics observable between equilibrium windows."""
    from emil_full_sample_live import elbow_angle
    path=OUTPUT/'native-progress.json'
    temporary=path.with_suffix('.tmp')
    # Alternate two complete snapshots so a forced guard stop cannot overwrite
    # the particles referenced by the last committed heartbeat JSON.
    snapshot=OUTPUT/f"native-progress-particles-{(REPORT['frame']//5)%2}.npy"
    snapshot_temp=snapshot.with_suffix('.tmp')
    with snapshot_temp.open('wb') as stream:np.save(stream,PREVIOUS_NATIVE)
    snapshot_temp.replace(snapshot)
    temporary.write_text(json.dumps(dict(frame=REPORT['frame'],state=REPORT['state'],
        phase=REPORT['phase'],sweeps=SWEEPS,gs_sweeps_per_tick=GS_PER_TICK,
        wall_seconds=time.perf_counter()-START,early_J_gate=REPORT.get('early_J_gate'),
        surface_contact_state=REPORT.get('surface_contact_state'),
        native_source=REPORT['native_source'],snapshot=str(snapshot),
        snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        actual_angle_deg=elbow_angle(MESH),
        actual_curves=[float(MESH.get_anim_instance().get_curve_value(c)) for c in CURVES],
        geometry_accepted=False)),encoding='utf-8')
    temporary.replace(path)


def restart_snapshot():
    """Restore only a matching reference diagnostic, after rest initialization."""
    global PREVIOUS_NATIVE
    entry=Path(os.environ['MYO_RIG_NATIVE_RESTART']).resolve()
    if not entry.is_relative_to(REPO/'.cache/unreal'):raise RuntimeError('Foreign restart path')
    prior=json.loads((entry.parent/'native-solve.json').read_text(encoding='utf-8'))
    if (prior['native_source']!=REPORT['native_source'] or prior['scene']['states'][0]!=INFO['states'][0] or
        prior['scene'].get('minimum_volume')!=INFO.get('minimum_volume') or
        prior['scene'].get('surface_contact')!=INFO.get('surface_contact')):
        raise RuntimeError('Restart source, reference input or constraints changed')
    keys=('threaded_advance','use_sor','gs_spring_collision','substeps','iterations')
    if any(prior['runtime_solver_parameters'][k]!=REPORT['runtime_solver_parameters'][k] for k in keys):
        raise RuntimeError('Restart native solver parameters differ')
    raw=entry.read_bytes()
    if raw[:8]!=b'MYOCNT39':raise RuntimeError('Unsupported native restart format')
    call,count=np.frombuffer(raw,dtype='<i4',count=2,offset=8)
    if count!=len(SOURCE_POINTS) or len(raw)!=16+24*count:raise RuntimeError('Incomplete native restart')
    x,p=np.frombuffer(raw,dtype='<f4',offset=16).reshape(2,count,3).copy()
    if not np.array_equal(x,p) or not np.isfinite(x).all() or abs(x).max()>=1000:
        raise RuntimeError('Quasistatic restart requires finite bounded equal X/P')
    if (volumes(x.astype(float),SURFACE_CELLS)/SURFACE_REFERENCE<=0).any():
        raise RuntimeError('Cannot restart from an inverted diagnostic')
    enabled=SOLVER.is_component_tick_enabled();SOLVER.set_component_tick_enabled(False)
    try:
        before=np.asarray([v.to_tuple() for v in NATIVE_API.solver_positions(SOLVER,BODY)])
        nop=json.loads(NATIVE_API.restore_quasistatic_positions(SOLVER,BODY,[unreal.Vector(*v) for v in before]))
        native=NativeCollection(INFO['active']['derived_file']['path'])
        fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
        if nop.get('hard_particles')!=int(fixed.sum()) or nop.get('readback_error_cm',1)>.0005:
            raise RuntimeError('Native restoration no-op or actual hard mask failed: '+str(nop))
        invalid=before.copy();invalid[np.flatnonzero(fixed)[0],0]+=.01
        rejected=json.loads(NATIVE_API.restore_quasistatic_positions(SOLVER,BODY,[unreal.Vector(*v) for v in invalid]))
        unchanged=np.asarray([v.to_tuple() for v in NATIVE_API.solver_positions(SOLVER,BODY)])
        if 'error' not in rejected or not np.array_equal(unchanged,before):
            raise RuntimeError('Restoration did not atomically reject a changed hard boundary')
        restored=json.loads(NATIVE_API.restore_quasistatic_positions(SOLVER,BODY,[unreal.Vector(*v.tolist()) for v in x]))
        if 'error' in restored:raise RuntimeError('Native restart rejected: '+str(restored))
        actual=np.asarray([v.to_tuple() for v in NATIVE_API.solver_positions(SOLVER,BODY)])
        error=float(np.linalg.norm(actual-x,axis=1).max())
        if error>.0005:raise RuntimeError('Restored native particles differ from source: '+str(error))
        if source_file(INFO['active']['flesh'].split('.')[0])!=INFO['active']['derived_file']:
            raise RuntimeError('Restoration changed the frozen rest asset')
        PREVIOUS_NATIVE=actual.copy()
    finally:SOLVER.set_component_tick_enabled(enabled)
    REPORT['snapshot_restart']=dict(source=str(entry),sha256=hashlib.sha256(raw).hexdigest(),
        source_native_init_call=int(call),no_op=nop,rejected_changed_boundary=rejected,
        restored=restored,actual_readback_error_cm=error,rest_source_unchanged=True,
        scope='Diagnostic only; compare the first native contact entry before trusting resumed behavior')
    save()


def finish(error=None):
    global ENDING
    if SOLVER is not None:SOLVER.set_component_tick_enabled(False)
    if MANAGER is not None:MANAGER.stop()
    REPORT.update(finished=True,ok=error is None,wall_seconds=time.perf_counter()-START)
    if error:REPORT['error']=error
    save()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
    ENDING=True


def export():
    unreal.load_module('ChaosCachingUSD')
    from pxr import Usd,Tf
    Tf.Type.FindByName('UEUsdGeomTetMesh')
    content=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    directory=content/(CACHE_ROOT.removeprefix('/Game/')+'/Cache/USD')
    files=list(directory.glob('*.usd'))+list(directory.glob('*.usdc'))+list(directory.glob('*.usda'))
    if len(files)!=1:raise RuntimeError('Expected one owned native raw recording: '+str(files))
    stage=Usd.Stage.Open(str(files[0]))
    prim=next(p for p in stage.Traverse() if p.HasAttribute('tetVertexIndices'))
    points=prim.GetAttribute('points');times=points.GetTimeSamples()
    rest=np.asarray(points.Get(Usd.TimeCode.Default()),dtype=np.float32)
    cells=np.asarray(prim.GetAttribute('tetVertexIndices').Get(),dtype=np.int32).reshape(-1,4)
    faces=np.asarray(prim.GetAttribute('faceVertexIndices').Get(),dtype=np.int32).reshape(-1,3)
    original=NativeCollection(INFO['active']['derived_file']['path'])
    if not np.array_equal(rest,original.read('Vertices','Vertex',1,3)) or not np.array_equal(cells,original.read('Tetrahedral','Tetrahedron',33,4,'<i4')):
        raise RuntimeError('Recorded native points/tetrahedra differ from the frozen source')
    positions=np.asarray([np.asarray(points.Get(t),dtype=np.float32) for t in times])
    np.savez_compressed(OUTPUT/'native-particles.npz',rest=rest,tet=cells,faces=faces,positions=positions,times=np.array(times))
    reference=volumes(rest.astype(float),cells)
    minimum=math.inf;maximum_inverted=0
    for frame in positions:
        j=volumes(frame.astype(float),cells)/reference
        minimum=min(minimum,float(j.min()));maximum_inverted=max(maximum_inverted,int((j<=0).sum()))
    REPORT['raw_audit']={'usd':str(files[0]),'samples':len(times),'particles':len(rest),'tetrahedra':len(cells),
        'minimum_J':minimum,'maximum_inverted':maximum_inverted,'native_source_exact':True}
    if maximum_inverted:
        REPORT['raw_geometry_error']='Native solve contains inverted tetrahedra; diagnostic only'
        REPORT.update(ok=False,error=REPORT.get('error',REPORT['raw_geometry_error']))
    if source_file(INFO['active']['flesh'].split('.')[0])!=INFO['active']['derived_file']:
        raise RuntimeError('Native solve modified the frozen rest asset')
    save()


def boundary_points():
    points=np.array([p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(BOUNDARY,0)[0]])
    expected=3*sum(g['FaceCount'] for g in INFO['active']['native_audit']['geometries'])
    if points.shape!=(expected,3) or not np.isfinite(points).all() or abs(points).max()>1000:
        raise RuntimeError('Invalid native boundary particles: '+str(points.shape))
    return points


def early_boundary_check(points,phase,index,sweeps):
    global PREVIOUS_NATIVE
    native_points=None
    if NATIVE_API is not None:
        enabled=SOLVER.is_component_tick_enabled()
        SOLVER.set_component_tick_enabled(False)
        try:native_points=np.asarray([p.to_tuple() for p in NATIVE_API.solver_positions(SOLVER,BODY)])
        finally:SOLVER.set_component_tick_enabled(enabled)
        if native_points.shape!=SOURCE_POINTS.shape or not np.isfinite(native_points).all():
            raise RuntimeError('Invalid complete native particle readback')
        current_error=float(np.linalg.norm(native_points[SOURCE_FACES.ravel()]-points,axis=1).max())
        previous_error=(float(np.linalg.norm(PREVIOUS_NATIVE[SOURCE_FACES.ravel()]-points,axis=1).max())
            if PREVIOUS_NATIVE is not None else math.inf)
        # Runtime evolution mutation requires synchronous advancement. Its
        # current surface must agree now; accepting the previous one would hide
        # an unexpected scheduling regression in the new constraint control.
        error=current_error if INFO.get('minimum_volume') else min(current_error,previous_error)
        REPORT['native_particle_to_boundary_error_cm']=error
        REPORT['native_boundary_readback']={'current_error_cm':current_error,
            'previous_error_cm':previous_error if math.isfinite(previous_error) else None,
            'latency_frames':0 if current_error<=previous_error else 1,
            'scope':'Published boundary must match this or the immediately preceding native solver snapshot'}
        if error>.0005:
            np.save(OUTPUT/'readback-mismatch-particles.npy',native_points)
            np.save(OUTPUT/'readback-mismatch-boundary.npy',points)
            SOLVER.set_component_tick_enabled(False)
            REPORT['readback_mismatch_collisions']=json.loads(NATIVE_API.live_collision_audit(
                SOLVER,[unreal.Vector(*native_points[13000].tolist())]))
            raise RuntimeError('Complete native particles disagree with the published boundary: '+str(error))
        PREVIOUS_NATIVE=native_points.copy()
        quality_points=native_points
    else:
        SOURCE_POINTS[SOURCE_FACES.ravel()]=points
        quality_points=SOURCE_POINTS
    surface_j=volumes(quality_points,SURFACE_CELLS)/SURFACE_REFERENCE
    REPORT['early_J_gate']={'minimum_J':float(surface_j.min()) if len(surface_j) else None,
        'inverted':int((surface_j<=0).sum()),'state':index,'sweeps':sweeps,'phase':phase}
    if (surface_j<=0).any() and INFO.get('early_inversion_stop',True):
        from emil_full_sample_live import elbow_angle
        np.save(OUTPUT/'failed-boundary.npy',points)
        if native_points is not None:np.save(OUTPUT/'failed-particles.npy',native_points)
        REPORT['failed_boundary']={'angle_deg':elbow_angle(MESH),
            'actual_curves':[float(MESH.get_anim_instance().get_curve_value(c)) for c in CURVES],
            'phase':phase,'state':index,'sweeps':sweeps,
            'scope':'Actual published native boundary and evaluated bones at failure, not equilibrium'}
        raise RuntimeError('Native tetrahedral volume gate failed: '+str(REPORT['early_J_gate']))
    return native_points


def tick(delta):
    global WORLD,BODY,MESH,SOLVER,MANAGER,BOUNDARY,PREVIOUS,SWEEPS,STABLE,RAMP,HANDLE
    global SURFACE_CELLS,SOURCE_POINTS,SOURCE_FACES,SURFACE_REFERENCE,PREVIOUS_NATIVE
    global GS_PER_TICK
    try:
        game=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
        if ENDING:
            if game is not None:return
            if REPORT.get('record_started'):export()
            unreal.unregister_slate_post_tick_callback(HANDLE)
            unreal.SystemLibrary.quit_editor();return
        request=OUTPUT/'native-stop.json'
        if request.exists():
            reason=json.loads(request.read_text(encoding='utf-8')).get('reason','Diagnostic stop requested')
            finish(reason);return
        if WORLD is None:
            if game is None:return
            WORLD=game
            arm=unreal.GameplayStatics.get_all_actors_with_tag(game,unreal.Name('MyoNativeMuscleProbe'))[0]
            BODY=arm.get_editor_property('flesh_component')
            MESH=next(c for c in arm.get_components_by_class(unreal.SkeletalMeshComponent) if c.get_name()=='Bones')
            BOUNDARY=BODY.get_editor_property('mesh')
            native=NativeCollection(INFO['active']['derived_file']['path'])
            SOURCE_POINTS=native.read('Vertices','Vertex',1,3).astype(float)
            PREVIOUS_NATIVE=SOURCE_POINTS.copy()
            SOURCE_FACES=native.read('Faces','Indices',2,3,'<i4')
            cells=native.read('Tetrahedral','Tetrahedron',33,4,'<i4')
            surface=np.zeros(len(SOURCE_POINTS),dtype=bool);surface[SOURCE_FACES.ravel()]=True
            boundary_cells=cells[surface[cells].all(1)]
            SURFACE_CELLS=cells if NATIVE_API is not None else boundary_cells
            SURFACE_REFERENCE=volumes(SOURCE_POINTS,SURFACE_CELLS)
            REPORT['early_J_gate_scope']={'fully_boundary_tetrahedra':len(boundary_cells),
                'checked_tetrahedra':len(SURFACE_CELLS),'all_tetrahedra':len(cells),
                'complete_native_readback':NATIVE_API is not None,'complete_raw_J_audit_still_required':True}
            REPORT['convergence_scope']='All native particles' if NATIVE_API is not None else 'Published boundary only'
            SOLVER=unreal.GameplayStatics.get_all_actors_of_class(game,unreal.DeformableSolverActor)[0].get_editor_property('solver_component')
            timing=SOLVER.get_editor_property('solver_timing')
            gs=SOLVER.get_editor_property('solver_constraints').get_editor_property('gauss_seidel_constraints')
            REPORT['runtime_solver_parameters']={'threaded_advance':bool(timing.get_editor_property('bDoThreadedAdvance')),
                'use_sor':bool(gs.get_editor_property('use_sor')),
                'gs_spring_collision':bool(gs.get_editor_property('spring_collision').get_editor_property('do_spring_collision')),
                'substeps':int(timing.get_editor_property('NumSubSteps')),
                'iterations':int(timing.get_editor_property('NumSolverIterations'))}
            GS_PER_TICK=(REPORT['runtime_solver_parameters']['substeps']*
                         REPORT['runtime_solver_parameters']['iterations'])
            if GS_PER_TICK<1:raise RuntimeError('Expected positive actual native solver batch')
            REPORT['gs_sweeps_per_tick']=GS_PER_TICK
            if (INFO.get('minimum_volume') or INFO.get('surface_contact')) and (NATIVE_API is None or REPORT['runtime_solver_parameters']['threaded_advance']):
                raise RuntimeError('The solver-side constraint requires the native plugin and explicit synchronous advance')
            if INFO.get('surface_contact') and REPORT['runtime_solver_parameters']['gs_spring_collision']:
                raise RuntimeError('Do not combine the PBD surface-contact control with the uncorrected GS contact path')
            if INFO.get('minimum_volume') or INFO.get('surface_contact'):
                # Active-view ranges may run in parallel. Our contact and
                # volume hooks touch the SAME owner particles, so appending
                # two ranges never guaranteed contact-before-volume order.
                # Keep per-constraint graph coloring/GS parallelism, but run
                # shared-particle evolution ranges sequentially.
                name='p.Chaos.PBDEvolution.UseNestedParallelFor'
                before=unreal.SystemLibrary.get_console_variable_int_value(name)
                unreal.SystemLibrary.execute_console_command(game,name+' 0')
                actual=unreal.SystemLibrary.get_console_variable_int_value(name)
                REPORT['runtime_solver_parameters']['projection_range_scheduling']={
                    'cvar':name,'before':before,'actual':actual,
                    'scope':'Sequential evolution ranges; internal per-particle constraint parallelism retained'}
                if actual!=0:raise RuntimeError('Shared-particle projection ranges must execute sequentially')
            collision_inputs=[]
            for actor in unreal.GameplayStatics.get_all_actors_of_class(game,unreal.DeformableCollisionsActor):
                component=actor.get_editor_property('deformable_collisions_component')
                primary=component.get_editor_property('primary_solver_component')
                bodies=list(component.get_editor_property('collision_bodies'))
                collision_inputs.append({'component':component.get_path_name(),
                    'primary_solver':primary.get_path_name() if primary is not None else None,
                    'expected_solver':SOLVER.get_path_name(),
                    'bodies':[{'component':c.get_path_name(),'asset':c.get_editor_property('static_mesh').get_path_name(),
                        'world_transform':str(c.get_world_transform())} for c in bodies]})
            REPORT['external_collision_inputs']=collision_inputs
            REPORT['external_collision_input_scope']='Before runtime offset initialization; placement acceptance uses runtime_bone_collision_preflight/current'
            from emil_tutorial_diagnostics import animation_compatible
            if not animation_compatible(BODY,MESH):raise RuntimeError('Native transform-source key does not match the driver')
            SOLVER.set_component_tick_enabled(False)
            MESH.remove_tick_prerequisite_component(BODY)
            SOLVER.add_tick_prerequisite_component(MESH);BODY.add_tick_prerequisite_component(SOLVER)
            MESH.set_editor_property('visibility_based_anim_tick_option',unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
            MESH.set_visibility(True)
            clip=unreal.load_asset(INFO['animation'])
            MESH.override_animation_data(clip,False,False,0.,1.)
            MESH.get_anim_instance().set_animation_asset(clip,False,1.)
            MESH.get_anim_instance().set_position(0.,False)
            from emil_tutorial_cache import _managers
            MANAGER=_managers(game)[0]
            for command in ('t.OverrideFPS 30','p.Chaos.DebugDraw.Deformable.SimulationMesh 1','p.Chaos.Caching.USD.WriteBinary 1'):
                unreal.SystemLibrary.execute_console_command(game,command)
            REPORT.update(phase='initialize',driver_compatible=True)
        REPORT['frame']+=1
        if REPORT['frame']==5 and (INFO.get('bone_colliders') or {}).get('runtime_inverse_reference_offsets'):
            from emil_process_colliders import initialize_runtime_offsets
            REPORT['runtime_bone_collision_initialization']=initialize_runtime_offsets(
                game,MESH,INFO['active']['rig']['reference'],INFO['bone_colliders'])
        if REPORT['frame']==11:
            if INFO.get('bone_colliders'):
                from emil_process_colliders import runtime_frame_audit
                check=runtime_frame_audit(game,MESH,INFO['active']['rig']['reference'],INFO['bone_colliders'])
                REPORT['runtime_bone_collision_preflight']=check
                if not check['passed']:raise RuntimeError('Runtime bone collider placement failed: '+str(check))
            if NATIVE_API is not None:REPORT['native_contact_hessian_fixture']=json.loads(NATIVE_API.contact_hessian_audit())
            MANAGER.start();SOLVER.set_component_tick_enabled(True);REPORT['record_started']=True
        if REPORT['frame']<12:return
        if INFO.get('surface_contact') and 'surface_contact_installation' not in REPORT:
            # Register contact before the volume-floor rule. Both operate on
            # native evolution particles; the floor is the final constraint.
            SOLVER.set_component_tick_enabled(False)
            try:
                relaxation=INFO['surface_contact'].get('relaxation',1.)
                extra={'relaxation':relaxation} if relaxation!=1. else {}
                contact_passes=INFO['surface_contact'].get('projection_passes',1)
                stable_order=INFO['surface_contact'].get('stable_order',False)
                if contact_passes!=1:extra['projection_passes']=contact_passes
                if stable_order:extra['stable_order']=True
                installed=json.loads(NATIVE_API.install_surface_contact(SOLVER,BODY,
                    [unreal.Vector(*p.tolist()) for p in SOURCE_POINTS],SOURCE_FACES.ravel().tolist(),
                    INFO['surface_contact']['thickness_per_surface_cm'],
                    INFO['surface_contact'].get('global_intersection_analysis',False),**extra))
            finally:SOLVER.set_component_tick_enabled(True)
            if 'error' in installed:raise RuntimeError('Surface contact installation failed: '+str(installed))
            if relaxation!=1. and installed.get('relaxation')!=relaxation:
                raise RuntimeError('Native contact relaxation differs from the scene manifest')
            if contact_passes!=1 and installed.get('projection_passes')!=contact_passes:
                raise RuntimeError('Native contact block passes differ from the scene manifest')
            if stable_order and not installed.get('stable_order'):
                raise RuntimeError('Native contact ordering differs from the scene manifest')
            if INFO['surface_contact'].get('closed_solid_inter'):
                counts=[int(g['VertexCount']) for g in INFO['active']['native_audit']['geometries']]
                if sum(counts)!=len(SOURCE_POINTS):raise RuntimeError('Invalid physical geometry labels')
                labels=np.repeat(np.arange(len(counts)),counts).tolist()
                enabled=SOLVER.is_component_tick_enabled();SOLVER.set_component_tick_enabled(False)
                try:configured=json.loads(NATIVE_API.configure_volume_inter_contacts(SOLVER,labels))
                finally:SOLVER.set_component_tick_enabled(enabled)
                if (configured.get('inter_contact_law')!='closest_closed_solid' or
                    configured.get('geometry_groups')!=len(counts)):
                    raise RuntimeError('Closed-solid contact installation failed: '+str(configured))
                installed['volume_inter_configuration']=configured
            REPORT['surface_contact_installation']=installed;save()
        if INFO.get('surface_contact'):
            SOLVER.set_component_tick_enabled(False)
            try:REPORT['surface_contact_state']=json.loads(NATIVE_API.surface_contact_state(SOLVER))
            finally:SOLVER.set_component_tick_enabled(True)
            if 'error' in REPORT['surface_contact_state']:raise RuntimeError(str(REPORT['surface_contact_state']))
        if INFO.get('minimum_volume') and 'minimum_volume_installation' not in REPORT:
            SOLVER.set_component_tick_enabled(False)
            try:
                passes=INFO['minimum_volume'].get('projection_passes',1)
                extra={'projection_passes':passes} if passes!=1 else {}
                installed=json.loads(NATIVE_API.install_minimum_volume(SOLVER,BODY,
                    [unreal.Vector(*p.tolist()) for p in SOURCE_POINTS],SURFACE_CELLS.ravel().tolist(),
                    INFO['minimum_volume']['minimum_J'],**extra))
            finally:SOLVER.set_component_tick_enabled(True)
            if 'error' in installed:raise RuntimeError('Minimum-volume installation failed: '+str(installed))
            if passes!=1 and installed.get('projection_pass_limit')!=passes:
                raise RuntimeError('Native volume projection passes differ from the scene manifest')
            REPORT['minimum_volume_installation']=installed;save()
        if os.environ.get('MYO_RIG_NATIVE_RESTART') and 'snapshot_restart' not in REPORT:
            restart_snapshot()
            return  # Boundary publication catches up on the next synchronous tick.
        if INFO.get('minimum_volume'):
            SOLVER.set_component_tick_enabled(False)
            try:REPORT['minimum_volume_state']=json.loads(NATIVE_API.minimum_volume_state(SOLVER))
            finally:SOLVER.set_component_tick_enabled(True)
            if 'error' in REPORT['minimum_volume_state']:raise RuntimeError(str(REPORT['minimum_volume_state']))
        if RAMP is not None:
            RAMP['frame']+=1
            fraction=min(1.,RAMP['frame']/RAMP['steps'])
            MESH.get_anim_instance().set_position((RAMP['first']+fraction)/30.,False)
            if NATIVE_API is not None or RAMP['frame']%5==0 or RAMP['frame']==RAMP['steps']:
                early_boundary_check(boundary_points(),'ramp',RAMP['first'],RAMP['frame']*GS_PER_TICK)
            if RAMP['frame']%5==0 or RAMP['frame']==RAMP['steps']:
                REPORT.update(phase='ramp',ramp=dict(RAMP,fraction=fraction),wall_seconds=time.perf_counter()-START)
                save()
            if RAMP['frame']>=RAMP['steps']+2:
                REPORT['state']=RAMP['first']+1;RAMP=None;SWEEPS=STABLE=0;PREVIOUS=None
            return
        index=REPORT['state'];row=INFO['states'][index]
        REPORT['phase']='solve'
        SWEEPS+=GS_PER_TICK
        if SWEEPS%1000:
            if NATIVE_API is not None:early_boundary_check(boundary_points(),'solve',index,SWEEPS)
            if REPORT['frame']%5==0:heartbeat()
            return
        if INFO.get('bone_colliders'):
            from emil_process_colliders import runtime_frame_audit
            check=runtime_frame_audit(game,MESH,INFO['active']['rig']['reference'],INFO['bone_colliders'])
            REPORT['runtime_bone_collision_current']=check
            if not check['passed']:raise RuntimeError('Runtime bone collider placement failed at a held pose: '+str(check))
        actual=[float(MESH.get_anim_instance().get_curve_value(c)) for c in CURVES]
        if max(abs(a-b) for a,b in zip(actual,row['activations']))>1e-4:
            raise RuntimeError('Native curve readback differs: '+str(actual))
        points=boundary_points()
        # Record the current held pose even if its early geometry gate fails.
        # The previous state/ramp heartbeat must not label a rejected snapshot.
        REPORT.update(phase='solve',progress={'state':index,'angle_deg':row['angle_deg'],
            'actual_curves':actual,'sweeps':SWEEPS},wall_seconds=time.perf_counter()-START)
        native_points=early_boundary_check(points,'solve',index,SWEEPS)
        if native_points is not None:points=native_points[SOURCE_FACES.ravel()].copy()
        if INFO.get('collision_probe'):
            probe=INFO['collision_probe'];vertex=int(probe['particle'])
            if vertex not in SOURCE_FACES:
                raise RuntimeError('The collision probe particle is not observable on the native boundary')
            position=(SOURCE_POINTS if native_points is None else native_points)[vertex].copy();centre=np.asarray(probe['position_cm'])
            distance=float(np.linalg.norm(position-centre))
            REPORT['collision_probe_response']={'particle':vertex,'actual_position_cm':position.tolist(),
                'sphere_centre_cm':centre.tolist(),'centre_distance_cm':distance,'radius_cm':probe['radius_cm'],
                'verified':distance>=probe['radius_cm']-.001,
                'scope':'Actual native response to a deliberate sphere overlap, not geometry acceptance of the arm'}
            REPORT['diagnostic_probe_complete']=True
            if NATIVE_API is not None:
                SOLVER.set_component_tick_enabled(False)
                REPORT['live_collision_audit']=json.loads(NATIVE_API.live_collision_audit(SOLVER,[unreal.Vector(*position.tolist())]))
            finish(None if REPORT['collision_probe_response']['verified'] else
                'Native collision probe did not move the free particle outside the diagnostic sphere')
            return
        convergence_points=points if native_points is None else native_points
        drift=float(np.linalg.norm(convergence_points-PREVIOUS,axis=1).max()) if PREVIOUS is not None else None
        PREVIOUS=convergence_points
        STABLE=STABLE+1 if drift is not None and drift<.005 else 0
        REPORT.update(phase='solve',progress={'state':index,'angle_deg':row['angle_deg'],'actual_curves':actual,
            'sweeps':SWEEPS,'drift_cm_per_1000_sweeps':drift,'stable_windows':STABLE},wall_seconds=time.perf_counter()-START)
        REPORT.setdefault('convergence_history',[]).append(dict(REPORT['progress'],
            minimum_J=REPORT['early_J_gate']['minimum_J'],
            contact_state=REPORT.get('surface_contact_state'),
            volume_constraint_state=REPORT.get('minimum_volume_state')))
        save()
        if STABLE<3:
            if SWEEPS>=INFO.get('budget_gs_sweeps',50000):
                raise RuntimeError('Native equilibrium did not converge within '+str(INFO.get('budget_gs_sweeps',50000))+' GS sweeps')
            return
        if INFO.get('minimum_volume'):
            state=REPORT['minimum_volume_state']
            if state['minimum_current_J']<INFO['minimum_volume']['minimum_J']-.001:
                raise RuntimeError('Equilibrium does not satisfy the configured minimum volume within0.001 J: '+str(state))
        if INFO.get('surface_contact') and REPORT['surface_contact_state']['maximum_cached_gap_violation_cm']>.005:
            raise RuntimeError('Equilibrium does not satisfy cached contact gaps within0.005cm: '+str(REPORT['surface_contact_state']))
        from emil_full_sample_live import elbow_angle
        measured=elbow_angle(MESH)
        if abs(measured-row['angle_deg'])>.015:raise RuntimeError('Native bone pose differs: '+str(measured))
        np.save(OUTPUT/f'state-{index:03d}-boundary.npy',points)
        if native_points is not None:np.save(OUTPUT/f'state-{index:03d}-particles.npy',native_points)
        REPORT['states'].append(dict(row,frame=REPORT['frame'],sweeps=SWEEPS,actual_angle_deg=measured,actual_curves=actual,converged=True))
        save()
        if INFO.get('stop_on_surface_crossings'):
            from scripts.analyze_emil_surface_intersections import transverse_crossings
            native=NativeCollection(INFO['active']['derived_file']['path'])
            faces=native.read('Faces','Indices',2,3,'<i4')
            positions=native.read('Vertices','Vertex',1,3)
            positions[faces.ravel()]=points
            counts=[g['VertexCount'] for g in INFO['active']['native_audit']['geometries']]
            geometry=np.searchsorted(np.cumsum(counts),np.arange(len(positions)),side='right')
            crossings=[]
            for group in range(len(counts)):
                stats,_=transverse_crossings(positions,faces[(geometry[faces]==group).all(1)])
                if stats['strict_transverse_pairs']:crossings.append({'geometry':group,**stats})
            REPORT['states'][-1]['surface_crossings']=crossings
            save()
            if crossings:
                finish('Native muscle surface gate failed at state'+str(index)+': '+str(crossings));return
        if index+1==len(INFO['states']):finish();return
        next_row=INFO['states'][index+1]
        steps=max(1,math.ceil(abs(next_row['angle_deg']-row['angle_deg'])/INFO.get('ramp_angle_deg',2.)),
            math.ceil(max(abs(a-b) for a,b in zip(row['activations'],next_row['activations']))/.05))
        RAMP={'first':index,'frame':0,'steps':steps}
    except Exception:
        error=traceback.format_exc();unreal.log_error(error)
        if ENDING:
            REPORT.update(ok=False,error=error);save()
            unreal.unregister_slate_post_tick_callback(HANDLE);unreal.SystemLibrary.quit_editor()
        else:finish(error)


def start():
    world=unreal.EditorLoadingAndSavingUtils.load_map(INFO['level'])
    arm=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoNativeMuscleProbe'))[0]
    from emil_tutorial_cache import prepare
    unreal.load_module('ChaosCachingUSD')
    prepare(world,arm,CACHE_ROOT)
    unreal.EditorLoadingAndSavingUtils.save_map(world,INFO['level'])
    save()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
    global HANDLE
    HANDLE=unreal.register_slate_post_tick_callback(tick)


if __name__ in ('__main__','<run_path>'):
    # Keep persistent callback globals in the imported module.
    import emil_process_native
    emil_process_native.start()
