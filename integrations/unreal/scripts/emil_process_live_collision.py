"""Read actual moving Chaos bone shapes without running any tissue FEM."""

import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import unreal

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO));sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,str(REPO/'.cache/unreal/python311'))
import numpy as np

OUTPUT=Path(os.environ['MYO_RIG_OUTPUT'])
INFO=json.loads(Path(os.environ['MYO_RIG_NATIVE_SCENE']).read_text(encoding='utf-8'))
BASELINE=REPO/'.cache/unreal/rig-process-collider-merged-solve-01'
FIXTURE=REPO/'.cache/unreal/rig-process-native-fixture-02'
REPORT={'ok':False,'finished':False,'fem_run':False,'geometry_accepted':False,'states':[],
    'scope':'Actual live native bone collision fields; tissue detached, no authoring or level save'}
WORLD=SOLVER=MESH=HANDLE=None
FRAME=STATE=0
ENDING=False
QUERIES=EXPECTED=IDS=None
FIELD_MODE=False


def save():
    (OUTPUT/'live-collision.json').write_text(json.dumps(REPORT,indent=2,allow_nan=False),encoding='utf-8')


def finish(error=None):
    global ENDING
    if SOLVER is not None:SOLVER.set_component_tick_enabled(False)
    REPORT.update(ok=error is None,finished=True)
    if error:REPORT['error']=error
    save();unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play();ENDING=True


def tick(delta):
    global WORLD,SOLVER,MESH,FRAME,STATE
    try:
        game=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
        if ENDING:
            if game is None:
                unreal.unregister_slate_post_tick_callback(HANDLE);unreal.SystemLibrary.quit_editor()
            return
        if WORLD is None:
            if game is None:return
            WORLD=game
            arm=unreal.GameplayStatics.get_all_actors_with_tag(game,unreal.Name('MyoNativeMuscleProbe'))[0]
            body=arm.get_editor_property('flesh_component')
            SOLVER=unreal.GameplayStatics.get_all_actors_of_class(game,unreal.DeformableSolverActor)[0].get_editor_property('solver_component')
            SOLVER.set_component_tick_enabled(False)
            from emil_tutorial_cache import _managers
            for manager in _managers(game):manager.stop()
            body.disable_simulation();body.set_component_tick_enabled(False)
            MESH=next(c for c in arm.get_components_by_class(unreal.SkeletalMeshComponent) if c.get_name()=='Bones')
            MESH.remove_tick_prerequisite_component(body);SOLVER.add_tick_prerequisite_component(MESH)
            MESH.set_editor_property('visibility_based_anim_tick_option',unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
            MESH.set_visibility(True)
            clip=unreal.load_asset(INFO['animation'])
            MESH.override_animation_data(clip,False,False,0.,1.)
            MESH.get_anim_instance().set_animation_asset(clip,False,1.)
            MESH.get_anim_instance().set_position(0.,False)
        FRAME+=1
        if FRAME==5:
            from emil_process_colliders import initialize_runtime_offsets
            REPORT['initialization']=initialize_runtime_offsets(WORLD,MESH,INFO['active']['rig']['reference'],INFO['bone_colliders'])
        if FRAME==11:SOLVER.set_component_tick_enabled(True)
        if FRAME<15 or (FRAME-15)%4:return
        SOLVER.set_component_tick_enabled(False)
        from emil_process_colliders import runtime_frame_audit
        from emil_full_sample_live import elbow_angle
        frames=runtime_frame_audit(WORLD,MESH,INFO['active']['rig']['reference'],INFO['bone_colliders'])
        angle=elbow_angle(MESH)
        if not frames['passed'] or abs(angle-INFO['states'][STATE]['angle_deg'])>.015:
            raise RuntimeError('Live collision pose did not match its requested held state')
        # An empty owner readback is required: no tissue solve is hidden in this probe.
        arm=unreal.GameplayStatics.get_all_actors_with_tag(WORLD,unreal.Name('MyoNativeMuscleProbe'))[0]
        if len(unreal.EmilNativeChecks.solver_positions(SOLVER,arm.get_editor_property('flesh_component'))):
            raise RuntimeError('Tissue particles were not detached from the diagnostic solver')
        native=json.loads(unreal.EmilNativeChecks.live_collision_audit(SOLVER,[unreal.Vector(*p.tolist()) for p in QUERIES[STATE]]))
        if 'error' in native:raise RuntimeError(native['error'])
        actual=np.asarray([s['query_phi'] for s in native['shapes'] if s['type']==(6 if FIELD_MODE else 8)])
        expected=EXPECTED if FIELD_MODE else EXPECTED[:,STATE*len(IDS):(STATE+1)*len(IDS)]
        if actual.shape!=expected.shape:
            raise RuntimeError('Actual native convex count differs: '+str([(s['index'],s['type']) for s in native['shapes']]))
        if FIELD_MODE and STATE!=2:
            REPORT['states'].append({'state':STATE,'angle_deg':angle,'frames':frames,'native':native,
                'phi_comparison_pending':'Standalone field queries are recorded at120 degrees only'})
            save();STATE+=1
            MESH.get_anim_instance().set_position(STATE/30.,False)
            SOLVER.set_component_tick_enabled(True);return
        distances=np.max(np.abs(actual[:,None,:]-expected[None,:,:]),axis=2)
        mapping=distances.argmin(1)
        error=float(distances[np.arange(len(actual)),mapping].max())
        union_error=float(np.abs(actual.min(0)-expected.min(0)).max())
        row={'state':STATE,'angle_deg':angle,'frames':frames,'native':native,
            'standalone_shape_mapping':mapping.tolist(),'maximum_phi_error_cm':error,
            'maximum_union_phi_error_cm':union_error,
            'minimum_bone_phi_cm':actual.min(0).tolist()}
        REPORT['states'].append(row);save()
        if union_error>.002:
            raise RuntimeError('Live collision union differs at the native query points: '+str(union_error))
        STATE+=1
        if STATE==len(QUERIES):finish();return
        MESH.get_anim_instance().set_position(STATE/30.,False)
        SOLVER.set_component_tick_enabled(True)
    except Exception:finish(traceback.format_exc())


def start():
    global HANDLE,QUERIES,EXPECTED,IDS,FIELD_MODE
    raw_path=BASELINE/'native-particles.npz';raw=np.load(raw_path)
    quality=json.loads((BASELINE/'native-quality-audit.json').read_text(encoding='utf-8'))
    fixture_path=FIXTURE/'native-convex.npz';fixture=np.load(fixture_path)
    IDS=fixture['query_particles'];EXPECTED=fixture['query_phi']
    FIELD_MODE=any(r.get('level_sets') for r in INFO['bone_colliders']['parts'])
    if FIELD_MODE:
        fields=INFO['bone_colliders']['audit']['parts']
        IDS=np.array(fields[0]['motion120_query_ids'])
        EXPECTED=np.array([r['motion120_phi_cm'] for r in fields])
    QUERIES=[raw['positions'][r['raw_sample'],IDS].astype(float) for r in quality['states']]
    if len(QUERIES)!=3:raise RuntimeError('Expected the three frozen baseline checkpoints')
    REPORT.update(query_particles=IDS.tolist(),raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest())
    world=unreal.EditorLoadingAndSavingUtils.load_map(INFO['level'])
    arm=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoNativeMuscleProbe'))[0]
    body=arm.get_editor_property('flesh_component')
    body.set_rest_collection(None)
    body.disable_simulation()
    save();unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
    HANDLE=unreal.register_slate_post_tick_callback(tick)


if __name__ in ('__main__','<run_path>'):
    import emil_process_live_collision
    emil_process_live_collision.start()
