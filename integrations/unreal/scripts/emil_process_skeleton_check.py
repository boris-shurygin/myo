"""Build and check the first process stage on stock Emil bones, without tissues or ML."""

import json
import math
import os
from pathlib import Path
import sys
import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
from emil_bench_rig import build_tracks
from emil_process_source_audit import reference, source_file

SOURCE = '/Game/Characters/Emil/Models/MusculoSkeletalSystem/skm_emil_skeleton'
ROOT = '/Game/MyoArmRigProcess/Skeleton'
CLIP = ROOT+'/A_RightElbow'


def point(component,name):
    return component.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation


def run(asset_path=SOURCE,clip_path=CLIP):
    output = Path(os.environ['MYO_FULL_SAMPLE_SESSION'])
    source_record = source_file(asset_path)
    source = unreal.load_asset(asset_path)
    bones = reference(source)
    indexed = {row['name']:row for row in bones}
    tracks,mapping = build_tracks(bones,[math.radians(index) for index in range(161)])
    clip = unreal.load_asset(clip_path)
    if clip is None:
        factory = unreal.AnimSequenceFactory()
        factory.set_editor_property('target_skeleton',source.skeleton)
        clip = unreal.AssetToolsHelpers.get_asset_tools().create_asset(clip_path.rsplit('/',1)[1],clip_path.rsplit('/',1)[0],unreal.AnimSequence,factory)
    if clip.get_editor_property('skeleton')!=source.skeleton:
        raise RuntimeError('The process clip belongs to a different source skeleton')
    controller = clip.get_editor_property('controller')
    controller.open_bracket('Process stage1: original right-arm reference and explicit elbow hinge',False)
    try:
        controller.set_frame_rate(unreal.FrameRate(150,1),False)
        controller.set_frame_rate(unreal.FrameRate(50,1),False)
        controller.set_number_of_frames(unreal.FrameNumber(160),False)
        for name,track in tracks.items():
            controller.add_bone_curve(name,False)
            if not controller.set_bone_track_keys(name,
                [unreal.Vector(*track['position_cm'])]*161,
                [unreal.Quat(*rotation) for rotation in track['rotations_xyzw']],
                [unreal.Vector(*track['scale'])]*161,False):
                raise RuntimeError('Cannot build source bone track '+name)
    finally:
        controller.close_bracket(False)
    if not unreal.EditorAssetLibrary.save_loaded_asset(clip,only_if_is_dirty=False):
        raise RuntimeError('Cannot save the separate process animation')
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_class(unreal.SkeletalMeshActor,unreal.Vector())
    component = actor.skeletal_mesh_component
    component.set_skeletal_mesh_asset(source)
    component.call_method('SetMeshDeformer',(None,))
    component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    component.override_animation_data(clip,False,False,0.,1.)
    component.get_anim_instance().set_animation_asset(clip,False,1.)
    fixed = {name:unreal.Vector(*indexed[name]['global_position_cm']) for name in ('humerus_r','ulna_r')}
    rest_forearm = (unreal.Vector(*indexed['hand_r']['global_position_cm'])-fixed['ulna_r']).length()
    states = []
    for angle in (15.,75.,120.,142.4,160.):
        component.get_anim_instance().set_position(angle/50.,False)
        # OverrideAnimationData publicly evaluates TickAnimation(0) and refreshes
        # bones. The asset is already assigned explicitly; no editor viewport or
        # private native interface is needed to evaluate this held pose.
        component.override_animation_data(clip,False,False,angle/50.,1.)
        shoulder,elbow,hand = [point(component,name) for name in ('humerus_r','ulna_r','hand_r')]
        upper,lower = elbow-shoulder,hand-elbow
        cosine = (upper.x*lower.x+upper.y*lower.y+upper.z*lower.z)/(upper.length()*lower.length())
        actual = math.degrees(math.acos(max(-1.,min(1.,cosine))))
        states.append({'requested_deg':angle,'actual_deg':actual,'angle_error_deg':abs(actual-angle),
            'shoulder_error_cm':shoulder.distance(fixed['humerus_r']),
            'elbow_error_cm':elbow.distance(fixed['ulna_r']),
            'forearm_length_error_cm':abs(lower.length()-rest_forearm),
            'points_cm':{'shoulder':shoulder.to_tuple(),'elbow':elbow.to_tuple(),'hand':hand.to_tuple()}})
    valid = all(row['angle_error_deg']<.03 and max(row['shoulder_error_cm'],row['elbow_error_cm'],row['forearm_length_error_cm'])<.001 for row in states)
    if source_file(asset_path)!=source_record: raise RuntimeError('The source bone asset changed')
    report = {'ok':valid,'stage':'native_skeleton_kinematics','source':source_record,'source_asset':asset_path,
        'bones':len(bones),'reference':bones,'animation':clip_path,'mapping':mapping,'states':states,
        'sample_rate':50,'angle_degrees_equals_frame':True,'source_reference_preserved':True,
        'physics_feedback':False,'mujoco_connected':False,'muscles_added':False,'flesh_used':False,'ml_used':False,
        'bone_surface_visually_accepted':False,'joint_axis_anatomically_accepted':False,
        'axis_definition':'Normal inferred from source upper/forearm centerlines, not an authored anatomical constraint'}
    (output/'skeleton-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not valid: raise RuntimeError('Native bone kinematics check failed; inspect skeleton-check.json')
    unreal.log('Process stage1 native skeleton kinematics passed')


if __name__=='__main__':
    run()
