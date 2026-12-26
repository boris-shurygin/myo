"""Preview the unmodified full-sample body and its supplied ML model."""

import json
from pathlib import Path
import unreal

BODY = '/Game/Characters/Emil/Models/Body/skm_Emil'
MODEL = '/Game/Characters/Emil/Deformers/MLD_NMMl_flesh_upperBody'
CLIP = '/Game/Characters/Emil/Animation/MLD_test/Emil_UpperBodyROM'
BENCH_CLIP = '/Game/MyoFullSample/ArmBench/A_RightElbow'
TAG = 'MyoFullSampleBody'


def evaluate_editor_pose(mesh):
    """Synchronously sample a held pose using public, version-checked UE APIs."""
    import ctypes
    import emil_full_sample_preview as state
    if not hasattr(state,'POSE_API'):
        from emil_tutorial_ml import _NativeTrainingAPI
        api = _NativeTrainingAPI()
        api.dlls['engine'] = ctypes.PyDLL(str(Path(api.dlls['core']._name).with_name('UnrealEditor-Engine.dll')))
        tick = api._function('engine','?TickAnimation@USkeletalMeshComponent@@QEAAXM_N@Z',None,
            [ctypes.c_void_p,ctypes.c_float,ctypes.c_bool])
        refresh = api._function('engine','?RefreshBoneTransforms@USkeletalMeshComponent@@UEAAXPEAUFActorComponentTickFunction@@@Z',None,
            [ctypes.c_void_p,ctypes.c_void_p])
        state.POSE_API = api,tick,refresh
    api,tick,refresh = state.POSE_API
    tick(api.pointer(mesh),0.,False)
    refresh(api.pointer(mesh),None)


def world():
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor is not None:
        return editor.get_game_world() or editor.get_editor_world()
    return unreal.find_object(None,'/Game/MyoFullSample/ArmBench/L_RightArm.L_RightArm')


def find_body():
    matches = unreal.GameplayStatics.get_all_actors_with_tag(world(), unreal.Name(TAG))
    if len(matches) != 1:
        raise RuntimeError('Expected exactly one owned full-sample body')
    actor = matches[0]
    return actor, actor.get_components_by_class(unreal.SkeletalMeshComponent)[0]


def ensure_model():
    actor,mesh = find_body()
    mesh.call_method('SetMeshDeformer',(unreal.load_asset(
        '/Game/Characters/Emil/Deformers/DG_LBS_Morph_RecomputeNormals'),))
    mesh.call_method('SetUpdateAnimationInEditor',(True,))
    models = actor.get_components_by_class(unreal.MLDeformerComponent)
    if not models:
        component = actor.call_method('AddComponentByClass',
            (unreal.MLDeformerComponent.static_class(),True,unreal.Transform(),False))
        component.set_deformer_asset(unreal.load_asset(MODEL))
        models = [component]
    if len(models)!=1: raise RuntimeError('Expected exactly one native body model')
    component = models[0]
    component.activate(False)
    component.set_component_tick_enabled(True)
    component.set_weight(1.)
    if component.get_skeletal_mesh_component()!=mesh or component.get_model_instance() is None:
        raise RuntimeError('The stock model has not bound to the stock body')
    return {'native_component':True,'instance_class':component.get_model_instance().get_class().get_name()}


def setup():
    current = world()
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    matches = unreal.GameplayStatics.get_all_actors_with_tag(current, unreal.Name(TAG))
    actor = matches[0] if len(matches) == 1 else actors.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector())
    actor.set_actor_label('Full sample Emil - original body and model')
    actor.tags = [unreal.Name(TAG)]
    mesh = actor.skeletal_mesh_component
    source = unreal.load_asset(BODY)
    mesh.set_skeletal_mesh_asset(source)
    if mesh.get_skinned_asset() != source:
        mesh.call_method('SetSkinnedAssetAndUpdate', (source, True))
    mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    mesh.visibility_based_anim_tick_option = unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES
    mesh.call_method('SetUpdateAnimationInEditor', (True,))
    mesh.set_component_tick_enabled(True)
    graph = source.get_editor_property('default_mesh_deformer') or unreal.load_asset(
        '/Game/Characters/Emil/Deformers/DG_LBS_Morph_RecomputeNormals')
    mesh.call_method('SetMeshDeformer', (graph,))
    clip = unreal.load_asset(CLIP)
    mesh.override_animation_data(clip, False, False, 0., 1.)
    instance = mesh.get_anim_instance()
    if instance is None:
        raise RuntimeError('Source animation instance did not initialize')
    instance.set_position(0., False)
    model = actor.call_method('AddComponentByClass',
        (unreal.MLDeformerComponent.static_class(), True, unreal.Transform(), False))
    model.set_deformer_asset(unreal.load_asset(MODEL))
    model.activate(False)
    model.set_weight(1.)
    model.set_component_tick_enabled(True)
    if model.get_skeletal_mesh_component() != mesh or model.get_model_instance() is None:
        raise RuntimeError('Original ML model did not bind to its original skeletal mesh')
    center, extent = actor.get_actor_bounds(False, False)
    eye = center + unreal.Vector(300., -300., 70.)
    camera = actors.spawn_actor_from_class(unreal.CameraActor, eye)
    camera.tags = [unreal.Name('MyoFullSampleCamera')]
    rotation = unreal.MathLibrary.find_look_at_rotation(eye, center)
    camera.set_actor_rotation(rotation, False)
    camera.camera_component.set_field_of_view(42.)
    settings = unreal.PostProcessSettings()
    for key, value in {'override_auto_exposure_method':True,
        'auto_exposure_method':unreal.AutoExposureMethod.AEM_MANUAL,
        'override_auto_exposure_apply_physical_camera_exposure':True,
        'auto_exposure_apply_physical_camera_exposure':False,
        'override_auto_exposure_bias':True, 'auto_exposure_bias':0.}.items():
        settings.set_editor_property(key, value)
    camera.camera_component.set_editor_property('post_process_settings', settings)
    camera.camera_component.set_editor_property('post_process_blend_weight', 1.)
    unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).set_level_viewport_camera_info(eye, rotation)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(camera)
    for position, intensity in ((eye, 6.), (center+unreal.Vector(-200., 100., 100.), 2.)):
        light = actors.spawn_actor_from_class(unreal.DirectionalLight, position)
        light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position, center), False)
        light.light_component.set_editor_property('intensity', intensity)
    return inspect()


def inspect():
    actor, mesh = find_body()
    source = mesh.get_skinned_asset()
    models = actor.get_components_by_class(unreal.MLDeformerComponent)
    reference = []
    if hasattr(unreal, 'SkeletonModifier'):
        modifier = unreal.SkeletonModifier()
        modifier.set_skeletal_mesh(source)
        for name in modifier.get_all_bone_names():
            local = modifier.get_bone_transform(name, False)
            global_pose = modifier.get_bone_transform(name, True)
            reference.append({'name':str(name), 'parent':str(modifier.get_parent_name(name)),
                'local_position_cm':local.translation.to_tuple(), 'local_rotation_xyzw':local.rotation.to_tuple(),
                'local_scale':local.scale3d.to_tuple(), 'global_position_cm':global_pose.translation.to_tuple(),
                'global_rotation_xyzw':global_pose.rotation.to_tuple()})
    graph = source.get_editor_property('default_mesh_deformer')
    return {'mesh':source.get_path_name(), 'bones':mesh.get_num_bones(), 'reference':reference,
        'animation':mesh.animation_data.anim_to_play.get_path_name() if mesh.animation_data.anim_to_play else None,
        'position':mesh.get_position(), 'default_graph':graph.get_path_name() if graph else None,
        'materials':[str(slot.material_slot_name) for slot in source.materials],
        'current_bones':{name:{'position_cm':mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple(),
            'local_rotation_xyzw':mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_PARENT_BONE_SPACE).rotation.to_tuple()}
            for name in ('root','humerus_r','ulna_r','hand_r')},
        'models':[{'asset':m.get_editor_property('deformer_asset').get_path_name(), 'weight':m.get_weight(),
            'bound_to_source':m.get_skeletal_mesh_component() == mesh} for m in models]}


def dispatch(request):
    action = request.get('action', 'inspect')
    if action == 'ensure_model':
        return ensure_model()
    if action == 'new_map':
        import emil_full_sample_preview as state
        state.CAPTURE_TASK = None
        import emil_full_sample_live
        if emil_full_sample_live.ACTIVE is not None:
            emil_full_sample_live.ACTIVE.close()
            emil_full_sample_live.ACTIVE = None
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        return setup()
    if action == 'crop':
        import importlib
        import emil_full_sample_materials
        right_arm_materials = importlib.reload(emil_full_sample_materials).right_arm_materials
        actor, mesh = find_body()
        return right_arm_materials(mesh,inspect()['reference'])
    if action == 'save':
        actor, mesh = find_body()
        mesh.animation_data.saved_position = mesh.get_position()
        level = '/Game/MyoFullSample/ArmBench/L_RightArm'
        if not unreal.EditorLoadingAndSavingUtils.save_map(world(),level):
            raise RuntimeError('Cannot save the separate arm map')
        return {'level':level,'previous_viewer_modified':False}
    if action == 'bench':
        import math
        from emil_bench_rig import build_tracks
        actor, mesh = find_body()
        reference = inspect()['reference']
        if not reference:
            raise RuntimeError('No verified source reference skeleton')
        clip = unreal.load_asset(BENCH_CLIP)
        created = clip is None
        if clip is None:
            factory = unreal.AnimSequenceFactory()
            factory.set_editor_property('target_skeleton', mesh.get_skinned_asset().skeleton)
            clip = unreal.AssetToolsHelpers.get_asset_tools().create_asset('A_RightElbow',
                '/Game/MyoFullSample/ArmBench', unreal.AnimSequence, factory)
        if created or abs(clip.get_play_length()-3.2)>1.e-4:
            tracks, mapping = build_tracks(reference,[math.radians(index) for index in range(161)])
            controller = clip.get_editor_property('controller')
            if request.get('recover_open_bracket'):
                controller.close_bracket(False)
            controller.open_bracket('Fixed source shoulder, MuJoCo elbow renderer boundary',False)
            controller.set_frame_rate(unreal.FrameRate(150,1),False)
            controller.set_frame_rate(unreal.FrameRate(50,1),False)
            controller.set_number_of_frames(unreal.FrameNumber(160),False)
            for name, track in tracks.items():
                controller.add_bone_curve(name,False)
                if not controller.set_bone_track_keys(name,
                    [unreal.Vector(*track['position_cm'])]*161,
                    [unreal.Quat(*rotation) for rotation in track['rotations_xyzw']],
                    [unreal.Vector(*track['scale'])]*161,False):
                    raise RuntimeError('Cannot build reference-preserving track: '+name)
            controller.close_bracket(False)
            unreal.EditorAssetLibrary.save_loaded_asset(clip,only_if_is_dirty=False)
            metadata = {'reference':reference,'mapping':mapping,'animation':clip.get_path_name(),
                'sample_rate':50, 'angle_degrees_equals_frame':True, 'physics_feedback':False}
            if globals().get('SESSION_OUTPUT'):
                (Path(SESSION_OUTPUT)/'right-arm-rig.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        mesh.override_animation_data(clip,False,False,float(request.get('angle',75.))/50.,1.)
        # OverrideAnimationData does not replace an already initialized SingleNode
        # asset when the animation mode stays unchanged.
        mesh.get_anim_instance().set_animation_asset(clip,False,1.)
        mesh.get_anim_instance().set_position(float(request.get('angle',75.))/50.,False)
        mesh.call_method('SetUpdateAnimationInEditor',(True,))
        evaluate_editor_pose(mesh)
        return inspect()
    if action == 'source_graph':
        actor, mesh = find_body()
        # Read back from BP_Emil's native component template before selecting this graph.
        graph = unreal.load_asset('/Game/Characters/Emil/Deformers/DG_LBS_Morph_RecomputeNormals')
        mesh.call_method('SetMeshDeformer', (graph,))
        return {'applied_source_component_graph':graph.get_path_name()}
    if action == 'frame_arm':
        actor, mesh = find_body()
        shoulder, elbow, hand = [mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_WORLD).translation
            for name in ('humerus_r','ulna_r','hand_r')]
        upper = elbow-shoulder
        lower = hand-elbow
        front = unreal.Vector(upper.y*lower.z-upper.z*lower.y,
            upper.z*lower.x-upper.x*lower.z,upper.x*lower.y-upper.y*lower.x)
        front /= front.length()
        front *= float(request.get('side',-1.))
        up = shoulder-elbow
        up /= up.length()
        center = shoulder-up*30.
        eye = center+front*float(request.get('distance',125.))+up*12.
        camera = unreal.GameplayStatics.get_all_actors_with_tag(world(),unreal.Name('MyoFullSampleCamera'))[0]
        rotation = unreal.MathLibrary.make_rot_from_xz(center-eye,up)
        camera.set_actor_location(eye,False,True)
        camera.set_actor_rotation(rotation,False)
        unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).set_level_viewport_camera_info(eye,rotation)
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(camera)
        for index,light in enumerate(unreal.GameplayStatics.get_all_actors_of_class(world(),unreal.DirectionalLight)):
            position = eye if index==0 else center-front*100.+unreal.Vector(0.,80.,90.)
            light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position,center),False)
            light.light_component.set_forward_shading_priority(1 if index==0 else 0)
        return {'eye':eye.to_tuple(),'center':center.to_tuple()}
    if action == 'source_settings':
        from emil_tutorial_ml import _NativeTrainingAPI
        api = _NativeTrainingAPI()
        asset = unreal.load_asset(MODEL)
        native_models = [obj for obj in unreal.ObjectIterator(unreal.MLDeformerModel) if obj.get_outer() == asset]
        if len(native_models) != 1:
            return {'model_reference':api.property_text(asset,'Model'),
                'models':[{'path':obj.get_path_name(),'class':obj.get_class().get_name()} for obj in native_models]}
        native_model = native_models[0]
        model_info = {'class':native_model.get_class().get_name(), 'path':native_model.get_path_name(),
            'properties':{name:api.property_text(native_model,name) for name in (
                'BoneIncludeList','CurveIncludeList','NumBaseMeshVerts','NumTargetMeshVerts')},
            'training_inputs':[entry.export_text() for entry in native_model.get_editor_property('training_input_anims')]}
        blueprint_path = '/Game/Characters/Emil/Blueprints/BP_Emil'
        blueprint = unreal.load_asset(blueprint_path)
        templates = []
        for component in unreal.ObjectIterator(unreal.SkeletalMeshComponent):
            if component.get_path_name().startswith(blueprint_path + '.'):
                source = component.get_skinned_asset()
                row = {'component':component.get_path_name(), 'asset':source.get_path_name() if source else None}
                for name in ('MeshDeformer','AnimClass','PostProcessAnimInstanceClass'):
                    try:
                        row[name] = api.property_text(component,name)
                    except RuntimeError as error:
                        row[name] = str(error)
                templates.append(row)
        return {'model':model_info, 'source_templates':templates}
    if action == 'setup':
        return setup()
    if action == 'pose':
        actor, mesh = find_body()
        models = actor.get_components_by_class(unreal.MLDeformerComponent)
        if len(models)!=1: raise RuntimeError('Call ensure_model after reloading the editor map')
        mesh.get_anim_instance().set_position(float(request.get('time', 0.)), False)
        evaluate_editor_pose(mesh)
        for model in models:
            model.set_weight(float(request.get('weight', 1.)))
        return inspect()
    if action == 'capture':
        cameras = unreal.GameplayStatics.get_all_actors_with_tag(world(), unreal.Name('MyoFullSampleCamera'))
        if len(cameras) != 1:
            raise RuntimeError('Expected an owned camera')
        path = Path(request['path']).resolve()
        root = Path(__file__).resolve().parents[3] / '.cache/unreal'
        if not path.is_relative_to(root):
            raise ValueError('Capture outside workspace cache')
        path.parent.mkdir(parents=True, exist_ok=True)
        task = unreal.AutomationLibrary.take_high_res_screenshot(1280,720,str(path),
            camera=cameras[0],delay=.35,force_game_view=True)
        import emil_full_sample_preview as state
        state.CAPTURE_TASK = task
        return {'capture':str(path)}
    return inspect()


if 'REQUEST' in globals():
    RESULT = dispatch(REQUEST)
    if globals().get('SESSION_OUTPUT'):
        (Path(SESSION_OUTPUT) / 'body-preview.json').write_text(json.dumps(RESULT,indent=2),encoding='utf-8')
