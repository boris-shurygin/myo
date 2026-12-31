"""Prepare the first visual checkpoint without skin, ML or a tissue solver."""

import json
import os
from pathlib import Path
import sys
import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
from emil_process_source_audit import reference
from emil_process_right_bones import build as bones_asset
from emil_tutorial_physics import prepare as physics_materials

ROOT='/Game/MyoArmRigProcess'
LEVEL=ROOT+'/Skeleton/L_RigProcess'
TAG='MyoRigArm'


def prepare():
    bones=unreal.load_asset(bones_asset())
    clip=unreal.load_asset(ROOT+'/Skeleton/A_RightElbowV2')
    if clip is None:raise RuntimeError('Run the native skeleton check before preparing its viewer')
    materials=physics_materials(ROOT+'/Physics',ghost_opacity=.2,ghost_color=(.75,.65,.45))
    path_material=unreal.load_asset(ROOT+'/Physics/M_Activation')
    if path_material is None:
        path_material=unreal.AssetToolsHelpers.get_asset_tools().create_asset('M_Activation',ROOT+'/Physics',unreal.Material,unreal.MaterialFactoryNew())
        path_material.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_UNLIT)
        node=unreal.MaterialEditingLibrary.create_material_expression(path_material,unreal.MaterialExpressionVectorParameter)
        node.set_editor_property('parameter_name','ActivationColor')
        node.set_editor_property('default_value',unreal.LinearColor(.15,.55,1.,1.))
        unreal.MaterialEditingLibrary.connect_material_property(node,'',unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        unreal.MaterialEditingLibrary.recompile_material(path_material)
        unreal.EditorAssetLibrary.save_loaded_asset(path_material,only_if_is_dirty=False)
    path=ROOT+'/Skeleton/M_Bone'
    material=unreal.load_asset(path)
    if material is None:
        material=unreal.AssetToolsHelpers.get_asset_tools().create_asset('M_Bone',ROOT+'/Skeleton',unreal.Material,unreal.MaterialFactoryNew())
        edit=unreal.MaterialEditingLibrary
        color=edit.create_material_expression(material,unreal.MaterialExpressionConstant3Vector)
        color.set_editor_property('constant',unreal.LinearColor(.68,.62,.48,1.))
        edit.connect_material_property(color,'',unreal.MaterialProperty.MP_BASE_COLOR)
        edit.set_material_usage(material,unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH)
        edit.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material,only_if_is_dirty=False)
    muscle_material=unreal.load_asset(ROOT+'/Muscles/M_NativeReview')
    if muscle_material is None:
        muscle_material=unreal.AssetToolsHelpers.get_asset_tools().create_asset('M_NativeReview',ROOT+'/Muscles',unreal.Material,unreal.MaterialFactoryNew())
        edit=unreal.MaterialEditingLibrary
        color=edit.create_material_expression(muscle_material,unreal.MaterialExpressionConstant3Vector)
        color.set_editor_property('constant',unreal.LinearColor(.32,.025,.02,1.))
        edit.connect_material_property(color,'',unreal.MaterialProperty.MP_BASE_COLOR)
        rough=edit.create_material_expression(muscle_material,unreal.MaterialExpressionConstant)
        rough.set_editor_property('r',.47)
        edit.connect_material_property(rough,'',unreal.MaterialProperty.MP_ROUGHNESS)
        edit.recompile_material(muscle_material)
        unreal.EditorAssetLibrary.save_loaded_asset(muscle_material,only_if_is_dirty=False)
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    editor=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    world=editor.get_editor_world()
    actors=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor=actors.spawn_actor_from_class(unreal.SkeletalMeshActor,unreal.Vector())
    actor.tags=[unreal.Name(TAG)]
    actor.set_actor_label('Process stage1 - source right-arm bones')
    mesh=actor.skeletal_mesh_component
    mesh.set_skeletal_mesh_asset(bones)
    mesh.call_method('SetMeshDeformer',(None,))
    mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    mesh.override_animation_data(clip,False,False,1.5,1.)
    for index in range(mesh.get_num_materials()):mesh.set_material(index,material)
    points={row['name']:unreal.Vector(*row['global_position_cm']) for row in reference(bones)}
    center=points['ulna_r']+unreal.Vector(0,0,10)
    camera=actors.spawn_actor_from_class(unreal.CameraActor,center+unreal.Vector(-160,-120,100))
    camera.tags=[unreal.Name('MyoRigCamera')]
    camera.camera_component.set_field_of_view(42.)
    camera.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(camera.get_actor_location(),center),False)
    settings=unreal.PostProcessSettings()
    for name,value in {'override_auto_exposure_method':True,'auto_exposure_method':unreal.AutoExposureMethod.AEM_MANUAL,
        'override_auto_exposure_apply_physical_camera_exposure':True,'auto_exposure_apply_physical_camera_exposure':False,
        'override_auto_exposure_bias':True,'auto_exposure_bias':0.}.items():settings.set_editor_property(name,value)
    camera.camera_component.set_editor_property('post_process_settings',settings)
    camera.camera_component.set_editor_property('post_process_blend_weight',1.)
    for offset,intensity,priority in ((unreal.Vector(-200,-160,120),6.,1),(unreal.Vector(180,100,150),2.,0)):
        light=actors.spawn_actor_from_class(unreal.DirectionalLight,center+offset)
        light.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        light.light_component.set_intensity(intensity)
        light.light_component.set_forward_shading_priority(priority)
        light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(light.get_actor_location(),center),False)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):raise RuntimeError('Cannot save the separate process stand')
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    manifest={'stage':'skeleton','level':LEVEL,'bones':bones.get_path_name(),'animation':clip.get_path_name(),
        'reference':reference(bones),'physics_materials_root':ROOT+'/Physics','physics_materials':materials,
        'layers':{'bones':True,'muscles':False,'fat':False,'skin':False},'physics_feedback':False}
    target=project/'myo-rig-process/demo.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    output=Path(os.environ['MYO_FULL_SAMPLE_SESSION'])
    (output/'process-prepare.json').write_text(json.dumps({'ok':True,**manifest},indent=2),encoding='utf-8')


if __name__=='__main__':prepare()
