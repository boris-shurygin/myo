"""Render only the right arm while retaining stock mesh IDs and ML bindings."""

import unreal

ROOT = '/Game/MyoFullSample/ArmBench'


def right_arm_materials(mesh, reference):
    edit = unreal.MaterialEditingLibrary
    assets = unreal.EditorAssetLibrary
    material = unreal.load_asset(ROOT+'/M_RightArmSkin')
    if material is None:
        material = assets.duplicate_asset('/Game/Characters/Emil/Materials/Skin/M_Skin', ROOT+'/M_RightArmSkin')
        old = edit.get_material_property_input_node(material, unreal.MaterialProperty.MP_OPACITY_MASK)
        output = edit.get_material_property_input_node_output_name(material, unreal.MaterialProperty.MP_OPACITY_MASK)
        rest = edit.create_material_expression(material, unreal.MaterialExpressionPreSkinnedPosition, -800, 900)
        mask = edit.create_material_expression(material, unreal.MaterialExpressionCustom, -600, 900)
        mask.set_editor_property('output_type', unreal.CustomMaterialOutputType.CMOT_FLOAT1)
        item = unreal.CustomInput()
        item.set_editor_property('input_name', 'P')
        mask.set_editor_property('inputs', [item])
        points = {row['name']:row['global_position_cm'] for row in reference}
        def vector(name):
            return 'float3('+','.join(format(v,'.8f') for v in points[name])+')'
        # A rest-space visibility cut only: no new skinning, attachments or
        # deformation. Keep the complete right arm and cut its shoulder cap.
        code = []
        for index,(a,b,radius) in enumerate((('humerus_r','ulna_r',11.),('ulna_r','hand_r',9.))):
            code += [f'float3 A{index}={vector(a)}, B{index}={vector(b)};',
                f'float3 V{index}=B{index}-A{index};',
                f'float D{index}=length(P-A{index}-V{index}*saturate(dot(P-A{index},V{index})/dot(V{index},V{index})));']
        code += [f'float H=length(P-{vector("hand_r")});',
            'return (P.x < -20.0 && (D0 < 11.0 || D1 < 9.0 || H < 18.0)) ? 1.0 : 0.0;']
        mask.set_editor_property('code','\n'.join(code))
        if not edit.connect_material_expressions(rest,'',mask,'P'):
            raise RuntimeError('Cannot connect pre-skinned position')
        node = mask
        if old is not None:
            node = edit.create_material_expression(material,unreal.MaterialExpressionMultiply,-300,900)
            if not edit.connect_material_expressions(old,output,node,'A') or not edit.connect_material_expressions(mask,'',node,'B'):
                raise RuntimeError('Cannot preserve stock opacity mask')
        if not edit.connect_material_property(node,'',unreal.MaterialProperty.MP_OPACITY_MASK):
            raise RuntimeError('Cannot connect the right-arm visibility mask')
    expressions = [obj for obj in unreal.ObjectIterator(unreal.MaterialExpression) if obj.get_outer()==material]
    rest = next(obj for obj in expressions if isinstance(obj,unreal.MaterialExpressionPreSkinnedPosition))
    mask = next(obj for obj in expressions if isinstance(obj,unreal.MaterialExpressionCustom))
    mask.set_editor_property('code',mask.get_editor_property('code').replace('P.x < -11.0','P.x < -20.0'))
    interpolators = [obj for obj in expressions if isinstance(obj,unreal.MaterialExpressionVertexInterpolator)]
    interpolator = interpolators[0] if interpolators else edit.create_material_expression(
        material,unreal.MaterialExpressionVertexInterpolator,-700,900)
    # Pre-skinned coordinates exist in the vertex shader. Interpolate the
    # coordinates, then evaluate the geometric visibility cut per pixel.
    if not edit.connect_material_expressions(rest,'',interpolator,'') or not edit.connect_material_expressions(interpolator,'',mask,'P'):
        raise RuntimeError('Cannot interpolate rest-space coordinates')
    edit.recompile_material(material)
    assets.save_loaded_asset(material,only_if_is_dirty=False)
    instance = unreal.load_asset(ROOT+'/MI_RightArmSkin')
    if instance is None:
        instance = assets.duplicate_asset('/Game/Characters/Emil/Materials/Skin/MI_Emil_Body',ROOT+'/MI_RightArmSkin')
        edit.set_material_instance_parent(instance,material)
    edit.update_material_instance(instance)
    assets.save_loaded_asset(instance,only_if_is_dirty=False)
    # The same compiled skeletal material masks head/eye slots spatially too.
    # A generic zero-opacity material can fall back to grey in an uncooked game
    # when its skeletal usage permutation was never compiled.
    for index in range(len(mesh.get_skinned_asset().materials)):
        mesh.set_material(index,instance)
    return {'material':instance.get_path_name(),'mesh_modified':False,'rest_space_visibility_cut':True}
