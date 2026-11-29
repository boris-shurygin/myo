"""Attach native Neural Morph inference to an existing tutorial skin component.

The caller owns animation timing, layers and cached underlying tissues. This
helper changes only the skin's deformer and its dedicated ML component. Native
Neural Morph evaluates its network and supplies native GPU morph weights.
"""

import math

import unreal


TAG = "TutorialRightMLSkin"
GRAPH = "/DeformerGraph/Deformers/DG_LinearBlendSkin_Morph_Cloth_RecomputeNormals"
STATE = globals().get("STATE", {})  # Plain paths/flags only: no retained worlds or actors.
BACKGROUND_STATE = globals().get("BACKGROUND_STATE", {})


def _trained_asset(value):
    asset = unreal.load_asset(value) if isinstance(value, str) else value
    if not isinstance(asset, unreal.MLDeformerAsset):
        raise RuntimeError("Expected a saved, trained native ML Deformer asset")
    data = unreal.AssetRegistryHelpers.get_asset_registry().get_asset_by_object_path(
        unreal.Name(asset.get_path_name()), include_only_on_disk_assets=True)
    tags = {name: data.get_tag_value(unreal.Name(name)) for name in (
        "MLDeformer.ModelType", "MLDeformer.IsTrained", "MLDeformer.Trained.SkeletalMesh",
        "MLDeformer.Trained.NumBones", "MLDeformer.Trained.NumCurves",
        "MLDeformer.Trained.NumBaseMeshVertices", "MLDeformer.MorphModel.NumMorphTargets",
        "MLDeformer.MorphModel.NumLODs")}
    if tags["MLDeformer.ModelType"] != "NeuralMorphModel":
        raise RuntimeError("The tutorial viewer requires a native NeuralMorphModel")
    if tags["MLDeformer.IsTrained"] != "True" or any(
            int(tags[key] or 0) <= 0 for key in ("MLDeformer.MorphModel.NumMorphTargets",
                                                "MLDeformer.MorphModel.NumLODs")):
        raise RuntimeError("Save the trained network and generated morph targets before viewing")
    trained_mesh = tags["MLDeformer.Trained.SkeletalMesh"]
    if not trained_mesh or trained_mesh == "None":
        raise RuntimeError("The trained asset has no native InputInfo skeletal mesh")
    return asset, tags


def trained_skin(ml_asset_path):
    """Load the saved native InputInfo skin without changing an asset or component."""
    _, tags = _trained_asset(ml_asset_path)
    path = tags["MLDeformer.Trained.SkeletalMesh"]
    mesh = unreal.load_asset(path)
    if not isinstance(mesh, unreal.SkeletalMesh) or mesh.get_path_name() != path or mesh.skeleton is None:
        raise RuntimeError("The trained native InputInfo skin is unavailable: " + path)
    return mesh


def _components(actor):
    return [component for component in actor.get_components_by_class(unreal.MLDeformerComponent)
            if TAG in map(str, component.get_editor_property("component_tags"))]


def _skin(actor, expected_path, value=None):
    meshes = actor.get_components_by_class(unreal.SkeletalMeshComponent)
    if isinstance(value, str):
        meshes = [component for component in meshes if component.get_name() == value]
    elif value is not None:
        meshes = [component for component in meshes if component == value]
    matches = [component for component in meshes if component.get_skinned_asset()
               and component.get_skinned_asset().get_path_name() == expected_path]
    if len(matches) != 1:
        raise RuntimeError("The actor must contain exactly one selected component using the trained skin mesh")
    return matches[0]


def inspect(actor):
    """Report native attachment state; rendered deformation still needs visual validation."""
    records = []
    for component in _components(actor):
        skin = component.get_skeletal_mesh_component()
        asset = component.get_deformer_asset()
        records.append({
            "component": component.get_path_name(), "active": component.is_active(),
            "tick_enabled": component.is_component_tick_enabled(),
            "weight": float(component.get_weight()),
            "asset": asset.get_path_name() if asset else None,
            "model_instance": (component.get_model_instance().get_path_name()
                               if component.get_model_instance() else None),
            "skin_component": skin.get_path_name() if skin else None,
            "skin_mesh": skin.get_skinned_asset().get_path_name() if skin and skin.get_skinned_asset() else None,
            "mesh_deformer": (skin.get_editor_property("mesh_deformer").get_path_name()
                              if skin and skin.get_editor_property("mesh_deformer") else None),
            "mesh_deformer_instance": (skin.get_mesh_deformer_instance().get_path_name()
                                       if skin and skin.get_mesh_deformer_instance() else None),
        })
    return {"actor": actor.get_path_name(), "native_ml_components": records,
            "prediction_implementation": "native Neural Morph CPU network and native GPU morph deformation",
            "visual_validation_required": True}


def validate_native(actor):
    """Read bounded native setup evidence in a finite editor validation only."""
    import ctypes
    from pathlib import Path
    from emil_tutorial_ml import _NativeTrainingAPI

    api = _NativeTrainingAPI()
    api.dlls["ml_runtime"] = ctypes.PyDLL(str(Path(api.dlls["ml"]._name).with_name("UnrealEditor-MLDeformerFramework.dll")))
    compatible = api._function("ml_runtime", "?IsCompatible@UMLDeformerModelInstance@@QEBA_NXZ",
                               ctypes.c_bool, [ctypes.c_void_p])
    initialized = api._function("ml_runtime", "?HasPostInitialized@UMLDeformerModelInstance@@QEBA_NXZ",
                                ctypes.c_bool, [ctypes.c_void_p])
    weight_data = api._function("ml_runtime", "?FindWeightData@UMLDeformerMorphModelInstance@@QEBAPEAUFExternalMorphSetWeights@@H@Z",
                                ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int32])
    records = []
    for component in _components(actor):
        instance = component.get_model_instance()
        if instance is None:
            raise RuntimeError("Native ML model instance is missing during playback")
        pointer = api.pointer(instance)
        network = api.property_text(instance, "NetworkInstance")
        record = {"component": component.get_path_name(),
                  "compatible": bool(compatible(pointer)),
                  "post_initialized": bool(initialized(pointer)),
                  "registered_lod0_weight_data": bool(weight_data(pointer, 0)),
                  "network_instance": network,
                  "weight": float(component.get_weight())}
        record["native_morph_weights"] = read_weights(actor)["components"][0]
        if (not all(record[key] for key in ("compatible", "post_initialized", "registered_lod0_weight_data"))
                or network in ("", "None") or abs(record["weight"]-1.)>1e-6):
            raise RuntimeError("Native ML setup is incomplete during playback: "+str(record))
        records.append(record)
    if len(records)!=1:
        raise RuntimeError("Expected exactly one native ML skin component during validation")
    return {"native_setup_verified": True, "components": records,
            "rendered_effect_requires_weight_comparison": True}


def read_weights(actor, lod=0):
    """Copy the public native weight value record; never inspect UObject layout."""
    import ctypes
    from pathlib import Path
    from emil_tutorial_ml import _NativeTrainingAPI

    api = _NativeTrainingAPI()  # Pins Win64 UE5.8.4 CL58902052 and the game thread.

    class FloatArray(ctypes.Structure):
        _fields_ = [("data", ctypes.POINTER(ctypes.c_float)),
                    ("num", ctypes.c_int32), ("capacity", ctypes.c_int32)]

    class ExternalMorphSetWeights(ctypes.Structure):
        # Engine/Classes/Components/ExternalMorphSet.h, in declaration order.
        # Editor NameTypes.h: WITH_CASE_PRESERVING_NAME=WITH_EDITORONLY_DATA=1,
        # UE_FNAME_OUTLINE_NUMBER=0; FName holds three uint32 values (12 bytes).
        # Natural Win64 alignment pads before its public TArray<float> member.
        _fields_ = [("name", ctypes.c_uint32*3), ("weights", FloatArray),
                    ("num_active", ctypes.c_int32), ("active_threshold", ctypes.c_float)]

    if (ctypes.sizeof(FloatArray), ctypes.sizeof(ExternalMorphSetWeights),
            ExternalMorphSetWeights.weights.offset, ExternalMorphSetWeights.num_active.offset) != (16, 40, 16, 32):
        raise RuntimeError("Installed public external morph value ABI mismatch")
    api.dlls["ml_runtime"] = ctypes.PyDLL(str(Path(api.dlls["ml"]._name).with_name("UnrealEditor-MLDeformerFramework.dll")))
    find_weights = api._function("ml_runtime", "?FindWeightData@UMLDeformerMorphModelInstance@@QEBAPEAUFExternalMorphSetWeights@@H@Z",
        ctypes.POINTER(ExternalMorphSetWeights), [ctypes.c_void_p, ctypes.c_int32])
    valid_transforms = api._function("ml_runtime", "?HasValidTransforms@UMLDeformerModelInstance@@IEBA_NXZ",
        ctypes.c_bool, [ctypes.c_void_p])
    records = []
    for component in _components(actor):
        instance, asset = component.get_model_instance(), component.get_deformer_asset()
        if not instance or not asset:
            raise RuntimeError("No initialized native ML model to inspect")
        pointer = find_weights(api.pointer(instance), int(lod))
        if not pointer:
            raise RuntimeError("Native FindWeightData has no weights for this LOD")
        # The returned pointer addresses this documented public value record,
        # not a guessed offset in an opaque engine model/component object.
        value = pointer.contents
        count = value.weights.num
        data = unreal.AssetRegistryHelpers.get_asset_registry().get_asset_by_object_path(
            unreal.Name(asset.get_path_name()), include_only_on_disk_assets=True)
        expected = int(data.get_tag_value(unreal.Name("MLDeformer.MorphModel.NumMorphTargets")) or 0)
        if not (0 < count == expected <= 4096 and count <= value.weights.capacity and
                bool(value.weights.data) and 0 <= value.num_active <= count and
                math.isfinite(value.active_threshold) and 0. <= value.active_threshold <= 1.):
            raise RuntimeError("Native external morph record failed bounded shape/active-count validation")
        weights = [float(value.weights.data[index]) for index in range(count)]
        if not all(map(math.isfinite, weights)):
            raise RuntimeError("Native external morph weights contain nonfinite values")
        records.append({"component": component.get_path_name(), "lod": int(lod),
            "has_valid_transforms": bool(valid_transforms(api.pointer(instance))),
            "component_tick_enabled": component.is_component_tick_enabled(),
            "predicted_skin_lod": component.get_skeletal_mesh_component().get_predicted_lod_level(),
            "game_paused": unreal.GameplayStatics.is_game_paused(actor),
            "count": count, "num_active": value.num_active, "active_threshold": value.active_threshold,
            "weights": weights, "mean_morph_weight": weights[0],
            "min": min(weights), "max": max(weights),
            "rms": math.sqrt(sum(weight*weight for weight in weights)/count),
            "above_active_threshold": sum(abs(weight) >= value.active_threshold for weight in weights),
            "component_weight": float(component.get_weight())})
    return {"components": records,
        "source": "UMLDeformerMorphModelInstance::FindWeightData -> public FExternalMorphSetWeights",
        "num_active_scope": "Game-thread cached count; SkeletalRenderGPUSkin recalculates it on its render-data copy",
        "console_variables": {name: unreal.SystemLibrary.get_console_variable_float_value(name) for name in (
            "MLDeformer.ForceWeight", "r.MorphTarget.Enable", "r.MorphTarget.Mode", "r.MorphTarget.WeightThreshold")},
        "uobject_layout_read": False, "mutated_native_state": False}


def set_weight(actor, weight):
    """Change the existing native component's blend for a held-pose comparison."""
    if not math.isfinite(weight) or not 0.<=weight<=1.:
        raise ValueError("ML blend weight must be within0..1")
    components = _components(actor)
    if len(components)!=1:
        raise RuntimeError("Expected exactly one tutorial ML skin component")
    components[0].set_weight(float(weight))
    return float(components[0].get_weight())


def refresh_render_data(actor):
    """Request the documented end-of-frame upload for a held-pose ML comparison."""
    import ctypes
    from pathlib import Path
    from emil_tutorial_ml import _NativeTrainingAPI

    api = _NativeTrainingAPI()
    api.dlls["engine"] = ctypes.PyDLL(str(Path(api.dlls["core"]._name).with_name("UnrealEditor-Engine.dll")))
    mark = api._function("engine", "?MarkRenderDynamicDataDirty@UActorComponent@@QEAAXXZ",
                         None, [ctypes.c_void_p])
    components = _components(actor)
    if len(components) != 1:
        raise RuntimeError("Expected one native ML skin for the render upload request")
    skin = components[0].get_skeletal_mesh_component()
    if skin is None:
        raise RuntimeError("Native ML skin component is missing")
    mark(api.pointer(skin))
    return {"component": skin.get_path_name(), "api": "UActorComponent::MarkRenderDynamicDataDirty",
            "scope": "End-of-frame native render data upload; weights and geometry are unchanged"}


def evaluate_held_pose(actor):
    """Evaluate the official native model at a stopped diagnostic pose, with dt0."""
    import ctypes
    from emil_tutorial_ml import _NativeTrainingAPI

    components = _components(actor)
    if len(components) != 1:
        raise RuntimeError("Expected one native ML component for the held-pose diagnostic")
    component = components[0]
    skin, instance = component.get_skeletal_mesh_component(), component.get_model_instance()
    if skin is None or instance is None or skin.is_playing():
        raise RuntimeError("Stop the skin animation before a held-pose native evaluation")
    position = float(skin.get_position())
    before = read_weights(actor)
    api = _NativeTrainingAPI()
    tick = api._function("ml_runtime", "?Tick@UMLDeformerModelInstance@@UEAAXMM@Z", None,
                         [ctypes.c_void_p, ctypes.c_float, ctypes.c_float])
    tick(api.pointer(instance), 0., float(component.get_weight()))
    after = read_weights(actor)
    if abs(float(skin.get_position())-position) > 1e-7:
        raise RuntimeError("Zero-time ML evaluation advanced the stopped source animation")
    return {"before": before, "after": after, "render_upload": refresh_render_data(actor),
            "native_api": "UMLDeformerModelInstance::Tick(0, component weight)",
            "source_time_s": position, "source_animation_advanced": False,
            "fem_executed": False, "scope": "Held diagnostic only; native inference and weight application"}


def background_rendering(enable=True):
    """Temporarily remove Epic's background viewport throttle, without SaveConfig."""
    from emil_tutorial_ml import _NativeTrainingAPI, _isolated_ml_desktop

    _isolated_ml_desktop()
    cls = unreal.load_class(None, "/Script/UnrealEd.EditorPerformanceSettings")
    if cls is None:
        raise RuntimeError("Native editor performance settings are unavailable")
    settings = unreal.get_default_object(unreal.get_type_from_class(cls))
    api = _NativeTrainingAPI()
    current = api.property_text(settings, "bThrottleCPUWhenNotForeground") == "True"
    if enable:
        BACKGROUND_STATE.setdefault("previous_throttle", current)
        desired = False
    else:
        if "previous_throttle" not in BACKGROUND_STATE:
            return {"restored": False, "reason": "No temporary background override was installed"}
        desired = BACKGROUND_STATE["previous_throttle"]
    # Direct native property import matches the mutable CDO assignment in
    # AutomationEditorCommon.cpp1459. EditorEngine reads the flag every frame.
    # Bypass UI settings-change broadcasts; no PostEditChange or SaveConfig.
    if not api.import_property(settings, "bThrottleCPUWhenNotForeground", str(desired)):
        raise RuntimeError("Could not update the temporary native background render setting")
    actual = api.property_text(settings, "bThrottleCPUWhenNotForeground") == "True"
    if actual != desired:
        raise RuntimeError("Native background rendering setting did not match the request")
    if not enable:
        BACKGROUND_STATE.clear()
    return {"throttle_cpu_when_not_foreground": actual, "temporary_override": bool(enable),
            "previous_throttle": current, "save_config_called": False,
            "requires_restore": bool(enable), "os_focus_or_desktop_changed": False}


def activate(actor, ml_asset_path, skin=None, graph_path=GRAPH, weight=1.):
    """Use an already trained matching skin; keep other tissue components untouched."""
    if not math.isfinite(weight) or not 0. <= weight <= 1.:
        raise ValueError("ML blend weight must be within0..1")
    asset, tags = _trained_asset(ml_asset_path)
    target = _skin(actor, tags["MLDeformer.Trained.SkeletalMesh"], skin)
    graph = unreal.load_asset(graph_path) if graph_path else None
    if graph_path and not isinstance(graph, unreal.MeshDeformer):
        raise RuntimeError("Native mesh deformer graph is unavailable: " + graph_path)
    dedicated = _components(actor)
    if len(dedicated) > 1:
        raise RuntimeError("Multiple tutorial ML skin components are attached")
    for other in actor.get_components_by_class(unreal.MLDeformerComponent):
        if other not in dedicated and other.is_active() and other.get_skeletal_mesh_component() == target:
            raise RuntimeError("Another active ML component already targets this skin")
    key = actor.get_path_name()
    if key not in STATE:
        previous = target.get_editor_property("mesh_deformer")
        STATE[key] = {"skin_name": target.get_name(),
                      "previous_graph": previous.get_path_name() if previous else None,
                      "previous_override": bool(target.get_editor_property("set_mesh_deformer"))}
    elif STATE[key]["skin_name"] != target.get_name():
        raise RuntimeError("Deactivate the current tutorial ML skin before selecting another component")
    target.call_method("SetMeshDeformer", (graph,))
    try:
        if dedicated:
            component = dedicated[0]
        else:
            # UFUNCTION ScriptNoExport prevents a generated Python wrapper; the
            # native reflected AddComponentByClass still creates and registers it.
            component = actor.call_method("AddComponentByClass", (
                unreal.MLDeformerComponent.static_class(), True, unreal.Transform(), False))
            if not isinstance(component, unreal.MLDeformerComponent):
                raise RuntimeError("Could not create/register the native ML Deformer component")
            component.set_editor_property("component_tags", [unreal.Name(TAG)])
        # Reflected SetDeformerAsset selects the exact trained mesh and calls
        # non-reflected SetupComponent, including its skeletal tick prerequisite.
        component.set_deformer_asset(asset)
        component.activate(False)
        component.set_weight(float(weight))
        component.set_component_tick_enabled(True)
        if component.get_skeletal_mesh_component() != target or component.get_model_instance() is None:
            raise RuntimeError("Native ML initialization did not select the expected trained skin")
    except Exception:
        deactivate(actor)
        raise
    report = inspect(actor)
    report["trained_asset_tags"] = tags
    report["training_inputs"] = "bone rotations" if int(tags["MLDeformer.Trained.NumCurves"] or 0) == 0 else "bone rotations and trained animation curves"
    return report


def deactivate(actor):
    """Release native inference and restore the skin's previous deformer override."""
    for component in _components(actor):
        component.set_weight(0.)
        component.deactivate()
        component.set_deformer_asset(None)
        component.set_component_tick_enabled(False)
    previous = STATE.pop(actor.get_path_name(), None)
    if previous:
        target = next((component for component in actor.get_components_by_class(unreal.SkeletalMeshComponent)
                       if component.get_name() == previous["skin_name"]), None)
        if target:
            graph = unreal.load_asset(previous["previous_graph"]) if previous["previous_graph"] else None
            target.call_method("SetMeshDeformer", (graph,))
            target.set_editor_property("set_mesh_deformer", previous["previous_override"])
    return inspect(actor)


def source_time(elapsed_seconds, duration=3., ping_pong=True):
    """Return an original-clip0..3s time for the caller's existing pose/cache clock."""
    if not math.isfinite(elapsed_seconds) or not math.isfinite(duration) or duration <= 0.:
        raise ValueError("Use a finite elapsed time and positive clip duration")
    if ping_pong:
        phase = max(0., elapsed_seconds) % (2.*duration)
        return duration - abs(duration-phase)
    return max(0., elapsed_seconds) % duration
