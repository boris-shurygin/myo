"""Prepared fixed-hinge native ML surfaces driven only by live physical snapshots.

Editor preparation writes a new private map and a fingerprinted manifest. Runtime
creates three independent native ML components; no Flesh solver or cache runs.
"""

import hashlib
import json
import math
from pathlib import Path
import traceback

import unreal


PROJECT = Path(__file__).resolve().parents[3]
CONTENT = PROJECT/"integrations/unreal/MyoD1/Content"
ROOT = "/Game/Generated/EmilTutorialRight/InteractiveV1"
LEVEL = ROOT+"/L_RightInteractiveViewerV1"
DATA = PROJECT/"data/epic/emil/tutorial-right/interactive"
MANIFEST = DATA.parent/"interactive.json"
TAG = "InteractiveArm"
CURVES = ("BicepsActivation","BrachialisActivation","TricepsActivation")
ROLES = ("Muscles","Fat","Skin")
GRAPH = "/DeformerGraph/Deformers/DG_LinearBlendSkin_Morph_Cloth_RecomputeNormals"


def fingerprint(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    return {"path":str(path),"sha256":digest,"size_bytes":path.stat().st_size}


def package_file(path,extension=".uasset"):
    package = str(path).split(".",1)[0]
    if not package.startswith("/Game/"): raise ValueError("Expected a saved project asset")
    result = (CONTENT/package[len("/Game/"):]).with_suffix(extension).resolve()
    if not result.is_relative_to(CONTENT.resolve()): raise ValueError("Asset escapes project Content")
    return result


def load(path,kind):
    result = unreal.load_asset(path)
    if not isinstance(result,kind): raise RuntimeError("Missing prepared native asset: "+str(path))
    return result


def _dot(first,second):
    return sum(a*b for a,b in zip(first,second))


def _unit(values):
    length = math.sqrt(_dot(values,values))
    if not math.isfinite(length) or length<1e-12: raise RuntimeError("Degenerate native bone vector/quaternion")
    return [value/length for value in values]


def physical_input(envelope,*,allow_fixture=False):
    packet = envelope["packet"]
    fixture = envelope.get("schema")=="myo.emil_renderer_fixture.v1"
    if (packet.get("schema")!="myo.character_state.v2"
            or fixture and (not allow_fixture or not envelope.get("renderer_diagnostic_fixture"))
            or not fixture and envelope.get("schema")!="myo.emil_interactive.v1"):
        raise ValueError("The interactive renderer requires unchanged v2 physical telemetry")
    muscles = {item["name"]:item for item in packet["muscles"]}
    expected = {"BIClong","BICshort","BRA","TRIlong","TRIlat","TRImed"}
    if set(muscles)!=expected: raise ValueError("The physical six-muscle identity changed")
    angle = math.degrees(packet["joints"][0]["angle_rad"])
    activations = {name:float(muscles[name]["activation"]) for name in expected}
    if (not math.isfinite(angle) or any(not math.isfinite(value) or not 0.<=value<=1.
                                      for value in activations.values())):
        raise ValueError("Nonfinite or unsupported physical angle/activation")
    return {"input_sequence":packet["sequence"],"simulation_time_s":packet["simulation_time_s"],
        "input_kind":"renderer_activation_fixture" if fixture else "physical",
        "fixture_phase":envelope["renderer_diagnostic_fixture"]["phase"] if fixture else None,
        "angle_degrees":angle,"curves":{
            "BicepsActivation":(activations["BIClong"]+activations["BICshort"])/2.,
            "BrachialisActivation":activations["BRA"],
            "TricepsActivation":sum(activations[name] for name in ("TRIlong","TRIlat","TRImed"))/3.}}


def _tagged(world,kind,tag):
    return [actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world,kind)
            if tag in map(str,actor.tags)]


def _rig_info():
    path = DATA/"rig.json"
    if not path.is_file(): raise RuntimeError("Prepare and verify the independent fixed-hinge rig first")
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result.get("bone_count")!=87 or result.get("mapping",{}).get("changed_local_tracks")!=["ulna_r"]
            or tuple(result.get("curves",()))!=CURVES):
        raise RuntimeError("The prepared rig does not match the fixed87-bone/three-curve contract")
    for record in result["protected"].values():
        if fingerprint(record["path"])!=record: raise RuntimeError("The original rig source differs from its provenance")
    return result


def _editor_only():
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None: raise RuntimeError("End PIE before preparing the private viewer")
    return editor


def _animation(mesh,clip,time_s):
    mesh.visibility_based_anim_tick_option = unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES
    mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    mesh.set_component_tick_enabled(True)
    mesh.override_animation_data(clip,False,False,time_s,1.)
    instance = mesh.get_anim_instance()
    if instance is None: raise RuntimeError("The prepared mesh did not initialize a native SingleNode instance")
    instance.set_animation_asset(clip,False,1.)
    mesh.stop()
    instance.set_position(time_s,False)
    for name in CURVES: instance.set_preview_curve_override(unreal.Name(name),0.,False)
    return instance


def _camera_and_lights(world,rig):
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    reference = {row["name"]:row for row in rig["reference"]}
    shoulder,elbow,hand = [unreal.Vector(*reference[name]["global_position_cm"])
                          for name in ("humerus_r","ulna_r","hand_r")]
    up = shoulder-elbow; up /= up.length()
    right = hand-elbow; right -= up*(right.x*up.x+right.y*up.y+right.z*up.z); right /= right.length()
    front = unreal.Vector(up.y*right.z-up.z*right.y,up.z*right.x-up.x*right.z,up.x*right.y-up.y*right.x)
    center = shoulder-up*24
    eye = center+front*225+up*22
    cameras = _tagged(world,unreal.CameraActor,"InteractiveCamera")
    if len(cameras)>1: raise RuntimeError("Multiple owned interactive cameras exist")
    camera = cameras[0] if cameras else actors.spawn_actor_from_class(unreal.CameraActor,eye)
    camera.set_editor_property("tags",[unreal.Name("InteractiveCamera")])
    camera.set_actor_location(eye,False,True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye,up),False)
    camera.camera_component.set_field_of_view(42.)
    settings = unreal.PostProcessSettings()
    for name,value in {"override_auto_exposure_method":True,"auto_exposure_method":unreal.AutoExposureMethod.AEM_MANUAL,
        "override_auto_exposure_apply_physical_camera_exposure":True,"auto_exposure_apply_physical_camera_exposure":False,
        "override_auto_exposure_bias":True,"auto_exposure_bias":0.}.items(): settings.set_editor_property(name,value)
    camera.camera_component.set_editor_property("post_process_settings",settings)
    camera.camera_component.set_editor_property("post_process_blend_weight",1.)
    camera.set_editor_property("auto_activate_for_player",unreal.AutoReceiveInput.PLAYER0)
    for label,position,intensity,priority in (("Key",eye,6.,1),
            ("Fill",center-front*100+right*150+up*30,2.,0),("Rim",center-right*100+up*150,1.,0)):
        tag = "InteractiveLight"+label
        matches = _tagged(world,unreal.DirectionalLight,tag)
        if len(matches)>1: raise RuntimeError("Multiple owned lights have the same role")
        light = matches[0] if matches else actors.spawn_actor_from_class(unreal.DirectionalLight,position)
        light.set_editor_property("tags",[unreal.Name(tag)])
        light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position,center),False)
        component = light.get_component_by_class(unreal.DirectionalLightComponent)
        component.set_mobility(unreal.ComponentMobility.MOVABLE)
        component.set_intensity(intensity)
        component.set_forward_shading_priority(priority)


def prepare_map():
    """Create only the new plain-actor map; trained models may be prepared later."""
    editor = _editor_only()
    rig = _rig_info()
    protected = {record["path"]:fingerprint(record["path"]) for record in rig["protected"].values()}
    try:
        filename = package_file(LEVEL,".umap")
        if filename.is_file():
            if unreal.EditorLoadingAndSavingUtils.load_map(LEVEL) is None: raise RuntimeError("Cannot load private interactive map")
        else:
            unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        world = editor.get_editor_world()
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        if (unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor)
                or unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
                or unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager)):
            raise RuntimeError("The interactive viewer map must contain no Flesh solver or cache manager")
        matches = _tagged(world,unreal.SkeletalMeshActor,TAG)
        if len(matches)>1: raise RuntimeError("Multiple owned interactive arm actors exist")
        arm = matches[0] if matches else actors.spawn_actor_from_class(unreal.SkeletalMeshActor,unreal.Vector())
        arm.set_editor_property("tags",[unreal.Name(TAG)])
        arm.set_actor_label("Right_Interactive_Arm")
        arm.set_actor_transform(unreal.Transform(),False,True)
        bones = arm.get_component_by_class(unreal.SkeletalMeshComponent)
        bones.set_skeletal_mesh_asset(load(rig["driver"],unreal.SkeletalMesh))
        bones.call_method("SetMeshDeformer",(None,))
        _animation(bones,load(rig["animation"],unreal.AnimSequence),75./30.)
        _camera_and_lights(world,rig)
        if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL): raise RuntimeError("Cannot save private interactive viewer map")
        # SaveMap may leave the original untitled world active after SaveAs.
        world = None
        if unreal.EditorLoadingAndSavingUtils.load_map(LEVEL) is None: raise RuntimeError("Cannot activate the saved interactive viewer map")
        return {"level":LEVEL,"map":fingerprint(filename),"driver":rig["driver"],"animation":rig["animation"],
            "flesh_runtime":False,"plain_skeletal_actor":True}
    finally:
        for filename,record in protected.items():
            if fingerprint(filename)!=record: raise RuntimeError("Private map preparation changed a source asset: "+filename)


def prepare():
    """Finalize a reproducible live viewer only after all three trained native models exist."""
    from emil_tutorial_interactive_ml import model_path,mesh_path
    from emil_tutorial_ml_view import _trained_asset
    from emil_tutorial_ml import inspect as inspect_model,_model
    result = prepare_map()
    rig = _rig_info()
    models,meshes,tags = {},{"Bones":rig["driver"]},{}
    records = [result["map"],fingerprint(DATA/"rig.json")]
    assets = [rig["driver"],rig["animation"],load(rig["driver"],unreal.SkeletalMesh).skeleton.get_path_name()]
    from emil_tutorial_physics import prepare as prepare_physics_materials
    assets.extend(prepare_physics_materials().values())
    for role in ROLES:
        asset,info = _trained_asset(model_path(role))
        if (int(info["MLDeformer.Trained.NumBones"] or 0)!=1
                or int(info["MLDeformer.Trained.NumCurves"] or 0)!=3
                or info["MLDeformer.Trained.SkeletalMesh"].split(".",1)[0]!=mesh_path(role)):
            raise RuntimeError("The native interactive model has incompatible mesh/bone/curve inputs: "+role)
        inspected = inspect_model(asset)
        model = _model(asset)
        if (inspected["input_bones"]!=["ulna_r"] or inspected["input_curves"]!=list(CURVES)
                or model.get_editor_property("mode")!=unreal.NeuralMorphMode.GLOBAL
                or model.get_editor_property("global_num_morph_targets")!=32):
            raise RuntimeError("The native model must use the exact Global32/ulna/three-curve input contract")
        models[role],meshes[role],tags[role] = asset.get_path_name(),info["MLDeformer.Trained.SkeletalMesh"],info
        assets.extend([models[role],meshes[role]])
    records.extend(fingerprint(package_file(path)) for path in assets)
    records.extend(rig["protected"].values())
    records = list({record["path"]:record for record in records}.values())
    result.update(schema="myo.emil_tutorial_interactive.v1",rig=rig,meshes=meshes,models=models,model_tags=tags,
        mesh_deformer_graph=GRAPH,source_files=records,
        contracts={"physical_state":"myo.character_state.v2","angle_domain_degrees":rig["angle_domain_degrees"],
            "angle_to_animation_time":"physical_degrees / 30; animation never autoplays",
            "bone_count":87,"changed_local_tracks":["ulna_r"],"curves":list(CURVES),
            "activation_mapping":{"BicepsActivation":"mean(BIClong,BICshort)","BrachialisActivation":"BRA",
                "TricepsActivation":"mean(TRIlong,TRIlat,TRImed)"},
            "physics_feedback":False,"native_flesh_online":False,
            "physical_view":"Live compiled MuJoCo geometry under translucent Emil; rigid elbow/plane alignment,1m=100cm",
            "payload_mass_control":{"limits_kg":[0.,10.],"step_kg":.5,"pose_velocity_muscle_state_reset":False},
            "training_angle_domain_degrees":[15.,160.],"out_of_training_domain":"report_extrapolation"},
        provenance={"rig":str(DATA/"rig.json"),"training":"Native Chaos Flesh reduced simulation proxies; unchanged source render surfaces",
            "anatomically_registered_subjects":False,"rendered_motion_source":"Live local MuJoCo; causal heuristic commands"})
    MANIFEST.parent.mkdir(parents=True,exist_ok=True)
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(MANIFEST)
    return result


class LiveVisual:
    def __init__(self,world,metadata,config):
        self.closed,self.models,self.created = False,{},[]
        try:
            self._initialize(world,metadata,config)
        except Exception:
            try: self.close()
            except Exception: unreal.log_error("Partial live visual cleanup failed: "+traceback.format_exc())
            raise

    def _initialize(self,world,metadata,config):
        from emil_tutorial_ml_view import _trained_asset
        self.world,self.metadata,self.config = world,metadata,config
        self.previous = None
        self.closed = False
        self.meshes,self.instances,self.models = {},{},{}
        self.created = []
        self.report = {"native_flesh_online":False,"cache_playback":False,"physics_feedback":False,
            "activation_mapping":metadata["contracts"]["activation_mapping"],"native_ml_components":{},
            "readback_timing":"Native bone and curve getters before submitting the next physical packet",
            "rendered_gpu_effect_proven":False,"paused":False}
        if (metadata.get("schema")!="myo.emil_tutorial_interactive.v1" or
                metadata["contracts"].get("changed_local_tracks")!=["ulna_r"]):
            raise RuntimeError("The live visual manifest is incompatible with the fixed physical hinge")
        for record in metadata["source_files"]:
            if fingerprint(record["path"])!=record: raise RuntimeError("A prepared interactive asset changed: "+record["path"])
        if (unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor)
                or unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
                or unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager)):
            raise RuntimeError("Live ML viewing cannot run an independent Flesh solver/cache")
        actors = _tagged(world,unreal.SkeletalMeshActor,TAG)
        if len(actors)!=1: raise RuntimeError("Expected the prepared plain interactive arm actor")
        self.actor = actors[0]
        bones = self.actor.get_component_by_class(unreal.SkeletalMeshComponent)
        if bones.get_skinned_asset().get_path_name()!=metadata["meshes"]["Bones"]:
            raise RuntimeError("The private map uses a different bone driver")
        self.meshes["Bones"] = bones
        bones.call_method("SetMeshDeformer",(None,))
        clip = load(metadata["animation"],unreal.AnimSequence)
        self.instances["Bones"] = _animation(bones,clip,75./30.)
        graph_path = metadata.get("mesh_deformer_graph")
        graph = load(graph_path,unreal.MeshDeformer) if graph_path else None
        for role in ROLES:
            path = metadata["models"][role]
            asset,tags = _trained_asset(path)
            if (tags["MLDeformer.Trained.SkeletalMesh"]!=metadata["meshes"][role]
                    or int(tags["MLDeformer.Trained.NumBones"] or 0)!=1
                    or int(tags["MLDeformer.Trained.NumCurves"] or 0)!=3):
                raise RuntimeError("The selected native ML asset is incompatible with this live role: "+role)
            mesh = self.actor.call_method("AddComponentByClass",(unreal.SkeletalMeshComponent.static_class(),False,unreal.Transform(),False))
            if not isinstance(mesh,unreal.SkeletalMeshComponent): raise RuntimeError("Cannot create native surface component: "+role)
            self.created.append(mesh)
            mesh.component_tags = [unreal.Name("InteractiveSurface"+role)]
            source_mesh = load(tags["MLDeformer.Trained.SkeletalMesh"],unreal.SkeletalMesh)
            mesh.set_skeletal_mesh_asset(source_mesh)
            self._initialization_probe(role,"after_set_skeletal_mesh_asset",mesh,source_mesh)
            if mesh.get_skinned_asset()!=source_mesh or mesh.get_num_bones()!=87:
                mesh.call_method("SetSkinnedAssetAndUpdate",(source_mesh,True))
                self._initialization_probe(role,"after_reflected_set_skinned_asset_and_update",mesh,source_mesh)
            mesh.call_method("SetMeshDeformer",(graph,))
            self.meshes[role],self.instances[role] = mesh,_animation(mesh,clip,75./30.)
            if mesh.get_num_bones()!=87:
                actual = mesh.get_skinned_asset()
                raise RuntimeError(f"Native {role} bone count after animation init is {mesh.get_num_bones()}, "
                    f"asset={actual.get_path_name() if actual else None}, expected={tags['MLDeformer.Trained.SkeletalMesh']}")
            component = self.actor.call_method("AddComponentByClass",(unreal.MLDeformerComponent.static_class(),True,unreal.Transform(),False))
            if not isinstance(component,unreal.MLDeformerComponent): raise RuntimeError("Cannot create native ML component: "+role)
            self.created.append(component)
            component.component_tags = [unreal.Name("InteractiveML"+role)]
            component.set_deformer_asset(asset)
            component.activate(False)
            component.set_weight(1.)
            component.set_component_tick_enabled(True)
            if component.get_skeletal_mesh_component()!=mesh or component.get_model_instance() is None:
                raise RuntimeError("The native model did not select its unique trained surface: "+role)
            self.models[role] = component
            self.report["native_ml_components"][role] = {"component":component.get_path_name(),"mesh":mesh.get_path_name(),
                "asset":asset.get_path_name(),"tags":tags,"native_gpu_morph_count":int(tags["MLDeformer.MorphModel.NumMorphTargets"])}

    def _initialization_probe(self,role,stage,component,source):
        actual = component.get_skinned_asset()
        owner = component.get_owner()
        outer = component.get_outer()
        is_registered = getattr(component,"is_registered",None)
        record = {"role":role,"stage":stage,"component":component.get_path_name(),
            "actual_asset":actual.get_path_name() if actual else None,"actual_bone_count":component.get_num_bones(),
            "source_asset":source.get_path_name(),"source_skeleton":source.skeleton.get_path_name() if source.skeleton else None,
            "component_active":component.is_active(),"animation_instance":bool(component.get_anim_instance()),
            "component_registered":bool(is_registered()) if is_registered else None,
            "registration_note":"IsRegistered is a native inline, not reflected; AddComponentByClass deferredFinish=False",
            "world":self.world.get_path_name(),"owner":owner.get_path_name() if owner else None,
            "outer":outer.get_path_name() if outer else None}
        self.report.setdefault("initialization",[]).append(record)
        (Path(self.config["output"])/"live-visual-initialization.json").write_text(
            json.dumps(self.report["initialization"],indent=2),encoding="utf-8")
        unreal.log_warning("Interactive native initialization "+json.dumps(record))

    def _readback(self):
        if self.previous is None: return {"validated":False,"input_sequence":None,"reason":"Waiting for native pose evaluation"}
        expected = self.previous
        reference = {row["name"]:row for row in self.metadata["rig"]["reference"]}
        anchors = {name:reference[name]["global_position_cm"] for name in ("humerus_r","ulna_r")}
        records = {}
        for role,mesh in self.meshes.items():
            points = {name:mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple()
                for name in ("humerus_r","ulna_r","hand_r")}
            upper = _unit([b-a for a,b in zip(points["humerus_r"],points["ulna_r"])])
            lower = _unit([b-a for a,b in zip(points["ulna_r"],points["hand_r"])])
            angle = math.degrees(math.acos(max(-1.,min(1.,_dot(upper,lower)))))
            actual_curves = {name:float(self.instances[role].get_curve_value(name)) for name in CURVES}
            anchor_error = max(math.dist(points[name],position) for name,position in anchors.items())
            record = {"angle_degrees":angle,"angle_error_degrees":abs(angle-expected["angle_degrees"]),
                "anchor_max_error_cm":anchor_error,"curves":actual_curves,
                "curve_max_error":max(abs(actual_curves[name]-expected["curves"][name]) for name in CURVES)}
            if self.config.get("testing"):
                from emil_bench_rig import build_tracks
                tracks,_ = build_tracks(self.metadata["rig"]["reference"],[math.radians(expected["angle_degrees"])])
                translation = rotation = scale = 0.
                for name,track in tracks.items():
                    pose = mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_PARENT_BONE_SPACE)
                    qa,qb = _unit(pose.rotation.to_tuple()),_unit(track["rotations_xyzw"][0])
                    translation = max(translation,math.dist(pose.translation.to_tuple(),track["position_cm"]))
                    scale = max(scale,math.dist(pose.scale3d.to_tuple(),track["scale"]))
                    rotation = max(rotation,min(math.dist(qa,qb),math.dist(qa,[-value for value in qb])))
                record.update(bone_count=87,bone_max_translation_error_cm=translation,bone_max_quaternion_error=rotation,bone_max_scale_error=scale)
            records[role] = record
        valid = all(row["angle_error_degrees"]<=.01 and row["anchor_max_error_cm"]<=.001
            and row["curve_max_error"]<=1e-5 and all(math.isfinite(value) for value in row["curves"].values())
            and (not self.config.get("testing") or row["bone_max_translation_error_cm"]<=1e-4
                and row["bone_max_quaternion_error"]<=1e-5 and row["bone_max_scale_error"]<=1e-5)
            for row in records.values())
        ml_setup = all(component.is_active() and component.is_component_tick_enabled()
            and component.get_model_instance() is not None and component.get_weight()==getattr(self,"test_weights",{}).get(role,1.)
            for role,component in self.models.items())
        trained_lower,trained_upper = self.metadata["contracts"]["training_angle_domain_degrees"]
        return {"validated":valid and ml_setup,"input_sequence":expected["input_sequence"],"simulation_time_s":expected["simulation_time_s"],
            "input_kind":expected["input_kind"],"fixture_phase":expected["fixture_phase"],
            "physical_angle_degrees":expected["angle_degrees"],
            "physical_activation_curves":expected["curves"] if expected["input_kind"]=="physical" else None,
            "renderer_fixture_activation_curves":expected["curves"] if expected["input_kind"]=="renderer_activation_fixture" else None,
            "components":records,"forced_physical_pose":False,"native_ml_setup":ml_setup,
            "extrapolating_angle":not trained_lower<=expected["angle_degrees"]<=trained_upper,
            "training_angle_domain_degrees":[trained_lower,trained_upper],
            "rendered_gpu_effect_proven":False}

    def apply_state(self,envelope):
        if self.closed: raise RuntimeError("The live visual adapter has been closed")
        current = physical_input(envelope,allow_fixture=bool(self.config.get("testing")))
        lower,upper = self.metadata["contracts"]["angle_domain_degrees"]
        if not lower<=current["angle_degrees"]<=upper:
            raise RuntimeError("Physical elbow exceeds the authored visual domain; no physical/visual clamp was applied")
        readback = self._readback()
        for role,instance in self.instances.items():
            instance.set_position(current["angle_degrees"]/30.,False)
            for name,value in current["curves"].items(): instance.set_preview_curve_override(unreal.Name(name),float(value),False)
        self.previous = current
        self.report["last_requested"] = current
        self.report["last_native_readback"] = readback
        return readback

    def set_paused(self,value):
        # The producer stops advancing; all native evaluation/render ticks stay
        # alive so held packets, layer changes, camera and resume remain usable.
        self.report["paused"] = bool(value)

    def test_set_weight(self,role,weight):
        """Finite isolated render proof only; never alter a normal user's blend."""
        if not self.config.get("testing") or role not in ROLES or weight not in (0.,1.):
            raise RuntimeError("Native blend comparisons require the finite isolated test")
        if not hasattr(self,"test_weights"): self.test_weights = {}
        self.models[role].set_weight(float(weight))
        self.test_weights[role] = float(weight)
        if self.models[role].get_weight()!=weight: raise RuntimeError("Native ML component blend did not update")

    def test_evaluate_held(self,role):
        """Evaluate/upload the stock model at dt0; physical pose/curves stay held."""
        if not self.config.get("testing") or not self.report["paused"]:
            raise RuntimeError("Native diagnostic inference requires the paused finite test")
        import ctypes
        if not hasattr(self,"test_native"):
            from emil_tutorial_ml import _NativeTrainingAPI
            api = _NativeTrainingAPI()  # Existing exact Win64 engine/game-thread guard.
            api.dlls["engine"] = ctypes.PyDLL(str(Path(api.dlls["core"]._name).with_name("UnrealEditor-Engine.dll")))
            self.test_native = {"api":api,
                "tick":api._function("ml_runtime","?Tick@UMLDeformerModelInstance@@UEAAXMM@Z",None,
                    [ctypes.c_void_p,ctypes.c_float,ctypes.c_float]),
                "mark":api._function("engine","?MarkRenderDynamicDataDirty@UActorComponent@@QEAAXXZ",None,[ctypes.c_void_p]),
                "compatible":api._function("ml_runtime","?IsCompatible@UMLDeformerModelInstance@@QEBA_NXZ",ctypes.c_bool,[ctypes.c_void_p]),
                "initialized":api._function("ml_runtime","?HasPostInitialized@UMLDeformerModelInstance@@QEBA_NXZ",ctypes.c_bool,[ctypes.c_void_p]),
                "registered":api._function("ml_runtime","?FindWeightData@UMLDeformerMorphModelInstance@@QEBAPEAUFExternalMorphSetWeights@@H@Z",
                    ctypes.c_void_p,[ctypes.c_void_p,ctypes.c_int32])}
        native = self.test_native
        component,mesh = self.models[role],self.meshes[role]
        instance = component.get_model_instance()
        before = mesh.get_position()
        if mesh.is_playing(): raise RuntimeError("The diagnostic source pose must never autoplay")
        pointer = native["api"].pointer(instance)
        native["tick"](pointer,0.,float(component.get_weight()))
        native["mark"](native["api"].pointer(mesh))
        record = {"role":role,"component":component.get_path_name(),"component_weight":float(component.get_weight()),
            "compatible":bool(native["compatible"](pointer)),"post_initialized":bool(native["initialized"](pointer)),
            "registered_lod0_weights":bool(native["registered"](pointer,0)),
            "network_instance":native["api"].property_text(instance,"NetworkInstance"),
            "native_source_time_s":float(mesh.get_position()),"source_animation_advanced":False,
            "evaluation":"UMLDeformerModelInstance::Tick(0, component blend)",
            "render_upload":"UActorComponent::MarkRenderDynamicDataDirty", "morph_weight_values_read":False}
        if abs(mesh.get_position()-before)>1e-7: raise RuntimeError("Diagnostic ML inference advanced the held source pose")
        if (not all(record[key] for key in ("compatible","post_initialized","registered_lod0_weights"))
                or record["network_instance"] in ("","None")):
            raise RuntimeError("Native ML inference setup is incomplete: "+str(record))
        record["native_cpu_setup_verified"] = True
        return record

    def close(self):
        if self.closed: return
        self.closed = True
        for component in self.models.values():
            component.set_weight(0.)
            component.deactivate()
            component.set_deformer_asset(None)
            component.set_component_tick_enabled(False)
        for component in reversed(self.created): component.destroy_component(component)
        self.created.clear()


if "REQUEST" in globals():
    action = REQUEST.get("action","prepare")
    if action not in ("prepare_map","prepare"): raise ValueError("Choose prepare_map or prepare")
    RESULT = prepare_map() if action=="prepare_map" else prepare()
