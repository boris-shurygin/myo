"""Interactive user commands, actual MuJoCo snapshots and a prepared native visual adapter."""

import json
import copy
import math
import os
from pathlib import Path
import sys
import time
import traceback

import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
from emil_performance import FrameMeter
from emil_tutorial_live_controls import Controls,telemetry_text

CONFIG = json.loads(Path(os.environ["MYO_TUTORIAL_INTERACTIVE_CONFIG"]).read_text(encoding="utf-8"))
OUTPUT = Path(CONFIG["output"])
PROJECT = Path(__file__).resolve().parents[3]
METADATA = json.loads(Path(CONFIG["manifest"]).read_text(encoding="utf-8"))
WORLD = VISUAL = BRIDGE = CONTROLLER = CAMERA = CONTROLS = STATE = READBACK = None
PHYSICS = None
ORIGINAL_MATERIALS = {}
KEYS = {}
PACKETS = {}
FRAME = 0
READY = time.monotonic()+2.
LAST_REPORT = LAST_PACKET = 0.
LAYER = "muscles"
METER = FrameMeter(OUTPUT)
TEST = {"index":0,"started":None,"minimum_angle":math.inf,"maximum_angle":-math.inf}
CAPTURING = None
RENDERER_FIXTURE = None
TEST_PLAN = (
    ("hold",2.,40.,1.,0.),("raise",3.,110.,1.,0.),
    ("deep_flex",3.,145.,1.,0.),("lower",3.,35.,1.,0.),("weak_effort",3.,70.,.35,0.),
    ("release",2.,70.,0.,0.),("coactivate",2.,70.,1.,.16),
    ("load_heavy",3.,75.,1.,0.),("unloaded",3.,75.,1.,0.),
)
REPORT = {"ok":False,"viewer_ready":False,"native_game_validated":False,
    "physics_feedback":False,"mujoCo_connected":True,"uncooked_game":True,"states":{},
    "engine":unreal.SystemLibrary.get_engine_version(),
    "performance_timing":{"timingSource":"time.perf_counter",
        "implementation":time.get_clock_info("perf_counter").implementation,
        "resolution_s":time.get_clock_info("perf_counter").resolution},
    "input_source":"scripted_test" if CONFIG["testing"] else "user",
    "visual_driver":"Actual MuJoCo angle and muscle activations; no autonomous pose playback",
    "rendered_gpu_effect_proven":False,"rendered_gpu_activation_response_proven":False}


def save():
    path = OUTPUT/"emil.tmp"
    path.write_text(json.dumps(REPORT,indent=2,allow_nan=False),encoding="utf-8")
    # Windows readers briefly deny deletion while the resource guard reads the
    # report. Keep atomic publication, but wait for that handle to be released.
    for attempt in range(6):
        try:
            path.replace(OUTPUT/"emil.json")
            return
        except PermissionError:
            if attempt == 5: raise
            time.sleep(.01 * (attempt + 1))


def key_value(name):
    if name not in KEYS:
        value = unreal.Key()
        value.set_editor_property("KeyName",name)
        KEYS[name] = value
    return KEYS[name]


def pressed(name):
    return CONTROLLER.was_input_key_just_pressed(key_value(name))


def down(name):
    return CONTROLLER.is_input_key_down(key_value(name))


def layer(value):
    global LAYER
    diagnostic = value == "physics"
    for name,mesh in VISUAL.meshes.items():
        mesh.set_visibility((diagnostic and name != "Bones") or (not diagnostic and (name=="Bones" or name=="Muscles" and value!="skin" or
                            name=="Fat" and value=="fat" or name=="Skin" and value=="skin")
                           ))
        if name != "Bones":
            for index, material in enumerate(ORIGINAL_MATERIALS[name]):
                mesh.set_material(index, PHYSICS.materials["Ghost"] if diagnostic else material)
    PHYSICS.set_visible(diagnostic)
    LAYER = value
    REPORT["layer"] = value


def dot(first,second):
    return first.x*second.x+first.y*second.y+first.z*second.z


def camera_initialize():
    global CAMERA_STATE
    bones = VISUAL.meshes["Bones"]
    points = {name:bones.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_WORLD).translation
              for name in ("humerus_r","ulna_r","hand_r")}
    up = points["humerus_r"]-points["ulna_r"]; up /= up.length()
    right = points["hand_r"]-points["ulna_r"]
    right -= up*dot(right,up); right /= right.length()
    front = unreal.Vector(up.y*right.z-up.z*right.y,up.z*right.x-up.x*right.z,up.x*right.y-up.y*right.x)
    center = points["humerus_r"]-up*24
    offset = CAMERA.get_actor_location()-center
    distance = offset.length()
    yaw = math.degrees(math.atan2(dot(offset,right),dot(offset,front)))
    pitch = math.degrees(math.asin(max(-1.,min(1.,dot(offset,up)/distance))))
    CAMERA_STATE = {"center":center,"up":up,"right":right,"front":front,
        "distance":distance,"yaw":yaw,"pitch":pitch,"reset":(distance,yaw,pitch)}
    CONTROLLER.set_view_target_with_blend(CAMERA)
    pawn = CONTROLLER.get_controlled_pawn()
    if pawn:
        pawn.set_actor_hidden_in_game(True)
        pawn.set_actor_tick_enabled(False)


def camera_update(delta):
    state = CAMERA_STATE
    if pressed("R"): state["distance"],state["yaw"],state["pitch"] = state["reset"]
    dx,dy = CONTROLLER.get_input_mouse_delta()
    if down("RightMouseButton"):
        state["yaw"] -= dx*.25
        state["pitch"] = max(-75.,min(75.,state["pitch"]+dy*.25))
    if pressed("MouseScrollUp"): state["distance"] = max(25.,state["distance"]*.9)
    if pressed("MouseScrollDown"): state["distance"] = min(500.,state["distance"]/.9)
    for name,sign in (("W",-1),("S",1)):
        if down(name): state["distance"] = max(25.,min(500.,state["distance"]+sign*60*delta))
    for name,sign in (("A",-1),("D",1)):
        if down(name): state["yaw"] += sign*45*delta
    yaw,pitch = math.radians(state["yaw"]),math.radians(state["pitch"])
    direction = (state["front"]*math.cos(yaw)+state["right"]*math.sin(yaw))*math.cos(pitch)+state["up"]*math.sin(pitch)
    eye = state["center"]+direction*state["distance"]
    CAMERA.set_actor_location(eye,False,True)
    CAMERA.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(state["center"]-eye,state["up"]),False)


def initialize(world):
    global WORLD,VISUAL,BRIDGE,CONTROLLER,CAMERA,PHYSICS
    from emil_tutorial_live_visual import LiveVisual
    from emil_interactive_bridge import InteractiveBridge
    WORLD = world
    VISUAL = LiveVisual(world,METADATA,CONFIG)
    from emil_tutorial_physics import PhysicsOverlay
    PHYSICS = PhysicsOverlay(world, VISUAL.actor, METADATA["rig"], OUTPUT)
    ORIGINAL_MATERIALS.update({name: [mesh.get_material(i) for i in range(mesh.get_num_materials())]
                              for name, mesh in VISUAL.meshes.items() if name != "Bones"})
    if set(VISUAL.meshes)!={"Bones","Muscles","Fat","Skin"}:
        raise RuntimeError("The live visual adapter must provide all four prepared layers")
    if any(mesh.get_num_bones()!=87 for mesh in VISUAL.meshes.values()):
        raise RuntimeError("The full87-bone source skeleton must be retained")
    cameras = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)
    if len(cameras)!=1: raise RuntimeError("Expected one prepared stand camera")
    CAMERA = cameras[0]
    CONTROLLER = unreal.GameplayStatics.get_player_controller(world,0)
    if CONTROLLER is None: raise RuntimeError("The separate viewer has no player controller")
    camera_initialize()
    layer("muscles")
    BRIDGE = InteractiveBridge(PROJECT,OUTPUT,record=CONFIG["testing"])
    REPORT["mujoco_pid"] = BRIDGE.process.pid
    REPORT["components"] = {name:{"asset":mesh.get_skinned_asset().get_path_name(),"bones":mesh.get_num_bones()}
        for name,mesh in VISUAL.meshes.items()}
    REPORT["visual"] = VISUAL.report
    save()


def finish(reason):
    REPORT.update(ok=True,finished=True,exit_reason=reason)
    if BRIDGE is not None: BRIDGE.close()
    if PHYSICS is not None: PHYSICS.close()
    if VISUAL is not None: VISUAL.close()
    save()
    unreal.SystemLibrary.execute_console_command(WORLD,"quit")


def capture_tick(now):
    """Pause the producer, drain its in-flight snapshot, then capture actual output."""
    global CAPTURING
    if CAPTURING is None: return False
    CONTROLS.paused = True
    matched = validated_envelope()
    if (not STATE.get("paused") or FRAME<CAPTURING["ready"] or matched is None
            or matched["packet"]["sequence"]!=STATE["packet"]["sequence"]):
        return True
    if CAPTURING["stage"].startswith("gpu_"):
        return gpu_capture_tick(now)
    if CAPTURING["stage"]=="drain":
        REPORT["states"][CAPTURING["label"]].update(packet=matched["packet"],visual=READBACK)
        CAPTURING["index"],CAPTURING["stage"] = 0,"view_wait"
        layer(CAPTURING["views"][0])
        CAPTURING["ready"] = FRAME+4
        return True
    if CAPTURING["stage"]=="view_wait":
        view = CAPTURING["views"][CAPTURING["index"]]
        target = OUTPUT/("interactive-"+CAPTURING["label"]+"-"+view+".png")
        unreal.SystemLibrary.execute_console_command(WORLD,"HighResShot 1 filename="+target.as_posix())
        CAPTURING.update(pending=target,requested=now,stage="file")
        return True
    if CAPTURING["stage"]=="file":
        path = CAPTURING["pending"]
        if not path.is_file() or path.stat().st_size<100:
            if now-CAPTURING["requested"]>15.:
                raise RuntimeError("The native interactive screenshot did not arrive")
            return True
        view = CAPTURING["views"][CAPTURING["index"]]
        REPORT["states"][CAPTURING["label"]].setdefault("frames",{})[view] = str(path)
        CAPTURING.pop("pending")
        CAPTURING["index"] += 1
        if CAPTURING["index"]<len(CAPTURING["views"]):
            layer(CAPTURING["views"][CAPTURING["index"]])
            CAPTURING["stage"],CAPTURING["ready"] = "view_wait",FRAME+4
            return True
        if CAPTURING["label"]=="coactivate":
            CAPTURING.update(stage="gpu_begin",gpu_index=0)
            unreal.SystemLibrary.execute_console_command(WORLD,"DisableAllScreenMessages")
            return True
    layer("muscles")
    CONTROLS.paused = False
    CAPTURING = None
    return False


def gpu_capture_tick(now):
    """Native ML0/1 pixels at one paused physical packet, separate for each role."""
    global CAPTURING
    role = ("Muscles","Fat","Skin")[CAPTURING["gpu_index"]//2]
    weight = float(CAPTURING["gpu_index"]%2)
    comparisons = REPORT.setdefault("gpu_render_comparisons",{})
    if CAPTURING["stage"]=="gpu_begin":
        VISUAL.test_set_weight(role,weight)
        layer(role.lower())
        CAPTURING.update(stage="gpu_settle",ready=FRAME+4)
        return True
    if CAPTURING["stage"]=="gpu_settle":
        CAPTURING["native"] = VISUAL.test_evaluate_held(role)
        CAPTURING.update(stage="gpu_upload",ready=FRAME+2)
        return True
    if CAPTURING["stage"]=="gpu_upload":
        if role not in comparisons:
            comparisons[role] = {"physical_packet":STATE["packet"],"input_sequence":STATE["packet"]["sequence"],
                "screen_messages_disabled":True,"pose_forced":False}
        if comparisons[role]["physical_packet"]!=STATE["packet"]:
            raise RuntimeError("The physical snapshot changed between native ML blend captures")
        path = OUTPUT/("interactive-gpu-"+role.lower()+"-weight"+str(int(weight))+".png")
        unreal.SystemLibrary.execute_console_command(WORLD,"HighResShot 1 filename="+path.as_posix())
        CAPTURING.update(stage="gpu_file",pending=path,requested=now)
        return True
    path = CAPTURING["pending"]
    if not path.is_file() or path.stat().st_size<100:
        if now-CAPTURING["requested"]>15.: raise RuntimeError("The native ML comparison screenshot did not arrive")
        return True
    if comparisons[role]["physical_packet"]!=STATE["packet"]:
        raise RuntimeError("Physics advanced while the native ML comparison was paused")
    comparisons[role]["weight"+str(int(weight))] = {"frame":str(path),"physical_packet":STATE["packet"],
        "visual":READBACK,"native":CAPTURING["native"]}
    if weight==1.:
        VISUAL.test_set_weight(role,1.)
        comparisons[role]["restored_weight"] = 1.
    CAPTURING["gpu_index"] += 1
    if CAPTURING["gpu_index"]<6:
        CAPTURING.update(stage="gpu_begin",ready=FRAME+1)
        return True
    REPORT["gpu_render_comparisons_ready"] = True
    REPORT["rendered_gpu_effect_proven"] = False  # Host checks actual pixels after native exit.
    CAPTURING = None
    begin_activation_fixture()
    save()
    return False


def activation_fixture_input(phase):
    """A separately typed renderer diagnostic; never send it to the physics child."""
    if not CONFIG["testing"] or not STATE.get("paused") or phase not in ("rest","flex"):
        raise RuntimeError("Renderer activation fixtures require the finite paused test")
    packet = copy.deepcopy(STATE["packet"])
    for muscle in packet["muscles"]:
        muscle["activation"] = 1. if phase=="flex" and muscle["name"] in ("BIClong","BICshort","BRA") else 0.
    return {"schema":"myo.emil_renderer_fixture.v1","packet":packet,
        "renderer_diagnostic_fixture":{"kind":"activation_at_fixed_physical_pose","phase":phase,
            "source_physical_sequence":STATE["packet"]["sequence"],"sent_to_physics":False}}


def begin_activation_fixture():
    global RENDERER_FIXTURE
    if not CONFIG["testing"] or not CONFIG["capture"] or not STATE.get("paused"):
        raise RuntimeError("The activation response probe requires the finite held-pose image test")
    CONTROLS.paused = True
    RENDERER_FIXTURE = {"phase":"rest","envelope":activation_fixture_input("rest"),"stage":"configure","index":0}
    REPORT["renderer_activation_fixture"] = {"physical_packet":copy.deepcopy(STATE["packet"]),
        "diagnostic_only":True,"sent_to_physics":False,"physical_pose_forced":False,
        "packet_changes":"Only muscle activation values in a separately typed renderer copy",
        "phases":{},"restored_real_packet":False,"rendered_gpu_activation_response_proven":False,
        "screen_messages_disabled":True}


def activation_fixture_tick(now):
    global RENDERER_FIXTURE
    context,record = RENDERER_FIXTURE,REPORT["renderer_activation_fixture"]
    if STATE["packet"]!=record["physical_packet"] or not STATE.get("paused"):
        raise RuntimeError("The real physical packet changed during the renderer-only activation fixture")
    if not READBACK.get("validated") or READBACK.get("input_sequence")!=STATE["packet"]["sequence"]: return
    if context["phase"]=="restore":
        if READBACK.get("input_kind")!="physical": return
        record.update(restored_real_packet=True,restored_visual_readback=READBACK,ready_for_pixel_comparison=True)
        unreal.SystemLibrary.execute_console_command(WORLD,"EnableAllScreenMessages")
        layer("muscles")
        CONTROLS.paused = False
        RENDERER_FIXTURE = None
        save()
        return
    if (READBACK.get("input_kind")!="renderer_activation_fixture"
            or READBACK.get("fixture_phase")!=context["phase"]): return
    role = ("Muscles","Fat","Skin")[context["index"]]
    if context["stage"]=="configure":
        layer(role.lower())
        context.update(stage="settle",ready=FRAME+4)
        return
    if FRAME<context["ready"]: return
    if context["stage"]=="settle":
        context["native"] = VISUAL.test_evaluate_held(role)
        if context["native"]["component_weight"]!=1.: raise RuntimeError("Activation fixtures require the full learned deformation")
        context.update(stage="upload",ready=FRAME+2)
        return
    if context["stage"]=="upload":
        path = OUTPUT/("interactive-activation-"+context["phase"]+"-"+role.lower()+".png")
        unreal.SystemLibrary.execute_console_command(WORLD,"HighResShot 1 filename="+path.as_posix())
        context.update(stage="file",pending=path,requested=now)
        return
    path = context["pending"]
    if not path.is_file() or path.stat().st_size<100:
        if now-context["requested"]>15.: raise RuntimeError("The native activation fixture screenshot did not arrive")
        return
    phase = record["phases"].setdefault(context["phase"],{"fixture_input":context["envelope"],"frames":{}})
    phase["frames"][role] = {"frame":str(path),"visual":READBACK,"native":context["native"]}
    context["index"] += 1
    if context["index"]<3:
        context["stage"] = "configure"
    elif context["phase"]=="rest":
        context.update(phase="flex",envelope=activation_fixture_input("flex"),stage="configure",index=0)
    else:
        context.update(phase="restore",envelope=STATE,stage="wait_for_real_readback")
    save()


def validated_envelope():
    """Bind native readback to its actual input, including one-frame render lag."""
    if not READBACK.get("validated") or READBACK.get("input_kind","physical")!="physical": return None
    return PACKETS.get(READBACK.get("input_sequence"))


def test_tick(now):
    global CAPTURING
    if RENDERER_FIXTURE is not None:
        activation_fixture_tick(now)
        return
    if CAPTURING is not None:
        capture_tick(now)
        return
    matched = validated_envelope()
    if matched is None: return
    packet = matched["packet"]
    angle = packet["joints"][0]["angle_rad"]
    TEST["minimum_angle"] = min(TEST["minimum_angle"],angle)
    TEST["maximum_angle"] = max(TEST["maximum_angle"],angle)
    current_time = packet["simulation_time_s"]
    if TEST["started"] is None: TEST["started"] = current_time
    if TEST["index"]>=len(TEST_PLAN):
        if TEST["maximum_angle"]-TEST["minimum_angle"]<math.radians(10.):
            raise RuntimeError("Scripted user commands did not produce physical elbow motion")
        if len(REPORT["states"])!=len(TEST_PLAN) or not all(
                state["visual"].get("validated") is True for state in REPORT["states"].values()):
            raise RuntimeError("The native live visual adapter did not validate all physical states")
        REPORT["native_game_validated"] = True
        REPORT["physical_motion_range_deg"] = math.degrees(TEST["maximum_angle"]-TEST["minimum_angle"])
        finish("scripted_test_complete")
        return
    label,duration,target,effort,coactivation = TEST_PLAN[TEST["index"]]
    if not CONTROLS.limits[0]<=math.radians(target)<=CONTROLS.limits[1]:
        raise RuntimeError("The scripted target is outside the physical command domain")
    CONTROLS.target,CONTROLS.effort = math.radians(target),effort
    CONTROLS.coactivation,CONTROLS.mode = coactivation,"manual"
    CONTROLS.payload_mass_kg = 3. if label == "load_heavy" else 0. if label == "unloaded" else 1.
    if current_time-TEST["started"]<duration: return
    if label=="deep_flex" and abs(math.degrees(angle)-target)>5.:
        raise RuntimeError(f"Deep-flexion regression did not reach the physical target: {math.degrees(angle):.3f} versus {target} degrees")
    if (abs(packet["payload_mass_kg"]-CONTROLS.payload_mass_kg)>1e-9
            or label in ("load_heavy", "unloaded") and abs(math.degrees(angle)-target)>2.):
        raise RuntimeError("Live payload or its controlled pose did not reach the requested physical state")
    REPORT["states"][label] = {"packet":packet,"visual":READBACK,
        "requested_command":CONTROLS.request(),"forced_physical_pose":False}
    TEST["index"] += 1
    TEST["started"] = current_time
    if CONFIG["capture"]:
        CONTROLS.paused = True
        CAPTURING = {"label":label,"views":["muscles","fat","skin","physics"],"ready":FRAME+4,"stage":"drain"}
    save()


def tick(delta):
    global FRAME,LAST_REPORT,LAST_PACKET,STATE,READBACK,CONTROLS
    try:
        now = time.monotonic()
        METER.observe(time.perf_counter())
        if WORLD is None:
            if now<READY: return True
            name = METADATA["level"].rsplit("/",1)[-1]
            world = unreal.find_object(None,METADATA["level"]+"."+name)
            if world is not None: initialize(world)
            return True
        FRAME += 1
        if pressed("Escape"):
            finish("user")
            return False
        for name,value in (("One","muscles"),("Two","fat"),("Three","skin"),("Four","physics")):
            if pressed(name): layer(value)
        if pressed("F4"): unreal.SystemLibrary.execute_console_command(WORLD,"stat unit")
        camera_update(min(.1,max(0.,delta)))
        value = BRIDGE.take()
        if value is not None:
            if value.get("schema")!="myo.emil_interactive.v1" or value["packet"].get("schema")!="myo.character_state.v2":
                raise RuntimeError("The interactive physics snapshot has an incompatible schema")
            if value.get("terminated") or value.get("truncated"):
                raise RuntimeError("The physical episode ended: "+str(value.get("termination_reason")))
            STATE,LAST_PACKET = value,now
            PACKETS[value["packet"]["sequence"]] = value
            while len(PACKETS)>64: del PACKETS[next(iter(PACKETS))]
            if CONTROLS is None:
                CONTROLS = Controls(value["packet"],mode=CONFIG["mode"],
                    command_limits_rad=[math.radians(v) for v in METADATA["contracts"]["training_angle_domain_degrees"]])
                REPORT["viewer_command_angle_domain_deg"] = [math.degrees(v) for v in CONTROLS.limits]
                REPORT["physical_joint_limits_rad"] = value["packet"]["joints"][0]["limits_rad"]
        if STATE is None: return True
        PHYSICS.apply(STATE)
        # Repeated held packets also let the adapter read last frame's native
        # bone/curve output. Its readback identifies that asynchronous frame.
        READBACK = VISUAL.apply_state(RENDERER_FIXTURE["envelope"] if RENDERER_FIXTURE is not None else STATE)
        if not isinstance(READBACK,dict): raise RuntimeError("The live visual adapter must publish its actual readback")
        if not CONFIG["testing"]: CONTROLS.update(delta,down,pressed)
        REPORT["viewer_ready"] = True
        if CONFIG["testing"]: test_tick(now)
        if REPORT.get("finished"): return False
        VISUAL.set_paused(CONTROLS.paused)
        BRIDGE.request(**CONTROLS.request(),realtime=True)
        if now-LAST_REPORT>=1.:
            LAST_REPORT = now
            REPORT["progress"] = {"frame":FRAME,"sequence":STATE["packet"]["sequence"],
                "simulation_time_s":STATE["packet"]["simulation_time_s"],"packet_age_s":now-LAST_PACKET,
                "physics_paused":STATE["paused"],"acknowledged_control":STATE["control"],
                "requested_command":CONTROLS.request(),"packet":STATE["packet"],"visual_readback":READBACK,
                "visual_input_source":"renderer_diagnostic_fixture" if RENDERER_FIXTURE is not None else "physical",
                "hud_details_visible":CONTROLS.details}
            REPORT["performance"] = METER.summary()
            REPORT["visual"] = VISUAL.report
            REPORT["physics_view"] = PHYSICS.report
            status = METER.text()+"\n"+telemetry_text(STATE,CONTROLS)
            if CONTROLS.details:
                status += f"\nPacket {STATE['packet']['sequence']} | simulation {STATE['packet']['simulation_time_s']:.2f}s | age {now-LAST_PACKET:.2f}s"
            if READBACK.get("extrapolating_angle"): status += "\nVisual angle outside the ML training range"
            if LAYER == "physics":
                contact = STATE["packet"]["tissue_contact"]
                status += "\nMUJOCO: cyan bones, orange contact hulls, red native tendon paths, yellow mass centers"
                status += f"\nRigid elbow alignment / 1:1 scale | contact {contact['normal_force_N']:.1f} N | compression proxy {contact['max_penetration_m']*1000:.1f} mm"
            unreal.SystemLibrary.print_string(WORLD,status,
                True,False,unreal.LinearColor(.8,1.,.9,1.),1.5,unreal.Name("TutorialInteractiveStatus"))
            save()
        return True
    except Exception:
        REPORT.update(ok=False,finished=True,error=traceback.format_exc())
        save()
        if BRIDGE is not None: BRIDGE.close()
        if PHYSICS is not None:
            try: PHYSICS.close()
            except Exception: unreal.log_error(traceback.format_exc())
        if VISUAL is not None:
            try: VISUAL.close()
            except Exception: unreal.log_error(traceback.format_exc())
        unreal.log_error(REPORT["error"])
        unreal.SystemLibrary.execute_console_command(WORLD,"quit")
        return False


if METADATA.get("schema")!="myo.emil_tutorial_interactive.v1":
    raise RuntimeError("Prepare the independent interactive stand before launching")
save()
HANDLE = unreal.register_ticker_callback(tick,0.)
