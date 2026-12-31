"""Fixture playback; later stages use the same pose/curve boundary in a PIE world."""

import math
import json
import os
from pathlib import Path
import time
import traceback
import unreal

HANDLE = None
MESHES = {}
WORLD = None
BRIDGE = None
SOLVER = None
SOLVERS = []
BODIES = {}
REPORT = {}
CARRIERS = {}


def stop():
    global HANDLE,WORLD,BRIDGE,SOLVER
    if HANDLE is not None:
        unreal.unregister_slate_post_tick_callback(HANDLE)
    HANDLE = None
    if BRIDGE is not None:
        BRIDGE.close()
    BRIDGE = None
    MESHES.clear()
    CARRIERS.clear()
    BODIES.clear()
    WORLD = None
    SOLVER = None
    SOLVERS.clear()


def pose(meshes,angle,activations=None):
    activations = activations or {}
    for name,mesh in meshes.items():
        instance = mesh.get_anim_instance()
        if instance is None:
            raise RuntimeError("No animation instance on "+mesh.get_path_name())
        if name.endswith("CurveDriver"):
            role = name.removesuffix("CurveDriver")
            value = max(0.,min(1.,activations.get(role,0.)))
            mesh.set_position(value,False)
            mesh.override_animation_data(CARRIERS[role][1],False,False,value,1.)
            continue
        mesh.set_position(max(0.,min(150.,angle))*.02,False)
        mesh.override_animation_data(ANIMATION,False,False,max(0.,min(150.,angle))*.02,1.)


def tick(delta):
    elapsed = time.monotonic()-START
    angle = 75.-55.*math.cos(elapsed*math.tau/8.)
    pose(MESHES,angle)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_invalidate_viewports()


def start(world,*,playing=False,angle=90.):
    global HANDLE,WORLD,ANIMATION,START
    from emil_bench import components,animation_asset,curve_assets
    stop()
    WORLD = world
    ANIMATION = animation_asset()
    MESHES.update(components(world))
    CARRIERS.update(curve_assets())
    for name,mesh in MESHES.items():
        mesh.set_visibility(not name.endswith("Driver"))
        if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is None:
            mesh.call_method("SetMeshDeformer",(None,))
        mesh.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
        mesh.override_animation_data(CARRIERS[name.removesuffix("CurveDriver")][1] if name.endswith("CurveDriver") else ANIMATION,
                                     False,False,0. if name.endswith("CurveDriver") else angle*.02,1.)
    pose(MESHES,angle)
    viewport = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    viewport.editor_set_game_view(True)
    viewport.editor_invalidate_viewports()
    if playing:
        START = time.monotonic()
        HANDLE = unreal.register_slate_post_tick_callback(tick)


def save():
    (OUTPUT/"emil.json").write_text(json.dumps(REPORT,indent=2))


def finish(error=None):
    if error:
        REPORT["error"] = error
    REPORT["finished"] = True
    save()
    stop()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()


def points():
    return {role:[p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(
        body.get_editor_property("mesh"),0)[0]] for role,body in BODIES.items()}


def begin(mode,testing,capture,session_output,hold_angle=None,activation=.85):
    global MODE,TESTING,CAPTURE,OUTPUT,REPORT,HANDLE,START,STEP,CURRENT,WAIT,PREVIOUS,STABLE,FRAME,PENDING,PLAN,HOLD_ANGLE,HOLD_ACTIVATION
    from emil_bench import DATA
    stop()
    MODE,TESTING,CAPTURE = mode,testing,capture
    HOLD_ANGLE,HOLD_ACTIVATION = hold_angle,activation
    OUTPUT = Path(session_output)/("bench-"+mode+"-"+str(time.time_ns()))
    OUTPUT.mkdir(parents=True)
    REPORT = {"ok":False,"mode":mode,"testing":testing,"states":{},"physics_feedback":False,
              "solver":"native Chaos Flesh, quasistatic GS corotated","source":"fixed right-arm fixture"}
    START = time.monotonic()
    CURRENT = math.degrees(json.loads((DATA/"rig.json").read_text())["mapping"]["rest_flexion_rad"])
    PLAN = [("reference",CURRENT,0.),("passive-055",55.,0.),("passive-090",90.,0.),("passive-130",130.,0.)]
    if mode=="activation":
        PLAN = [("passive-090",90.,{}),("active-090",90.,{"Biceps":.85,"Brachialis":.85}),
                ("released-090",90.,{}),("triceps-active-090",90.,
                    {"TricepsLong":.85,"TricepsLateral":.85,"TricepsMedial":.85}),
                ("triceps-released-090",90.,{})]
    STEP,WAIT,STABLE,FRAME = 0,0,0,0
    PREVIOUS = PENDING = None
    globals().pop("LAST_STATE",None)
    save()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
    HANDLE = unreal.register_slate_post_tick_callback(native_tick)
    return {"submitted":True,"output":str(OUTPUT),"mode":mode}


def initialize(world):
    global WORLD,ANIMATION,SOLVER,BRIDGE
    from emil_bench import components,animation_asset,curve_assets,PROJECT
    WORLD = world
    ANIMATION = animation_asset()
    MESHES.update(components(world))
    CARRIERS.update(curve_assets())
    SOLVERS.extend(a.get_editor_property("solver_component") for a in
                   unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
                   if any(a.get_editor_property("solver_component").get_editor_property("connected_objects").get_editor_property("DeformableComponents")))
    SOLVER = SOLVERS[0]
    for solver in SOLVERS:
        solver.set_component_tick_enabled(False)
    for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor):
        tags = [str(t).removeprefix("Bench_") for t in actor.tags if str(t).startswith("Bench_")]
        if not tags:
            continue
        body = actor.get_editor_property("flesh_component")
        body.get_editor_property("mesh").set_visibility(False)
        BODIES[tags[0]] = body
        body.add_tick_prerequisite_component(body.get_editor_property("primary_solver_component"))
        for mesh in actor.get_components_by_class(unreal.SkeletalMeshComponent):
            mesh.remove_tick_prerequisite_component(body)
    for name,mesh in MESHES.items():
        mesh.set_visibility(not name.endswith("Driver"))
        mesh.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
        mesh.override_animation_data(CARRIERS[name.removesuffix("CurveDriver")][1] if name.endswith("CurveDriver") else ANIMATION,
                                     False,False,0. if name.endswith("CurveDriver") else CURRENT*.02,1.)
        for solver in SOLVERS:
            solver.add_tick_prerequisite_component(mesh)
    for role,body in BODIES.items():
        MESHES[role].call_method("SetMeshDeformer",(unreal.load_asset("/ChaosFlesh/Deformers/DG_FleshDeformer"),))
    camera = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)[0]
    player = unreal.GameplayStatics.get_player_controller(world,0)
    if player:
        player.set_view_target_with_blend(camera)
    REPORT["bodies"] = list(BODIES)
    REPORT["solver_settings"] = {"substeps":SOLVER.get_editor_property("solver_timing").get_editor_property("NumSubSteps"),
        "iterations":SOLVER.get_editor_property("solver_timing").get_editor_property("NumSolverIterations"),
        "step_s":SOLVER.get_editor_property("solver_timing").get_editor_property("TimeStepSize"),
        "quasistatic":SOLVER.get_editor_property("solver_evolution").get_editor_property("SolverQuasistatics").get_editor_property("bDoQuasistatics"),
        "solvers":len(SOLVERS),
        "connected_bodies":sum(sum(c is not None for c in s.get_editor_property("connected_objects").get_editor_property("DeformableComponents")) for s in SOLVERS)}
    if MODE=="mujoco":
        from emil_live_bridge import LiveBridge
        os.environ["MYO_EMIL_NORMAL_PRIORITY"] = "1"
        BRIDGE = LiveBridge(PROJECT,OUTPUT)
        REPORT["source"] = "live MuJoCo MyoArm, heuristic; activation curves are physical activations"
    save()


def native_tick(delta):
    global FRAME,CURRENT,STEP,WAIT,PREVIOUS,STABLE,PENDING,PENDING_TIME,LAST_STATE
    try:
        editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
        game = editor.get_game_world()
        if WORLD is None:
            if game is None or "Bones" not in __import__("emil_bench").components(game):
                return
            initialize(game)
        elif game is None:
            REPORT["cancelled"] = True
            save()
            stop()
            return
        if unreal.GameplayStatics.is_game_paused(game):
            if BRIDGE:
                BRIDGE.reset_clock()
            return
        FRAME += 1
        if FRAME<12:
            pose(MESHES,CURRENT)
            return
        if PENDING:
            if not PENDING.exists():
                if time.monotonic()-PENDING_TIME>15:
                    raise RuntimeError("No external screenshot within 15 seconds")
                return
            PENDING = None
        for solver in SOLVERS:
            solver.set_component_tick_enabled(True)
        activations = {}
        if TESTING and MODE!="mujoco":
            if STEP>=len(PLAN):
                REPORT["ok"] = all(s["converged"] and s["activation_curve_error"]<.001 for s in REPORT["states"].values())
                if MODE=="activation":
                    low = json.loads((OUTPUT/"passive-090-vertices.json").read_text())
                    high = json.loads((OUTPUT/"active-090-vertices.json").read_text())
                    released = json.loads((OUTPUT/"released-090-vertices.json").read_text())
                    triceps_high = json.loads((OUTPUT/"triceps-active-090-vertices.json").read_text())
                    triceps_released = json.loads((OUTPUT/"triceps-released-090-vertices.json").read_text())
                    response = {}
                    for role,p in low.items():
                        peak,release = (triceps_high,triceps_released) if role.startswith("Triceps") else (high,released)
                        response[role] = {"activation_rms_cm":math.sqrt(sum(math.dist(a,b)**2 for a,b in zip(p,peak[role]))/len(p)),
                            "release_rms_cm":math.sqrt(sum(math.dist(a,b)**2 for a,b in zip(p,release[role]))/len(p))}
                    REPORT["activation_response"] = response
                    REPORT["ok"] &= all(v["activation_rms_cm"]>.01 and v["release_rms_cm"]<.5*v["activation_rms_cm"] for v in response.values())
                    states = list(REPORT["states"].values())
                    fixed = states[0]["rig"]["joint_positions_cm"]
                    drift = max(math.dist(s["rig"]["joint_positions_cm"][n],p)
                                for s in states for n,p in fixed.items())
                    REPORT["isometric_joint_drift_cm"] = drift
                    REPORT["ok"] &= drift<1e-4
                finish()
                return
            label,target,activation = PLAN[STEP]
            activations = activation if isinstance(activation,dict) else {"Biceps":activation,"Brachialis":activation}
        elif MODE=="mujoco":
            value = BRIDGE.take()
            if value is not None:
                LAST_STATE = value
            if "LAST_STATE" not in globals():
                return
            packet = LAST_STATE["packet"]
            from emil_bench_rig import state_from_packet
            state = state_from_packet(packet)
            target,activations = state["angle_degrees"],state["activations"]
            label = LAST_STATE["phase"]
        else:
            phase = (FRAME-12)/30
            target = 75.-55.*math.cos(phase*math.tau/8)
            if MODE=="activation":
                target = 90. if phase<6 else target
                level = .85 if 1.5<=phase%14<4. else .15+.35*(1+math.sin(phase*math.tau/8))/2
                activations = {"Biceps":level,"Brachialis":level,"TricepsLong":.05,
                               "TricepsLateral":.05,"TricepsMedial":.05}
            if HOLD_ANGLE is not None:
                target = HOLD_ANGLE
                activations = ({"Biceps":HOLD_ACTIVATION,"Brachialis":HOLD_ACTIVATION}
                               if MODE=="activation" else {})
            label = MODE
        # Once live coupling begins, bone pose is the received physical pose.
        # Only the initial fixture warmup and scripted validation ramp are gradual.
        change = target-CURRENT if MODE=="mujoco" and REPORT.get("bridge_ready") else max(-.5,min(.5,target-CURRENT))
        CURRENT += change
        pose(MESHES,CURRENT,activations)
        from emil_bench import CURVES,inspect
        REPORT["progress"] = {"frame":FRAME,"pose":label,"elbow_deg":CURRENT,"activation":activations,
            "actual_curves":{role:MESHES[role+"CurveDriver"].get_anim_instance().get_curve_value(curve) for role,curve in CURVES.items() if role in BODIES}}
        if MODE=="mujoco":
            if abs(target-CURRENT)<.001:
                REPORT["bridge_ready"] = True
                BRIDGE.request(realtime=True)
            REPORT["progress"].update({"source_angle_deg":target,"physical_sequence":packet["sequence"],
                                       "source_time_s":LAST_STATE["source_time_s"]})
            rig = inspect(WORLD)
            coupling = REPORT.setdefault("coupling",{"samples":0,"max_angle_error_deg":0.,"max_activation_error":0.,
                "physical_control_steps":0,"phases":[],"render_angle_range_deg":[180.,-180.]})
            if REPORT.get("bridge_ready"):
                coupling["samples"] += 1
                coupling["max_angle_error_deg"] = max(coupling["max_angle_error_deg"],abs(rig["elbow_degrees"]-target))
                coupling["max_activation_error"] = max(coupling["max_activation_error"],
                    max(abs(REPORT["progress"]["actual_curves"][r]-v) for r,v in activations.items()))
                coupling["physical_control_steps"] = LAST_STATE["total_control_steps"]
                coupling["render_angle_range_deg"] = [min(coupling["render_angle_range_deg"][0],rig["elbow_degrees"]),
                                                       max(coupling["render_angle_range_deg"][1],rig["elbow_degrees"])]
                if label not in coupling["phases"]:
                    coupling["phases"].append(label)
            with (OUTPUT/"renderer.jsonl").open("a") as log:
                log.write(json.dumps({"source":LAST_STATE,"renderer":REPORT["progress"]})+"\n")
            if TESTING and coupling["physical_control_steps"]>=899:
                REPORT["ok"] = coupling["max_angle_error_deg"]<.03 and coupling["max_activation_error"]<.001 and len(coupling["phases"])==2
                finish()
                return
        if FRAME%10==0:
            REPORT["wall_fps"] = FRAME/(time.monotonic()-START)
            save()
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_invalidate_viewports()
        if FRAME%5==0:
            unreal.SystemLibrary.print_string(WORLD,
                f"Bench: {MODE} | FPS {REPORT.get('wall_fps',0):.1f} | elbow {CURRENT:.1f} | biceps {activations.get('Biceps',0):.2f}",
                True,False,unreal.LinearColor(.7,1.,.8,1.),.6,unreal.Name("BenchStatus"))
        if not TESTING or MODE=="mujoco":
            return
        if abs(target-CURRENT)>.001:
            WAIT,PREVIOUS,STABLE = 0,None,0
            return
        WAIT += 1
        if WAIT%10:
            return
        positions = points()
        if any(not p for p in positions.values()):
            raise RuntimeError("Native solver boundary is empty")
        drift = max(math.dist(a,b) for role,p in positions.items() for a,b in zip(p,PREVIOUS[role])) if PREVIOUS else None
        PREVIOUS = positions
        STABLE = STABLE+1 if drift is not None and drift<.005 else 0
        REPORT["progress"].update({"settle_frames":WAIT,"max_drift_10_frames_cm":drift})
        REPORT["settling"] = {"pose":label,"frames":WAIT,"max_drift_10_frames_cm":drift}
        save()
        if STABLE<3 and WAIT<300:
            return
        state = {"angle_deg":CURRENT,"activation":activations,"converged":STABLE>=3,
            "max_drift_10_frames_cm":drift,"settle_frames":WAIT,"vertices":{r:len(p) for r,p in positions.items()},
            "actual_curves":REPORT["progress"]["actual_curves"],"rig":inspect(WORLD)}
        state["activation_curve_error"] = max(abs(v-activations.get(role,0.)) for role,v in state["actual_curves"].items())
        REPORT["states"][label] = state
        (OUTPUT/(label+"-vertices.json")).write_text(json.dumps(positions))
        if CAPTURE:
            PENDING = OUTPUT/(label+".png")
            PENDING_TIME = time.monotonic()
            REPORT["capture_request"] = str(PENDING)
            for solver in SOLVERS:
                solver.set_component_tick_enabled(False)
        STEP += 1
        WAIT,PREVIOUS,STABLE = 0,None,0
        save()
    except Exception:
        finish(traceback.format_exc())
