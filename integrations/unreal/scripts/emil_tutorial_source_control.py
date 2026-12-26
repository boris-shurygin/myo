"""Native passive parity control using original Emil poses, without our hinge.

This separate control deliberately includes the source shoulder/wrist motion.
It does not replace the fixed stand or claim anatomical registration to MuJoCo.
"""

import importlib
import json
import math

import unreal

import emil_tutorial_aligned
importlib.reload(emil_tutorial_aligned)
from emil_tutorial_aligned import locations, CLIP, _load, write


SOURCE_TIMES = (0., 2.6)


def input_poses(driver):
    from emil_tutorial_standalone import _pose_values
    original = _load(CLIP)
    _, local = _pose_values(original, driver, SOURCE_TIMES, source_raw=True)
    options = unreal.AnimPoseEvaluationOptions(optional_skeletal_mesh=driver,
        evaluate_curves=True, evaluation_type=unreal.AnimDataEvalType.RAW,
        incorporate_root_motion_into_pose=False)
    rows = []
    for time in SOURCE_TIMES:
        pose = unreal.AnimPoseExtensions.get_anim_pose_at_time(original, time, options)
        joints = {name:list(pose.get_bone_pose(name,unreal.AnimPoseSpaces.WORLD).translation.to_tuple())
                  for name in ("humerus_r","ulna_r","hand_r")}
        p,e,h = (joints[n] for n in ("humerus_r","ulna_r","hand_r"))
        up=[b-a for a,b in zip(p,e)];low=[b-a for a,b in zip(e,h)]
        cosine=sum(a*b for a,b in zip(up,low))/math.sqrt(sum(v*v for v in up)*sum(v*v for v in low))
        rows.append({"angle_deg":math.degrees(math.acos(max(-1.,min(1.,cosine)))),
            "activations":[0.,0.,0.], "source_time_s":time, "source_joints_cm":joints,
            "motion_source":"Original Emil animation; no fixed-hinge substitution"})
    return local, rows


def make_animation(pipeline, directory):
    from emil_tutorial_standalone import _lossless_bone_settings, _pose_values, _unit_quaternion
    driver = _load(pipeline.ROOT + "/SK_RightBones")
    local, rows = input_poses(driver)
    path = pipeline.ANIMATION
    animation = unreal.load_asset(path)
    if animation is None:
        factory = unreal.AnimSequenceFactory()
        factory.set_editor_property("target_skeleton",driver.skeleton)
        animation = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            path.rsplit("/",1)[1],pipeline.ROOT,unreal.AnimSequence,factory)
        controller = animation.get_editor_property("controller")
        controller.open_bracket("Exact source-animation parity poses",False)
        records = local + [local[-1]]
        try:
            controller.set_frame_rate(unreal.FrameRate(30,1),False)
            controller.set_number_of_frames(unreal.FrameNumber(len(rows)),False)
            for name in records[0]["bones"]:
                controller.add_bone_curve(name,False)
                track=[r["bones"][name] for r in records]
                if not controller.set_bone_track_keys(name,
                    [unreal.Vector(*r["translation_cm"]) for r in track],
                    [unreal.Quat(*r["rotation_xyzw"]) for r in track],
                    [unreal.Vector(*r["scale"]) for r in track],False):
                    raise RuntimeError("Cannot preserve original source track " + name)
            for name in pipeline.CURVES:
                identifier=unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
                    unreal.AnimationCurveIdentifier(),name,unreal.RawCurveTrackTypes.RCT_FLOAT)
                if not controller.add_curve(identifier,0,False) or not controller.set_curve_keys(identifier,
                    [unreal.RichCurveKey(time=i/30,value=0.) for i in range(len(records))],False):
                    raise RuntimeError("Cannot author zero activation in the source control")
        finally:
            controller.close_bracket(False)
        animation.set_editor_property("bone_compression_settings",_lossless_bone_settings())
    animation.set_editor_property("curve_compression_settings",pipeline._uniform_curve_settings())
    pipeline._finish_interactive_compression(animation)
    unreal.EditorAssetLibrary.save_loaded_asset(animation,only_if_is_dirty=False)
    _, actual = _pose_values(animation,driver,[i/30 for i in range(len(rows))])
    errors={"translation_cm":0.,"quaternion":0.,"scale":0.,"curves":0.}
    for expected,record in zip(local,actual):
        if len(record["bones"]) != 87:
            raise RuntimeError("Source parity requires every one of87 bones")
        for name,pose in expected["bones"].items():
            got=record["bones"][name]
            a,_=_unit_quaternion(pose["rotation_xyzw"]);b,_=_unit_quaternion(got["rotation_xyzw"])
            errors["translation_cm"]=max(errors["translation_cm"],math.dist(pose["translation_cm"],got["translation_cm"]))
            errors["quaternion"]=max(errors["quaternion"],min(math.dist(a,b),math.dist(a,[-v for v in b])))
            errors["scale"]=max(errors["scale"],max(abs(a-b) for a,b in zip(pose["scale"],got["scale"])))
        if set(record["curves"]) != set(pipeline.CURVES):
            raise RuntimeError("Native parity animation lost its explicit zero activation curves")
        errors["curves"]=max(errors["curves"],max(abs(v) for v in record["curves"].values()))
    if errors["translation_cm"]>1e-4 or max(errors[k] for k in ("quaternion","scale","curves"))>1e-5:
        raise RuntimeError("Native original-pose compression parity failed: " + str(errors))
    write(directory,"original-pose-preflight.json",{"source_animation":CLIP,"source_times_s":SOURCE_TIMES,
        "bones":87,"errors":errors,"native_compressed_verified":True,"poses":rows})
    rig=json.loads((directory/"rig.json").read_text())
    rig["mapping"].update(hinge_position_cm=rows[0]["source_joints_cm"]["ulna_r"],
        fixed_humerus_position_cm=rows[0]["source_joints_cm"]["humerus_r"],
        source="Original animation parity control; per-state source anchors, no fixed shoulder claim")
    write(directory,"rig.json",rig)
    return animation,rows


def start():
    root,directory,level=locations("source")
    import emil_tutorial_interactive_dataset as p
    p.stop();p=importlib.reload(p)
    p.ROOT,p.DATA,p.LEVEL=root,directory,level
    p.ANIMATION=root+"/A_NativeOriginalPoseControl"
    p.BENCH_ANIMATION=root+"/A_NativeOriginalPoseBenchmark"
    p.POSE_STEP_DEGREES=2.
    p.write=lambda name,value:write(directory,name,value)
    p.animation=lambda benchmark=False:make_animation(p,directory)
    original_tick=p.tick
    def source_tick(delta):
        if p.REPORT:
            row=p.REPORT["plan"][p.REPORT["index"]]
            p.REPORT.setdefault("rig_mapping",{}).update(
                hinge_position_cm=row["source_joints_cm"]["ulna_r"],
                fixed_humerus_position_cm=row["source_joints_cm"]["humerus_r"])
        original_tick(delta)
    p.tick=source_tick
    return p.start(False)


if "REQUEST" in globals():
    RESULT=start()
