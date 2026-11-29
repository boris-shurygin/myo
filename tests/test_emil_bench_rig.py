"""The renderer hinge must not move its elbow or shoulder when the forearm rotates."""

import math
import numpy as np
from integrations.unreal.scripts.emil_bench_rig import build_tracks,multiply,rotate,state_from_packet


def test_fixed_shoulder_and_elbow_with_forearm_twist_child():
    # A tilted shoulder exercises world-to-parent rotation, not just an axis-aligned arm.
    tilt = (0.,math.sin(.3),0.,math.cos(.3))
    bones = []
    for name,parent,p,q in (("humerus_r",None,(2.,3.,4.),tilt),
                            ("ulna_r","humerus_r",(0.,0.,-30.),(0.,0.,0.,1.)),
                            ("hand_r","ulna_r",(15.,0.,-20.),(0.,0.,0.,1.)),
                            ("ulna_r_twist_01","ulna_r",(7.5,0.,-10.),(0.,0.,0.,1.))):
        ancestor = next((b for b in bones if b["name"]==parent),None)
        world_p = np.asarray(ancestor["global_position_cm"])+rotate(ancestor["global_rotation_xyzw"],p) if ancestor else np.asarray(p)
        world_q = multiply(ancestor["global_rotation_xyzw"],q) if ancestor else q
        bones.append({"name":name,"parent":parent,"local_position_cm":p,"local_rotation_xyzw":q,
            "local_scale":(1.,1.,1.),"global_position_cm":world_p.tolist(),"global_rotation_xyzw":world_q})
    tracks,mapping = build_tracks(bones,[math.radians(x) for x in (20,90,130)])
    for index,degrees in enumerate((20,90,130)):
        poses = {}
        for b in bones:
            track = tracks[b["name"]]
            parent = poses.get(b["parent"])
            p = np.asarray(track["position_cm"])
            q = track["rotations_xyzw"][index]
            poses[b["name"]] = (parent[0]+rotate(parent[1],p),multiply(parent[1],q)) if parent else (p,q)
        shoulder,elbow,hand,twist = (poses[n][0] for n in ("humerus_r","ulna_r","hand_r","ulna_r_twist_01"))
        np.testing.assert_allclose(shoulder,bones[0]["global_position_cm"],atol=1e-10)
        np.testing.assert_allclose(elbow,bones[1]["global_position_cm"],atol=1e-10)
        a,b = elbow-shoulder,hand-elbow
        assert abs(math.degrees(math.acos(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)))-degrees)<1e-8
        assert abs(np.linalg.norm(b)-25)<1e-10
        np.testing.assert_allclose(twist,(elbow+hand)/2,atol=1e-10)
    assert mapping["changed_local_tracks"]==["ulna_r"]


def test_renderer_uses_activation_not_excitation_or_force():
    channels = dict(zip(("BIClong","BICshort","BRA","TRIlong","TRIlat","TRImed"),(.2,.4,.3,.1,.05,.02)))
    packet = {"schema":"myo.character_state.v2","joints":[{"angle_rad":math.pi/2}],
        "muscles":[{"name":name,"excitation_command":1.,"excitation_delayed":.8,"activation":activation,
                    "tendon_force_N":500.,"tendon_strain":.03} for name,activation in channels.items()]}
    mapped = state_from_packet(packet)
    assert mapped["angle_degrees"]==90.
    np.testing.assert_allclose(list(mapped["activations"].values()),(.3,.3,.1,.05,.02))
