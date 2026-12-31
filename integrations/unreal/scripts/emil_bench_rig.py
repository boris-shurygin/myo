"""Renderer boundary: fixed source shoulder and a single elbow hinge. Units are cm/radians."""

import math


def multiply(a,b):
    x,y,z,w = a
    u,v,s,t = b
    return (w*u+x*t+y*s-z*v,w*v-x*s+y*t+z*u,w*s+x*v-y*u+z*t,w*t-x*u-y*v-z*s)


def inverse(q):
    norm = sum(x*x for x in q)
    return tuple((-x if i<3 else x)/norm for i,x in enumerate(q))


def rotate(q,p):
    return multiply(multiply(q,(*p,0.)),inverse(q))[:3]


def normalize(v):
    length = math.sqrt(sum(x*x for x in v))
    return tuple(x/length for x in v)


def state_from_packet(packet):
    """Only named physical activations and elbow angle cross this presentation boundary."""
    if packet["schema"]!="myo.character_state.v2":
        raise ValueError("The bench requires v2 physical telemetry")
    muscles = {m["name"]:m for m in packet["muscles"]}
    return {"angle_degrees":math.degrees(packet["joints"][0]["angle_rad"]),
        "activations":{"Biceps":(muscles["BIClong"]["activation"]+muscles["BICshort"]["activation"])/2,
            "Brachialis":muscles["BRA"]["activation"],"TricepsLong":muscles["TRIlong"]["activation"],
            "TricepsLateral":muscles["TRIlat"]["activation"],"TricepsMedial":muscles["TRImed"]["activation"]}}


def build_tracks(bones,angles_rad):
    """All local reference tracks stay unchanged except ulna_r rotation."""
    by_name = {b["name"]:b for b in bones}
    shoulder,elbow,hand = (by_name[n]["global_position_cm"] for n in ("humerus_r","ulna_r","hand_r"))
    upper,lower = (normalize(tuple(y-x for x,y in zip(a,b))) for a,b in ((shoulder,elbow),(elbow,hand)))
    rest_angle = math.acos(max(-1.,min(1.,sum(x*y for x,y in zip(upper,lower)))))
    axis = normalize((upper[1]*lower[2]-upper[2]*lower[1],upper[2]*lower[0]-upper[0]*lower[2],
                      upper[0]*lower[1]-upper[1]*lower[0]))
    tracks = {}
    for bone in bones:
        rotations = [bone["local_rotation_xyzw"] for _ in angles_rad]
        if bone["name"]=="ulna_r":
            parent = by_name[bone["parent"]]["global_rotation_xyzw"]
            rotations = []
            for angle in angles_rad:
                half = (angle-rest_angle)/2
                delta = (*[x*math.sin(half) for x in axis],math.cos(half))
                rotations.append(multiply(inverse(parent),multiply(delta,bone["global_rotation_xyzw"])))
        tracks[bone["name"]] = {"position_cm":bone["local_position_cm"],"scale":bone["local_scale"],
                               "rotations_xyzw":rotations}
    return tracks,{"source":"Emil right source reference pose","rest_flexion_rad":rest_angle,
        "hinge_axis_world":axis,"hinge_position_cm":elbow,"fixed_humerus_position_cm":shoulder,
        "changed_local_tracks":["ulna_r"],"physics_feedback":False}
