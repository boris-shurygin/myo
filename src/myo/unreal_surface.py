"""Presentation-only surface transfer. SI poses enter at this named UE boundary."""

import numpy as np


def response_scales(atlas, activation):
    grid = atlas["grid"]
    scales = [float(np.interp(activation, [g["activation"] for g in grid],
                             [g["scales"][i] for g in grid])) for i in range(6)]
    # Exact fixed-end boundary; the end bands also contain adjacent face centres.
    scales[0] = scales[-1] = 1.
    return scales


def rotation_ue(quaternion_wxyz):
    w, x, y, z = quaternion_wxyz
    x, z = -x, -z
    return np.array(((1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
                     (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
                     (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y))))


def prepare(entry):
    result = {key: np.asarray(entry[key], dtype=float) for key in
              ("proximal_cm", "distal_cm", "radial_cm", "longitudinal_u", "distal_weight", "normals")}
    result["weight"] = result["distal_weight"][:, None]
    result["belly_mask"] = np.sin(np.pi * result["longitudinal_u"]) ** 2
    u = result["longitudinal_u"]
    centered = u - u.mean()
    result["axial_vector"] = centered @ result["proximal_cm"] / (centered @ centered)
    result["shorten_belly"] = entry["name"].startswith("BIC")
    attached = result["distal_weight"] > 1e-8
    blend_end = float(np.max(u[attached])) if attached.any() else 0.
    t = np.clip((u - blend_end) / .15, 0, 1)
    mask = t * t * (3 - 2 * t)
    slope = 6 * t * (1 - t) / .15
    wave = np.sin(2 * np.pi * u) / (2 * np.pi)
    # Keep axial movement out of the tendon/pose-blend transition.
    result["axial_profile"] = wave * mask
    result["axial_profile_derivative"] = np.cos(2 * np.pi * u) * mask + wave * slope
    result["triangles"] = np.asarray(entry["triangles"], dtype=np.intp)
    return result


def deform(arrays, proximal_pose, distal_pose, bands, fiber_ratio=1., shorten_belly=True):
    p_rotation = rotation_ue(proximal_pose["quaternion_wxyz"])
    d_rotation = rotation_ue(distal_pose["quaternion_wxyz"])
    p_position = np.asarray(proximal_pose["position_m"]) * (100, -100, 100)
    d_position = np.asarray(distal_pose["position_m"]) * (100, -100, 100)
    response = np.interp(arrays["longitudinal_u"], np.linspace(0, 1, 6), bands)
    # A volume-inspired thickness proxy, not a second physical muscle solver.
    # Display bounds do not clip the physical state or its telemetry.
    ratio = float(np.clip(fiber_ratio, .45, 1.5))
    thickness = 1 + (np.sqrt(1 / ratio) - 1) * arrays["belly_mask"]
    gain = response * thickness - 1
    offset = arrays["radial_cm"] * gain[:, None]
    if shorten_belly and arrays["shorten_belly"]:
        # Nonuniform axial shortening of the belly; endpoints stay fixed.
        # This transfers Lf to the presentation, not to joint kinematics.
        shift = (1 - ratio) * arrays["axial_profile"]
        offset = offset + shift[:, None] * arrays["axial_vector"]
    proximal = (arrays["proximal_cm"] + offset) @ p_rotation.T + p_position
    distal = arrays["distal_cm"] @ d_rotation.T + d_position
    weight = arrays["weight"]
    vertices = proximal * (1 - weight) + distal * weight
    # Recompute after deformation: rest normals hide the changed belly shape.
    a, b, c = (vertices[arrays["triangles"][:, i]] for i in range(3))
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(normals, arrays["triangles"][:, i], face_normals)
    # Tiny two-sided source fragments can cancel their averaged normal.
    # Use the largest incident face rather than passing a zero render normal.
    for vertex in np.flatnonzero(np.linalg.norm(normals, axis=1) < 1e-10):
        incident = face_normals[np.any(arrays["triangles"] == vertex, axis=1)]
        if len(incident):
            normals[vertex] = incident[np.argmax(np.linalg.norm(incident, axis=1))]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return vertices, normals, float(np.max(np.linalg.norm(offset, axis=1) * (1 - weight[:, 0])))
