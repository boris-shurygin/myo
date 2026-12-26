"""Rigid elbow registration for a 1:1 SI diagnostic, independent of Unreal."""

import math


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def unit(a):
    length = math.sqrt(dot(a, a))
    if length < 1e-9: raise ValueError("Degenerate physical registration frame")
    return [v / length for v in a]


def frame(shoulder, elbow, wrist):
    up = unit(sub(shoulder, elbow))
    lower = sub(wrist, elbow)
    side = unit([v - dot(lower, up) * u for v, u in zip(lower, up)])
    front = [up[1]*side[2]-up[2]*side[1], up[2]*side[0]-up[0]*side[2], up[0]*side[1]-up[1]*side[0]]
    return [side, front, up]


def reflected_cm(point):
    return [point[0] * 100., -point[1] * 100., point[2] * 100.]


def quaternion(matrix):
    trace = sum(matrix[i][i] for i in range(3))
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2.
        return [(matrix[2][1]-matrix[1][2])/s, (matrix[0][2]-matrix[2][0])/s,
                (matrix[1][0]-matrix[0][1])/s, .25*s]
    i = max(range(3), key=lambda k: matrix[k][k])
    j, k = (i+1) % 3, (i+2) % 3
    s = math.sqrt(1. + matrix[i][i] - matrix[j][j] - matrix[k][k]) * 2.
    q = [0., 0., 0., 0.]
    q[i], q[j], q[k], q[3] = .25*s, (matrix[j][i]+matrix[i][j])/s, (matrix[k][i]+matrix[i][k])/s, (matrix[k][j]-matrix[j][k])/s
    return q


def multiply(a, b):
    x, y, z, w = a
    xx, yy, zz, ww = b
    return [w*xx+x*ww+y*zz-z*yy, w*yy-x*zz+y*ww+z*xx,
            w*zz+x*yy-y*xx+z*ww, w*ww-x*xx-y*yy-z*zz]


class PhysicsBoundary:
    def __init__(self, reference, emil_reference):
        bones = {row["name"]: row["global_position_cm"] for row in emil_reference}
        self.origin_cm = bones["ulna_r"]
        self.source_origin_cm = reflected_cm(reference["elbow_position_m"])
        source = frame(*(reflected_cm(reference[key]) for key in
                         ("shoulder_position_m", "elbow_position_m", "wrist_position_m")))
        target = frame(*(bones[name] for name in ("humerus_r", "ulna_r", "hand_r")))
        self.rotation = [[sum(target[k][i] * source[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        self.rotation_xyzw = quaternion(self.rotation)

    def position(self, position_m):
        delta = sub(reflected_cm(position_m), self.source_origin_cm)
        return [v + dot(row, delta) for v, row in zip(self.origin_cm, self.rotation)]

    def orientation(self, quaternion_wxyz):
        w, x, y, z = quaternion_wxyz
        return multiply(self.rotation_xyzw, [-x, y, -z, w])

    def axis(self, vector):
        """An angular axis is axial: reflection adds the determinant sign."""
        reflected=[-vector[0],vector[1],-vector[2]]
        return unit([dot(row,reflected) for row in self.rotation])
