"""Plan a narrow, explicit replacement of incompatible native bone pins."""

import math
import numpy as np

from scripts.analyze_emil_surface_bindings import volumes


def same_bone_weights(indices_a, weights_a, indices_b, weights_b):
    a,b = (dict(zip(indices,weights)) for indices,weights in ((indices_a,weights_a),(indices_b,weights_b)))
    return all(np.isclose(a.get(i,0.),b.get(i,0.),rtol=2e-6,atol=2e-6) for i in a.keys()|b.keys())


def attachment_frontier(cells, fixed, bone_ids):
    """Hard corners of cells touching more than one rigid bone assignment."""
    tags = bone_ids[cells]
    pinned = fixed[cells]
    mixed = pinned.any(1) & (np.where(pinned, tags, -1).max(1)
                             != np.where(pinned, tags, np.iinfo(np.int32).max).min(1))
    selected = np.unique(cells[mixed])
    return selected[fixed[selected]], np.flatnonzero(mixed)


def source_guided_frontier(cells, fixed, bones, weights, reference):
    """Use Emil skinning to identify a compliant hinge transition, not hard LBS.

    Multiple reference bones that move together are one rigid group in this
    fixed-shoulder, fixed-wrist bench. Skin weights guide the transition only;
    they are not asserted to be calibrated anatomical attachments.
    """
    moving = {"ulna_r"}
    while True:
        more = {b["name"] for b in reference if b["parent"] in moving}-moving
        if not more:
            break
        moving.update(more)
    fraction = np.array([sum(w for b,w in zip(bb,ww) if reference[b]["name"] in moving)/sum(ww)
                         if len(ww) else 0. for bb,ww in zip(bones,weights)])
    blended = fixed & (fraction>1e-6) & (fraction<1-1e-6)
    frontier, mixed = attachment_frontier(cells, fixed & ~blended, (fraction>.5).astype(int))
    return np.union1d(np.flatnonzero(blended), frontier), mixed, int(blended.sum())


def rest_elastic_diagonal(rest, cells, young, poisson):
    """Trace/3 of the native GS rest elastic Hessian, before the common dt^2.

    This is a numerical stiffness proxy in native Flesh units, not an anatomical
    material calibration. Static fascia springs are deliberately not included.
    """
    matrix = np.transpose(rest[cells[:, 1:]]-rest[cells[:, :1]], (0, 2, 1))
    inverse = np.linalg.inv(matrix)
    gradients = np.concatenate([-inverse.sum(1, keepdims=True), inverse], axis=1)
    e, nu = young[cells].mean(1), poisson[cells].mean(1)
    mu, lam = e/(2*(1+nu)), e*nu/((1+nu)*(1-2*nu))
    local = (2*mu+lam/3)[:, None] * volumes(rest, cells)[:, None] * np.sum(gradients**2, axis=2)
    return np.bincount(cells.ravel(), weights=local.ravel(), minlength=len(rest))


def hard_pin_sweep(native, rig, angles=range(15, 161)):
    rest = native.read("Vertices", "Vertex", 1, 3).astype(float)
    cells = native.read("Tetrahedral", "Tetrahedron", 33, 4, "<i4")
    fixed = native.read("Vertices", "KinematicWeight", 9).ravel() == 1
    bones = native.read("Vertices", "BoneIndices", 37, dtype="<i4", nested=True)
    weights = native.read("Vertices", "BoneWeights", 38, nested=True)
    reference, mapping = rig["reference"], rig["mapping"]
    moving = {"ulna_r"}
    while True:
        more = {b["name"] for b in reference if b["parent"] in moving}-moving
        if not more:
            break
        moving.update(more)
    fraction = np.array([sum(w for b, w in zip(bb, ww) if reference[b]["name"] in moving)
                         for bb, ww in zip(bones, weights)])
    total = np.array([ww.sum() for ww in weights])
    selected = cells[fixed[cells].all(1)]
    if not len(selected):
        raise RuntimeError("An empty hard-cell set does not establish a correct rig")
    reference_volume = volumes(rest, selected)
    axis, hinge = np.array(mapping["hinge_axis_world"]), np.array(mapping["hinge_position_cm"])
    vector = rest-hinge
    rows = []
    for angle in angles:
        theta = math.radians(angle)-mapping["rest_flexion_rad"]
        rotated = (vector*math.cos(theta)+np.cross(axis, vector)*math.sin(theta)
                   +np.outer(vector@axis, axis)*(1-math.cos(theta))+hinge)
        predicted = rest*total[:, None]+fraction[:, None]*(rotated-rest)
        jacobian = volumes(predicted, selected)/reference_volume
        rows.append({"angle_deg":float(angle),"inverted_hard_tets":int((jacobian<=0).sum()),
                     "minimum_J":float(jacobian.min())})
    return {"passed":not any(row["inverted_hard_tets"] for row in rows),"fem_run":False,
            "hard_tetrahedra":len(selected),"states":rows,
            "scope":"Prescribed hard corners only; does not establish free-cell or anatomical quality"}
