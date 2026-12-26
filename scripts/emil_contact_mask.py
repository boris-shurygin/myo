"""Reference-space eligibility for native point/triangle self-contact.

Native NRing exclusions do not protect opposite sides of a thin source tendon.
This conservative point mask excludes reference-proximate queries; it changes
neither rest geometry nor mechanical attachments. Thin excluded regions need
separate contact authoring; this is not a complete pairwise exclusion map.
"""

import numpy as np

from scripts.emil_muscle_bindings import closest_triangle_binding


def reference_contact_mask(points,faces,fixed,*,radius=.2,excluded_rings=3):
    points=np.asarray(points,dtype=float);faces=np.asarray(faces,dtype=int)
    surface=np.unique(faces)
    neighbours=[set() for _ in points];incident=[set() for _ in points]
    for index,(a,b,c) in enumerate(faces):
        neighbours[a].update((b,c));neighbours[b].update((a,c));neighbours[c].update((a,b))
        for vertex in (a,b,c):incident[vertex].add(index)
    triangles=points[faces];low=triangles.min(1);high=triangles.max(1)
    eligible=np.zeros(len(points),dtype=bool)
    near=[];negative=[];distances=[]
    for vertex in surface:
        if excluded_rings>1:
            ring=set(neighbours[vertex]);front=set(ring)
            for _ in range(excluded_rings-2):
                more={v for p in front for v in neighbours[p]}-ring-{int(vertex)}
                ring.update(more);front=more
        elif excluded_rings==1:ring={int(vertex)}
        else:ring=set()
        excluded={t for p in ring for t in incident[p]}
        candidates=np.flatnonzero(((points[vertex]>=low-radius)&(points[vertex]<=high+radius)).all(1))
        candidates=np.array([i for i in candidates if i not in excluded],dtype=int)
        close=False
        if len(candidates):
            parent,_,offset,distance=closest_triangle_binding(points[vertex],points,faces[candidates])
            close=distance<radius
            if close:
                near.append(int(vertex));distances.append(distance)
                a,b,c=points[parent[:3]]
                if np.dot(np.cross(b-a,c-a),points[vertex]-a)>0:negative.append(int(vertex))
        eligible[vertex]=not fixed[vertex] and not close
    return eligible,{'radius_cm':radius,'excluded_rings':excluded_rings,'surface_vertices':len(surface),
        'eligible_free_surface_vertices':int(eligible.sum()),'reference_proximate_vertices':len(near),
        'nearest_inward_halfspace_vertices':len(negative),'near_vertices':near,'negative_phi_vertices':negative,
        'minimum_reference_proximity_cm':min(distances) if distances else None,
        'scope':'Conservative point mask: disable every reference-proximate query and fixed vertex. No pairwise filtering; thin excluded regions remain outside self-contact.'}
