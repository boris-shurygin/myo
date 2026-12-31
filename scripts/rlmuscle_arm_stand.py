"""Isolate the source elbow motion without inventing a new joint axis/pivot."""
import numpy as np


def rigid_fit(rest, current):
    a,b=rest.astype(float),current.astype(float)
    ac,bc=a.mean(0),b.mean(0)
    u,_,vt=np.linalg.svd((a-ac).T@(b-bc))
    rotation=u@vt
    if np.linalg.det(rotation)<0:
        u[:,-1]*=-1
        rotation=u@vt
    return rotation,bc-ac@rotation


class ElbowStandSource:
    """Fixed upper arm; rigid forearm+hand from the authored relative ulna pose.

    Remove humerus/world motion, retain the ulna motion relative to humerus.
    Hand and radius share that rigid transform, keeping wrist/finger pose.
    This is a filtered source trajectory, not a calibrated MuJoCo hinge.
    """
    def __init__(self, source, bone_geo):
        self.original=source
        self.tris=source.tris
        self.n_verts=source.n_verts
        self.rest=source.positions(1).copy()
        names=bone_geo.prim_attr_strings('muscle_id')
        groups=bone_geo.prim_attr('muscle_id')
        faces=self.tris.reshape(-1,3)
        self.humerus=np.unique(faces[groups==names.index('R_humerus')])
        self.ulna=np.unique(faces[groups==names.index('R_ulna')])
        selected=[i for i,n in enumerate(names) if n.startswith('R_') and
            any(part in n for part in ('ulna','radius','wrist','metacarpal','finger'))]
        moving_faces=np.isin(groups,selected)
        self.moving=np.unique(faces[moving_faces])
        if np.intersect1d(self.moving,np.unique(faces[~moving_faces])).size:
            raise RuntimeError('Bone components share vertices across the fixed/moving boundary')
        self.fixed=np.setdiff1d(np.arange(self.n_verts),self.moving)
        self.hand=np.unique(faces[np.isin(groups,[i for i,n in enumerate(names)
            if n.startswith('R_') and any(part in n for part in ('wrist','metacarpal','finger'))])])
        self._cache={1:self.rest}

    def positions(self, frame):
        if frame not in self._cache:
            pose=self.original.positions(frame)
            rh,th=rigid_fit(self.rest[self.humerus],pose[self.humerus])
            ru,tu=rigid_fit(self.rest[self.ulna],pose[self.ulna])
            rotation=ru@rh.T
            translation=(tu-th)@rh.T
            result=self.rest.copy()
            result[self.moving]=(self.rest[self.moving].astype(float)@rotation+translation).astype(np.float32)
            self._cache[frame]=result
        return self._cache[frame]
