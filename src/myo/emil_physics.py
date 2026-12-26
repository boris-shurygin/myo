"""Read-only physical geometry and native poses for the Emil diagnostic overlay."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


SCHEMA = "myo.emil_physics_geometry.v1"


class PhysicsDebug:
    def __init__(self, env):
        self.env = env
        model = env.model
        self.data = mujoco.MjData(model)
        contacts = set(map(int, env.geometry.contact_geom_ids))
        self.geoms = [i for i in range(model.ngeom)
                      if (model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[i] == 0)
                      or i in contacts or i == model.geom("payload").id]
        self.roles = {i: ("contact" if i in contacts else "payload" if model.geom(i).name == "payload" else "bone")
                      for i in self.geoms}
        self.scene = mujoco.MjvScene(model, maxgeom=4096)
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0
        self.option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
        self.camera = mujoco.MjvCamera()

    def export(self, path):
        model = self.env.model
        mesh_ids = sorted({int(model.geom_dataid[i]) for i in self.geoms
                           if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH})
        meshes = {}
        for index in mesh_ids:
            vertex, face = model.mesh_vertadr[index], model.mesh_faceadr[index]
            meshes[str(index)] = {
                "vertices_m": model.mesh_vert[vertex:vertex + model.mesh_vertnum[index]].tolist(),
                "triangles": model.mesh_face[face:face + model.mesh_facenum[index]].tolist(),
            }
        value = {
            "schema": SCHEMA, "geometry_sha256": self.env.geometry.fingerprint,
            "source": "Actual compiled live MuJoCo model; read-only export",
            "coordinates": "MuJoCo right-handed Z-up metres; renderer performs named SI conversion",
            "anatomically_registered_to_emil": False, "length_scale_to_cm": 100.,
            "pose_evaluation": "mj_forward on a private copied state; live simulation state untouched",
            "meshes": meshes,
            "geoms": [{"id": i, "name": model.geom(i).name, "role": self.roles[i],
                       "body": model.body(int(model.geom_bodyid[i])).name,
                       "type": int(model.geom_type[i]), "mesh_id": int(model.geom_dataid[i]),
                       "size_m": model.geom_size[i].tolist()} for i in self.geoms],
            "body_masses_kg": {model.body(i).name: float(model.body_mass[i]) for i in range(1, model.nbody)},
            "muscle_tendons": [{"name": name, "tendon_id": int(index)}
                               for name, index in zip(self.env.muscle_names, self.env.geometry.tendon_ids)],
            "reference": self.snapshot(include_tendons=False),
        }
        path = Path(path)
        path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        return {"schema": SCHEMA, "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "meshes": len(meshes), "geoms": len(self.geoms)}

    def snapshot(self, include_tendons=True):
        env = self.env
        model, data = env.model, self.data
        mujoco.mj_copyData(data, model, env.data)
        mujoco.mj_forward(model, data)
        def pose(position, matrix):
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, matrix.reshape(-1))
            return {"position_m": position.tolist(), "quaternion_wxyz": quaternion.tolist()}
        result = {
            "angle_rad": float(data.qpos[env.qpos_index]),
            "elbow_position_m": data.xanchor[env.geometry.elbow_id].tolist(),
            "hinge_axis": data.xaxis[env.geometry.elbow_id].tolist(),
            "shoulder_position_m": data.xpos[model.body("humerus_r").id].tolist(),
            "wrist_position_m": data.xpos[model.body("lunate_r").id].tolist(),
            "geoms": [{"id": i, **pose(data.geom_xpos[i], data.geom_xmat[i])} for i in self.geoms],
            "mass_centers": [{"body": name, "mass_kg": float(model.body_mass[model.body(name).id]),
                              "position_m": data.xipos[model.body(name).id].tolist()}
                             for name in ("humerus_r", "ulna_r", "radius_r", "lunate_r", "payload")],
        }
        if include_tendons:
            mujoco.mjv_updateScene(model, data, self.option, None, self.camera,
                                  mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            result["tendon_geoms"] = [
                {"tendon_id": int(geom.objid), "type": int(geom.type), "size_m": geom.size.tolist(),
                 **pose(geom.pos, geom.mat)}
                for geom in self.scene.geoms[:self.scene.ngeom]
                if geom.objtype == mujoco.mjtObj.mjOBJ_TENDON
            ]
        return result
