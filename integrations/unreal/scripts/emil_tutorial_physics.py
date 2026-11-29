"""Native MuJoCo model under translucent Emil; rigid 1:1 diagnostic alignment."""

import hashlib
import json
from pathlib import Path

import unreal

from emil_physics_boundary import PhysicsBoundary, reflected_cm


ROOT = "/Game/Generated/EmilTutorialRight/PhysicsV1"


def prepare():
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world():
        raise RuntimeError("Prepare physical-view materials in an idle editor")
    settings = {"Ghost": ((.10, .28, .38), .07, False),
                "Bone": ((.1, .85, 1.), None, False),
                "Contact": ((1., .45, .06), None, True),
                "Payload": ((.3, .55, 1.), None, False)}
    result = {}
    for role, (color, opacity, wireframe) in settings.items():
        path = ROOT + "/M_" + role
        material = unreal.load_asset(path)
        if material is None:
            material = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
                "M_" + role, ROOT, unreal.Material, unreal.MaterialFactoryNew())
            material.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
            material.set_editor_property("two_sided", True)
            material.set_editor_property("wireframe", wireframe)
            if opacity is not None:
                material.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
            constant = unreal.MaterialEditingLibrary.create_material_expression(material, unreal.MaterialExpressionConstant3Vector)
            constant.set_editor_property("constant", unreal.LinearColor(*color, 1.))
            unreal.MaterialEditingLibrary.connect_material_property(constant, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
            if opacity is not None:
                alpha = unreal.MaterialEditingLibrary.create_material_expression(material, unreal.MaterialExpressionConstant)
                alpha.set_editor_property("r", opacity)
                unreal.MaterialEditingLibrary.connect_material_property(alpha, "", unreal.MaterialProperty.MP_OPACITY)
            if role == "Ghost":
                for usage in (unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH, unreal.MaterialUsage.MATUSAGE_MESH_DEFORMER):
                    unreal.MaterialEditingLibrary.set_material_usage(material, usage)
            unreal.MaterialEditingLibrary.recompile_material(material)
            if not unreal.EditorAssetLibrary.save_loaded_asset(material, only_if_is_dirty=False):
                raise RuntimeError("Cannot persist physical-view material " + role)
        result[role] = material.get_path_name()
    return result


class PhysicsOverlay:
    def __init__(self, world, actor, rig, output):
        self.world, self.actor, self.rig = world, actor, rig
        self.output = Path(output).resolve()
        self.components, self.geometry, self.boundary = {}, None, None
        self.visible = False
        self.materials = {role: unreal.load_asset(ROOT + "/M_" + role) for role in ("Ghost", "Bone", "Contact", "Payload")}
        if any(value is None for value in self.materials.values()):
            raise RuntimeError("Prepare the mode4 materials before opening the viewer")
        self.report = {"ready": False, "visible": False, "physics_feedback": False,
                       "registration": "Elbow origin and bending plane; rigid1:1 SI scale, different anatomical subjects"}

    def initialize(self, envelope):
        record = envelope["contract"]["physics_debug"]
        path = Path(record["path"]).resolve()
        if not path.is_relative_to(self.output) or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise RuntimeError("Physical geometry must be the verified export from this live child")
        self.geometry = json.loads(path.read_text(encoding="utf-8"))
        if (self.geometry["schema"] != "myo.emil_physics_geometry.v1"
                or self.geometry["geometry_sha256"] != envelope["packet"]["geometry_sha256"]):
            raise RuntimeError("Physical-view geometry does not match live MuJoCo")
        self.boundary = PhysicsBoundary(self.geometry["reference"], self.rig["reference"])
        for item in self.geometry["geoms"]:
            if item["type"] == 7:
                component = self.actor.call_method("AddComponentByClass", (unreal.ProceduralMeshComponent, False, unreal.Transform(), False))
                component.set_mobility(unreal.ComponentMobility.MOVABLE)
                mesh = self.geometry["meshes"][str(item["mesh_id"])]
                vertices = [unreal.Vector(*reflected_cm(p)) for p in mesh["vertices_m"]]
                indices = [v for tri in mesh["triangles"] for v in (tri[0], tri[2], tri[1])]
                component.create_mesh_section_linear_color(0, vertices, indices, [], [], [], [], [], [], [], False, False)
            elif item["type"] == 2:
                component = self.actor.call_method("AddComponentByClass", (unreal.StaticMeshComponent, False, unreal.Transform(), False))
                component.set_mobility(unreal.ComponentMobility.MOVABLE)
                component.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Sphere"))
                radius = item["size_m"][0] * 100.
                component.set_world_scale3d(unreal.Vector(radius / 50., radius / 50., radius / 50.))
            else:
                raise RuntimeError("Unsupported physical-view shape: " + str(item))
            component.component_tags = [unreal.Name("MyoPhysics" + item["name"])]
            component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
            component.set_material(0, self.materials[item["role"].title()])
            component.set_visibility(self.visible)
            self.components[item["id"]] = (component, item)
        self.report.update(ready=True, source_geometry=record, components=len(self.components),
                           body_masses_kg=self.geometry["body_masses_kg"])

    def set_visible(self, visible):
        self.visible = bool(visible)
        for component, _ in self.components.values(): component.set_visibility(self.visible)
        self.report["visible"] = self.visible

    def apply(self, envelope):
        if self.geometry is None: self.initialize(envelope)
        scene = envelope["physics_scene"]
        maximum = 0.
        for item in scene["geoms"]:
            component, definition = self.components[item["id"]]
            position = self.boundary.position(item["position_m"])
            rotation = unreal.Quat(*self.boundary.orientation(item["quaternion_wxyz"]))
            component.set_world_location_and_rotation(unreal.Vector(*position), rotation.rotator(), False, False)
            component.set_visibility(self.visible and (definition["role"] != "payload" or envelope["packet"]["payload_mass_kg"] > 0))
            maximum = max(maximum, component.get_world_location().distance(unreal.Vector(*position)))
        if self.visible:
            for item in scene["tendon_geoms"]:
                if item["type"] != 3: continue  # Native MuJoCo tendon rendering uses capsules, including wrapped arcs.
                center = unreal.Vector(*self.boundary.position(item["position_m"]))
                rotation = unreal.Quat(*self.boundary.orientation(item["quaternion_wxyz"]))
                unreal.SystemLibrary.draw_debug_capsule(self.world, center,
                    (item["size_m"][2] + item["size_m"][0]) * 100., item["size_m"][0] * 100.,
                    rotation.rotator(), unreal.LinearColor(1., .12, .16, 1.), 0., .25)
            for item in scene["mass_centers"]:
                if item["mass_kg"] > 0:
                    unreal.SystemLibrary.draw_debug_sphere(self.world,
                        unreal.Vector(*self.boundary.position(item["position_m"])), .35, 8,
                        unreal.LinearColor(1., 1., .05, 1.), 0., .4)
        self.report.update(input_sequence=envelope["packet"]["sequence"],
                           payload_mass_kg=envelope["packet"]["payload_mass_kg"],
                           component_location_max_error_cm=maximum,
                           tendon_capsules=len(scene["tendon_geoms"]),
                           elbow_position_cm=self.boundary.position(scene["elbow_position_m"]))
        self.report["body_masses_kg"]["payload"] = envelope["packet"]["payload_mass_kg"]
        self.report["mass_centers"] = scene["mass_centers"]

    def close(self):
        for component, _ in self.components.values(): component.destroy_component(self.actor)
        self.components.clear()


if "REQUEST" in globals():
    RESULT = prepare()
