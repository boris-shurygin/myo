"""Native MuJoCo model under translucent Emil; rigid 1:1 diagnostic alignment."""

import hashlib
import json
import math
from pathlib import Path

import unreal

from emil_physics_boundary import PhysicsBoundary, reflected_cm, unit, sub, dot


ROOT = "/Game/Generated/EmilTutorialRight/PhysicsV1"


def prepare(root=ROOT, *, ghost_opacity=.07, ghost_color=(.10,.28,.38)):
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world():
        raise RuntimeError("Prepare physical-view materials in an idle editor")
    settings = {"Ghost": (ghost_color, ghost_opacity, False),
                "Bone": ((.1, .85, 1.), None, False),
                "Contact": ((1., .45, .06), None, True),
                "Payload": ((.3, .55, 1.), None, False)}
    result = {}
    for role, (color, opacity, wireframe) in settings.items():
        path = root + "/M_" + role
        material = unreal.load_asset(path)
        if material is None:
            material = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
                "M_" + role, root, unreal.Material, unreal.MaterialFactoryNew())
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
    def __init__(self, world, actor, rig, output, *, root=ROOT, activation_colors=False,
                 show_contacts=True, show_mass_centers=True, render_paths=False, show_payload=True,render_axes=False):
        self.world, self.actor, self.rig = world, actor, rig
        self.output = Path(output).resolve()
        self.components, self.geometry, self.boundary = {}, None, None
        self.visible = False
        self.activation_colors = activation_colors
        self.show_contacts,self.show_mass_centers = show_contacts,show_mass_centers
        self.render_paths,self.show_payload = render_paths,show_payload
        self.paths=[]
        self.axes=[];self.render_axes=render_axes
        self.path_material=unreal.load_asset(root+'/M_Activation') if render_paths or render_axes else None
        if (render_paths or render_axes) and self.path_material is None:raise RuntimeError('Prepare the activation path material')
        self.materials = {role: unreal.load_asset(root + "/M_" + role) for role in ("Ghost", "Bone", "Contact", "Payload")}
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
        if self.render_axes:
            reference={r['name']:r['global_position_cm'] for r in self.rig['reference']}
            upper=sub(reference['ulna_r'],reference['humerus_r']);lower=sub(reference['hand_r'],reference['ulna_r'])
            self.emil_axis=unit([upper[1]*lower[2]-upper[2]*lower[1],upper[2]*lower[0]-upper[0]*lower[2],upper[0]*lower[1]-upper[1]*lower[0]])
            for label,color in (('MuJoCo',unreal.LinearColor(.1,.85,1.,1.)),('Emil',unreal.LinearColor(1.,.75,.1,1.))):
                line=self.actor.call_method('AddComponentByClass',(unreal.StaticMeshComponent,False,unreal.Transform(),False))
                line.set_static_mesh(unreal.load_asset('/Engine/BasicShapes/Cylinder'))
                line.set_mobility(unreal.ComponentMobility.MOVABLE)
                line.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
                line.set_world_scale3d(unreal.Vector(.0024,.0024,.04))
                material=line.create_dynamic_material_instance(0,self.path_material)
                material.set_vector_parameter_value('ActivationColor',color)
                line.set_visibility(self.visible)
                self.axes.append((line,label))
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
        for component,_ in self.paths:component.set_visibility(self.visible)
        for component,_ in self.axes:component.set_visibility(self.visible)
        self.report["visible"] = self.visible

    def apply(self, envelope):
        if self.geometry is None: self.initialize(envelope)
        scene = envelope["physics_scene"]
        if self.render_axes:
            physical=self.boundary.axis(scene['hinge_axis'])
            centre=unreal.Vector(*self.boundary.position(scene['elbow_position_m']))
            # Two colored halves share the registered elbow centre. Align the
            # unoriented lines for display; report the original signed cosine.
            cosine=dot(physical,self.emil_axis)
            visual=[v*(1. if cosine>=0 else -1.) for v in self.emil_axis]
            for (line,label),axis,side in zip(self.axes,(physical,visual),(-1.,1.)):
                direction=unreal.Vector(*axis)
                line.set_world_location_and_rotation(centre+direction*(side*2.),unreal.MathLibrary.make_rot_from_z(direction),False,False)
                line.set_visibility(self.visible)
            self.report['hinge_axes']={'physical_axis':physical,'emil_axis':self.emil_axis,
                'signed_cosine':cosine,'line_angle_error_deg':math.degrees(math.acos(min(1.,abs(cosine)))),
                'display':'Cyan physical half / gold Emil half; rigid registration, not anatomical validation'}
        maximum = 0.
        for item in scene["geoms"]:
            component, definition = self.components[item["id"]]
            position = self.boundary.position(item["position_m"])
            rotation = unreal.Quat(*self.boundary.orientation(item["quaternion_wxyz"]))
            component.set_world_location_and_rotation(unreal.Vector(*position), rotation.rotator(), False, False)
            component.set_visibility(self.visible and (definition["role"] != "contact" or self.show_contacts)
                and (definition["role"] != "payload" or self.show_payload and envelope["packet"]["payload_mass_kg"] > 0))
            maximum = max(maximum, component.get_world_location().distance(unreal.Vector(*position)))
        if self.visible:
            activations = {row["name"]:row["activation"] for row in envelope["packet"]["muscles"]}
            tendon_names = {row["tendon_id"]:row["name"] for row in self.geometry.get("muscle_tendons",[])}
            if self.activation_colors and not tendon_names:
                raise RuntimeError("Activation colors require an explicit physical tendon/name map")
            path_count=0
            for item in scene["tendon_geoms"]:
                if item["type"] != 3: continue  # Native MuJoCo tendon rendering uses capsules, including wrapped arcs.
                center = unreal.Vector(*self.boundary.position(item["position_m"]))
                rotation = unreal.Quat(*self.boundary.orientation(item["quaternion_wxyz"]))
                activation = activations[tendon_names[item["tendon_id"]]] if self.activation_colors else None
                color = (unreal.LinearColor(.15+.85*activation,.55*(1.-activation),1.-.9*activation,1.)
                         if activation is not None else unreal.LinearColor(1.,.12,.16,1.))
                if self.render_paths:
                    if path_count==len(self.paths):
                        line=self.actor.call_method('AddComponentByClass',(unreal.StaticMeshComponent,False,unreal.Transform(),False))
                        line.set_mobility(unreal.ComponentMobility.MOVABLE)
                        line.set_static_mesh(unreal.load_asset('/Engine/BasicShapes/Cylinder'))
                        line.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
                        dynamic=line.create_dynamic_material_instance(0,self.path_material)
                        self.paths.append((line,dynamic))
                    line,dynamic=self.paths[path_count]
                    line.set_world_location_and_rotation(center,rotation.rotator(),False,False)
                    radius=max(.2,item['size_m'][0]*100.)/50.
                    line.set_world_scale3d(unreal.Vector(radius,radius,max(.0001,item['size_m'][2]*2.)))
                    dynamic.set_vector_parameter_value('ActivationColor',color)
                    line.set_visibility(True)
                    path_count+=1
                else:
                    unreal.SystemLibrary.draw_debug_capsule(self.world, center,
                        (item["size_m"][2] + item["size_m"][0]) * 100., item["size_m"][0] * 100.,
                        rotation.rotator(), color, 0., .5 if self.activation_colors else .25)
            for line,_ in self.paths[path_count:]:line.set_visibility(False)
            for item in scene["mass_centers"]:
                if self.show_mass_centers and item["mass_kg"] > 0:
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
        for component,_ in self.axes:component.destroy_component(self.actor)
        self.axes.clear()
        for component,_ in self.paths:component.destroy_component(self.actor)
        self.paths.clear()
        for component, _ in self.components.values(): component.destroy_component(self.actor)
        self.components.clear()


if "REQUEST" in globals():
    RESULT = prepare()
