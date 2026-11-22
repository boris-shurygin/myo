"""Rigid attachment ownership source and native-boundary inspection scene."""

import json
import unreal


def ensure_attachment_source():
    from prepare_emil import ROOT, copy_dynamic
    path = ROOT + "/SK_AttachmentWeights"
    if not unreal.EditorAssetLibrary.does_asset_exist(path):
        source = unreal.load_asset(ROOT + "/SK_Muscles")
        mesh = copy_dynamic(source)
        mesh.compact_mesh()
        for i in range(mesh.get_vertex_count()):
            _, weight, valid = unreal.GeometryScript_BoneWeights.get_largest_vertex_bone_weight(mesh, i)
            if not valid:
                raise RuntimeError("Missing source attachment owner")
            unreal.GeometryScript_BoneWeights.set_vertex_bone_weights(mesh, i,
                [unreal.GeometryScriptBoneWeight(bone_index=weight.bone_index, weight=1.)])
        asset, outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            mesh, source.skeleton, path, unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                enable_recompute_normals=True, materials={"Surface": source.materials[0].material_interface},
                use_mesh_bone_proportions=True))
        if asset is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create rigid endpoint ownership source")
        unreal.EditorAssetLibrary.save_loaded_asset(asset)


def attachment_source(report):
    ensure_attachment_source()
    from emil_flesh import volumes
    volumes(report, repair=True)


def fiber_driver(report):
    from prepare_emil import PROJECT, ROOT
    import sys
    sys.path.insert(0, str(PROJECT / "src"))
    from myo.emil_tissue import BICEPS_FIBER_CURVE, biceps_fiber_drive
    calibration = json.loads((PROJECT / "data/epic/emil/fiber-calibration.json").read_text())
    motion = json.loads((PROJECT / "data/epic/emil/motion.json").read_text())
    for name, count in (("A_ElbowAngles", 161), ("A_MuJoCoExercise_v2", len(motion["frames"]))):
        animation = unreal.load_asset(ROOT + "/" + name)
        controller = animation.get_editor_property("controller")
        controller.open_bracket("Separate physical activation from visual fiber strain", False)
        identifier = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
            unreal.AnimationCurveIdentifier(), BICEPS_FIBER_CURVE, unreal.RawCurveTrackTypes.RCT_FLOAT)
        controller.add_curve(identifier, 0, False)
        values = [0.] * count if name == "A_ElbowAngles" else [biceps_fiber_drive(p, calibration)["value"] for p in motion["frames"]]
        if not controller.set_curve_keys(identifier, [unreal.RichCurveKey(time=i*.02, value=v,
            interp_mode=unreal.RichCurveInterpMode.RCIM_LINEAR) for i, v in enumerate(values)], False):
            raise RuntimeError("Cannot save fiber strain curve")
        controller.close_bracket(False)
        unreal.EditorAssetLibrary.save_loaded_asset(animation, only_if_is_dirty=False)
    from emil_flesh import assemble
    assemble(report, fiber_driver=True)
    (PROJECT / "data/epic/emil/fiber-driver-active.json").write_text(json.dumps(calibration, indent=2))
    report["physical_activation_preserved"] = True


def quality(report):
    from prepare_emil import ROOT
    report["levels"] = []
    for level in ("L_EmilArm", "L_EmilAudit", "L_EmilCache"):
        if not unreal.EditorAssetLibrary.does_asset_exist(ROOT + "/" + level):
            continue
        world = unreal.EditorLoadingAndSavingUtils.load_map(ROOT + "/" + level)
        solver = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
        timing = solver.get_editor_property("solver_timing")
        timing.set_editor_property("num_sub_steps", 4)
        timing.set_editor_property("num_solver_iterations", 25)
        solver.set_editor_property("solver_timing", timing)
        constraints = solver.get_editor_property("solver_constraints")
        gs = constraints.get_editor_property("gauss_seidel_constraints")
        gs.set_editor_property("omega_sor", 1.3)
        constraints.set_editor_property("gauss_seidel_constraints", gs)
        solver.set_editor_property("solver_constraints", constraints)
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT + "/" + level):
            raise RuntimeError("Cannot persist solver quality")
        report["levels"].append(level)
    report.update(ok=True, substeps=4, iterations=25, omega_sor=1.3)


def prepare(report):
    from prepare_emil import PROJECT, ROOT, SOURCE, copy_dynamic
    records = json.loads((PROJECT / "data/epic/emil/surfaces.json").read_text())["muscles"]
    source = copy_dynamic(unreal.load_asset(SOURCE + "/Meshes/SKM_Emil_upperBodyMuscles"))
    _, parts = source.split_mesh_by_components(unreal.DynamicMeshPool())
    _, info = unreal.GeometryScript_BoneWeights.get_all_bones_info(source)
    names = {b.index: str(b.name) for b in info}
    attachment = unreal.load_asset(ROOT + "/SK_AttachmentWeights")
    if attachment:
        mesh = copy_dynamic(attachment)
        mesh.compact_mesh()
        _, info = unreal.GeometryScript_BoneWeights.get_all_bones_info(mesh)
        attachment_names = {b.index: str(b.name) for b in info}
        _, positions, _ = mesh.get_all_vertex_positions(False)
        cloud = []
        for i, p in enumerate(positions.convert_vector_list_to_array()):
            _, owner, valid = unreal.GeometryScript_BoneWeights.get_largest_vertex_bone_weight(mesh, i)
            if not valid or abs(owner.weight - 1.) > 1e-5:
                raise RuntimeError("Attachment source must have one rigid bone owner")
            cloud.append({"point": [p.x, p.y, p.z], "owner": attachment_names[owner.bone_index]})
        report["attachment_owners"] = cloud
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(unreal.load_asset(ROOT + "/SK_Bones"))
    report["bones"] = [{"name": str(n), "transform": str(modifier.get_bone_transform(n, True))}
                       for n in modifier.get_all_bone_names()]
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    unreal.EditorLoadingAndSavingUtils.load_map(ROOT + "/L_EmilArm")
    report["parts"] = []
    for record in records + [{"name": "Fat"}]:
        actor = actors.spawn_actor_from_class(unreal.FleshActor, unreal.Vector())
        component = actor.get_editor_property("flesh_component")
        path = ROOT + "/Volumes/Flesh_" + record["name"]
        if record["name"] == "Biceps" and unreal.EditorAssetLibrary.does_asset_exist(ROOT + "/Volumes/Flesh_BicepsComposite"):
            path = ROOT + "/Volumes/Flesh_BicepsComposite"
        component.set_rest_collection(unreal.load_asset(path))
        boundary = component.get_editor_property("mesh")
        section = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(boundary, 0)
        item = {"name": record["name"], "rest_boundary": [[p.x, p.y, p.z] for p in section[0]],
                "min": record.get("min"), "max": record.get("max")}
        actor.set_editor_property("tags", [unreal.Name("EmilRest_" + record["name"])])
        if "id" in record:
            mesh = parts[record["id"]]
            _, positions, _ = mesh.get_all_vertex_positions(False)
            positions = positions.convert_vector_list_to_array()
            item["caps"] = {}
            for cap, sign in (("origin", 1), ("insertion", -1)):
                bound = record["max"][2] - .08 * (record["max"][2] - record["min"][2]) if sign > 0 else record["min"][2] + .08 * (record["max"][2] - record["min"][2])
                vertices = []
                for i, p in enumerate(positions):
                    if sign * (p.z - bound) < 0:
                        continue
                    _, weights, valid = unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(mesh, i)
                    vertices.append({"point": [p.x, p.y, p.z], "weights": {names[w.bone_index]: w.weight for w in weights}})
                item["caps"][cap] = vertices
        report["parts"].append(item)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT + "/L_EmilAudit"):
        raise RuntimeError("Cannot save native audit map")
    report["ok"] = True
