"""Native active belly with passive proximal/distal tendon regions."""

import json
import math

import unreal

from emil_flesh import Graph


def solver_frame(report):
    """Keep native fiber directions and solver particles in one anatomy frame."""
    from prepare_emil import PROJECT, ROOT
    presentation = json.loads((PROJECT / "data/epic/emil/motion.json").read_text())["presentation"]
    view = unreal.Transform(location=unreal.Vector(*presentation["translation_cm"]),
                            rotation=unreal.Quat(*presentation["rotation_xyzw"]).rotator())
    report["levels"] = []
    for level in ("L_EmilArm", "L_EmilAudit", "L_EmilCache", "L_EmilFiber"):
        world = unreal.EditorLoadingAndSavingUtils.load_map(ROOT+"/"+level)
        arm = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.FleshActor)
                   if a.get_class().get_name().startswith("BP_EmilArm"))
        arm.set_actor_transform(unreal.Transform(), False, True)
        arm.set_editor_property("tags", list(arm.tags)+[unreal.Name("EmilAnatomyFrame")]
                               if "EmilAnatomyFrame" not in map(str, arm.tags) else arm.tags)
        for light in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DirectionalLight):
            if "EmilAnatomyFrame" not in map(str, light.tags):
                light.set_actor_rotation(unreal.MathLibrary.inverse_transform_rotation(view, light.get_actor_rotation()), False)
                light.set_editor_property("tags", list(light.tags)+[unreal.Name("EmilAnatomyFrame")])
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT+"/"+level):
            raise RuntimeError("Cannot save native solver frame")
        report["levels"].append(level)
    report.update(ok=True, solver_space="identity anatomy/world frame", presentation="inverse transform on camera/lights")


def specimen(report):
    """Unattached native belly: separate material response from attachment strain."""
    from prepare_emil import ROOT
    graph = Graph(ROOT, "BicepsFiberSpecimen")
    source = graph.node("FGetFleshAssetDataflowNode", "Belly", FleshAsset=ROOT+"/Volumes/Flesh_Biceps_Belly")
    params = graph.node("FSetMuscleActivationParameterNode", "Parameters", GlobalFiberLengthRatioAtMaxActivation=.5)
    graph.wire(source, params, output="Output")
    curves = graph.node("FReadSkeletalMeshCurvesDataflowNode", "FiberStrain", SkeletalMesh=ROOT+"/SK_Bones",
                        CurveMuscleNameArray='((CurveName="FleshBicepsFiberDrive",MuscleName="SM_Biceps_Belly_Tet0"))')
    graph.wire(params, curves)
    asset = graph.save("BicepsFiberSpecimen", curves)
    world = unreal.EditorLoadingAndSavingUtils.load_map(ROOT+"/L_EmilArm")
    arm = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.FleshActor)[0]
    arm.get_editor_property("flesh_component").set_rest_collection(asset)
    solver = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
    timing = solver.get_editor_property("solver_timing")
    timing.set_editor_property("num_sub_steps", 2)
    timing.set_editor_property("num_solver_iterations", 25)
    solver.set_editor_property("solver_timing", timing)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    rest = actors.spawn_actor_from_class(unreal.FleshActor, unreal.Vector())
    rest.get_editor_property("flesh_component").set_rest_collection(asset)
    rest.set_editor_property("tags", [unreal.Name("EmilRest_Biceps")])
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT+"/L_EmilFiber"):
        raise RuntimeError("Cannot save native fiber specimen")
    report.update(ok=True, level=ROOT+"/L_EmilFiber")


def prepare(report):
    from prepare_emil import PROJECT, ROOT, copy_dynamic
    records = json.loads((PROJECT / "data/epic/emil/surfaces.json").read_text())["muscles"]
    original = next(p for p in records if p["name"] == "Biceps")
    bones = {b["name"]: b for b in json.loads((PROJECT / "data/epic/emil/geometry.json").read_text())["bones"]}
    origin = unreal.Vector(*bones["humerus_l"]["position_cm"])
    axis = unreal.Vector(*bones["ulna_l"]["position_cm"]) - origin
    axis /= axis.length()
    source = unreal.load_asset(original["asset"])
    mesh = copy_dynamic(source)
    _, points, _ = mesh.get_all_vertex_positions(True)
    points = list(points.convert_vector_list_to_array())
    def projection(p):
        d = p-origin
        return d.x*axis.x + d.y*axis.y + d.z*axis.z
    s_min, s_max = min(map(projection, points)), max(map(projection, points))
    upper, lower = s_min + .16*(s_max-s_min), s_min + .78*(s_max-s_min)
    rotation = unreal.MathLibrary.make_rot_from_z(axis)
    report["parts"] = []
    def plane_cut(target, coordinate, normal):
        plane = unreal.Transform(location=origin+axis*coordinate, rotation=unreal.MathLibrary.make_rot_from_z(normal))
        target.apply_mesh_plane_cut(plane, unreal.GeometryScriptMeshPlaneCutOptions(fill_holes=True, fill_spans=True))
    for name, begin, end in (("Proximal", s_min, upper), ("Belly", upper, lower), ("Distal", lower, s_max)):
        path = ROOT + "/Source/SM_Biceps_" + name
        part_mesh = unreal.load_asset(path)
        if part_mesh is None:
            part = copy_dynamic(source)
            if begin > s_min:
                plane_cut(part, begin, axis * -1.)
            if end < s_max:
                plane_cut(part, end, axis)
            part.compact_mesh()
            part_mesh, outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
                part, path, unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
            if part_mesh is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
                raise RuntimeError("Cannot create native biceps region " + name)
            unreal.EditorAssetLibrary.save_loaded_asset(part_mesh)
        graph = Graph(ROOT + "/Volumes", "Biceps_" + name)
        seed = graph.node("FSkeletalMeshToCollectionDataflowNode", "Skeleton", SkeletalMesh=ROOT+"/SK_Bones", bImportTransformOnly="True")
        surface = graph.node("FStaticMeshToCollectionDataflowNode_v2", "Surface", StaticMesh=path)
        tet = graph.node("FCreateTetrahedronDataflowNode", "Tetrahedra", Method="TetWild", MaxIterations=8,
                         IdealEdgeLengthRel=.045 if name == "Belly" else .07, EpsRel=.001, bCoarsen="False")
        graph.wire(seed, tet)
        graph.wire(surface, tet, input="SourceCollection")
        material = graph.node("FSetFleshDefaultPropertiesNode", "Material", VertexStiffness=100000 if name == "Belly" else 10000000,
                              Density=1000, VertexDamping=.05, VertexIncompressibility=.9)
        graph.wire(tet, material)
        cap = .08 * (end-begin)
        selections = {}
        for label, lo, hi in (("Origin", -1000, begin+cap), ("Insertion", end-cap, 1000)):
            if name != "Belly":
                zlo, zhi = original["min"][2], original["max"][2]
                if (name == "Proximal" and label == "Origin"):
                    box = f"(Min=(X=-1000,Y=-1000,Z={zhi-.08*(zhi-zlo)}),Max=(X=1000,Y=1000,Z=1000))"
                elif name == "Distal" and label == "Insertion":
                    box = f"(Min=(X=-1000,Y=-1000,Z=-1000),Max=(X=1000,Y=1000,Z={zlo+.08*(zhi-zlo)}))"
                else:
                    box = "(Min=(X=-1000,Y=-1000,Z=-1000),Max=(X=-999,Y=-999,Z=-999))"
                select = graph.node("FCollectionVertexSelectionByBoxDataflowNode", label, Box=box)
            else:
                # Native selection subtracts Box.GetCenter BEFORE applying the
                # transform. Keep the box centered and put its world center in
                # BoxTransform; rotating an asymmetric half-space selects both caps.
                lo, hi = max(begin-.1, lo), min(end+.1, hi)
                center = origin + axis * ((lo+hi)/2)
                half = (hi-lo)/2
                frame = f"{center.x},{center.y},{center.z}|{rotation.pitch},{rotation.yaw},{rotation.roll}|1,1,1"
                select = graph.node("FCollectionVertexSelectionByBoxDataflowNode", label,
                    Box=f"(Min=(X=-100,Y=-100,Z={-half}),Max=(X=100,Y=100,Z={half}))", BoxTransform=frame)
            indices = graph.node("FSelectionToVertexListDataflowNode", label+"Indices")
            graph.wire(tet, select)
            graph.wire(select, indices, "VertexSelection", "VertexSelection")
            selections[label] = indices
        if name == "Belly":
            fibers = graph.node("FComputeFiberFieldNode", "Fibers", bShowMuscleColor="False", MaxIterations=500)
            active = graph.node("FComputeMuscleActivationDataNode_v2", "Activation")
            graph.wire(material, fibers)
            graph.wire(fibers, active)
            for label, indices in selections.items():
                graph.wire(indices, fibers, "VertexList", label+"Indices")
                graph.wire(indices, active, "VertexList", label+"IndicesIn")
            last = active
        else:
            ends = graph.node("FKinematicMuscleAttachmentsDataflowNode", "BoneEnd", SkeletalMeshIn=ROOT+"/SK_AttachmentWeights")
            graph.wire(material, ends)
            for label, indices in selections.items():
                graph.wire(indices, ends, "VertexList", label+"VertexIndicesIn")
            last = ends
        asset = graph.save("Biceps_"+name, last)
        report["parts"].append(asset.get_path_name())
    graph = Graph(ROOT+"/Volumes", "BicepsComposite")
    last = None
    for name in ("Proximal", "Belly", "Distal"):
        node = graph.node("FGetFleshAssetDataflowNode", name, FleshAsset=ROOT+"/Volumes/Flesh_Biceps_"+name)
        if last is None:
            last, output = node, "Output"
        else:
            append = graph.node("FAppendTetrahedralCollectionDataflowNode_v2", "Append_"+name, bMergeTransform="True")
            graph.wire(last, append, output=output)
            graph.wire(node, append, output="Output", input="CollectionToAppend")
            last, output = append, "Collection"
    stitch = graph.node("FSetVertexTrianglePositionTargetBindingDataflowNode", "TendonInterfaces",
                        PositionTargetStiffness=500000, SearchRadius=.2, bAllowSliding="False")
    graph.wire(last, stitch)
    asset = graph.save("BicepsComposite", stitch)
    report.update(ok=True, composite=asset.get_path_name(), active_region="Belly", passive_regions=["Proximal", "Distal"],
                  split_fractions=[.16, .78], note="Simplified visual tendon regions, not a calibrated anatomical tendon model")
    (PROJECT / "data/epic/emil/biceps-anatomy.json").write_text(json.dumps(report, indent=2))
    from emil_flesh import assemble
    assemble(report, fiber_driver=True)
