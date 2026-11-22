"""Native Chaos Flesh graphs for Emil; no custom surface deformation."""

import json
import time
import unreal


class Graph:
    def __init__(self, root, name, edit=False):
        from prepare_emil import PROJECT
        self.root = root
        self.names_path = PROJECT / "data/epic/emil/graph-names.json"
        self.all_names = json.loads(self.names_path.read_text()) if self.names_path.exists() else {}
        self.names_key = root + "/DF_" + name
        self.saved_names = self.all_names.get(self.names_key, {})
        self.tools = unreal.AssetToolsHelpers.get_asset_tools()
        self.graph = unreal.load_asset(root + "/DF_" + name)
        self.fresh = self.graph is None
        self.edit = edit
        if self.fresh:
            self.graph = self.tools.create_asset("DF_" + name, root, unreal.Dataflow, unreal.DataflowAssetFactory())
        self.lib = unreal.DataflowEditorBlueprintLibrary
        self.nodes = {}

    def node(self, kind, name, **properties):
        node = self.nodes.get(name)
        if node is None:
            node = self.lib.add_dataflow_node(self.graph, kind, name, unreal.Vector2D()) if self.fresh or (self.edit and name not in self.saved_names) else unreal.Name(self.saved_names.get(name, name))
            self.nodes[name] = node
        if str(node) == "None":
            raise RuntimeError("Cannot create native node " + kind)
        for key, value in properties.items():
            if not self.lib.set_dataflow_node_property(self.graph, node, key, str(value)):
                raise RuntimeError(f"Cannot set {name}.{key}={value}")
        return node

    def wire(self, a, b, output="Collection", input="Collection"):
        if (self.fresh or self.edit) and not self.lib.connect_dataflow_nodes(self.graph, a, output, b, input):
            raise RuntimeError(f"Cannot connect {a}.{output} to {b}.{input}")

    def save(self, name, last):
        terminal = self.node("FFleshAssetTerminalDataflowNode", "FleshAssetTerminal")
        self.wire(last, terminal)
        flesh = unreal.load_asset(self.root + "/Flesh_" + name)
        if flesh is None:
            flesh = self.tools.create_asset("Flesh_" + name, self.root, unreal.FleshAsset, unreal.FleshAssetFactory())
        flesh.set_dataflow_asset(self.graph)
        flesh.set_dataflow_terminal(str(terminal))
        self.node("FFleshAssetTerminalDataflowNode", "FleshAssetTerminal", FleshAsset=flesh.get_path_name())
        if unreal.DataflowBlueprintLibrary.evaluate_dataflow(self.graph, flesh):
            raise RuntimeError("Native evaluation failed: " + name)
        for asset in (self.graph, flesh):
            if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
                raise RuntimeError("Cannot persist " + asset.get_path_name())
        self.all_names[self.names_key] = {**self.saved_names, **{name: str(node) for name, node in self.nodes.items()}}
        self.names_path.write_text(json.dumps(self.all_names, indent=2), encoding="utf-8")
        return flesh


def volumes(report, repair=False):
    from prepare_emil import PROJECT, ROOT, SOURCE
    from emil_audit import ensure_attachment_source
    ensure_attachment_source()
    surface = json.loads((PROJECT / "data/epic/emil/surfaces.json").read_text())
    records = surface["muscles"] + [{"id": "fat", "name": "Fat", "asset": ROOT + "/Source/SM_FatArm_v2"}]
    revision_path = PROJECT / "data/epic/emil/attachment-revision-v2.json"
    revised = json.loads(revision_path.read_text()) if revision_path.exists() else []
    if repair:
        records = [p for p in records if p["name"].startswith("Forearm_") or p["id"] in (59, 60, 62, 63, 64)]
    start = time.monotonic()
    report["volumes"] = []
    for part in records:
        name = part["name"]
        refine_tendon = part["id"] == 44
        if (repair and name in revised and (not refine_tendon or "Forearm_44_fine_tendon" in revised)) or (not repair and unreal.EditorAssetLibrary.does_asset_exist(ROOT + "/Volumes/Flesh_" + name)):
            continue
        graph = Graph(ROOT + "/Volumes", name, edit=repair)
        seed = graph.node("FSkeletalMeshToCollectionDataflowNode", "Skeleton",
                          SkeletalMesh=ROOT + "/SK_Bones", bImportTransformOnly="True")
        source = graph.node("FStaticMeshToCollectionDataflowNode_v2", "Surface", StaticMesh=part["asset"])
        tet = graph.node("FCreateTetrahedronDataflowNode", "Tetrahedra", Method="TetWild", MaxIterations=8 if refine_tendon else 5,
                         IdealEdgeLengthRel=.035 if refine_tendon else (.045 if name == "Biceps" else .07),
                         EpsRel=.001 if refine_tendon else .003, bCoarsen="False" if refine_tendon else "True")
        graph.wire(seed, tet)
        graph.wire(source, tet, input="SourceCollection")
        mat = graph.node("FSetFleshDefaultPropertiesNode", "Material", VertexStiffness=10000 if name == "Fat" else 100000,
                         Density=100 if name == "Fat" else 1000, VertexDamping=.05, VertexIncompressibility=.9)
        graph.wire(tet, mat)
        last = mat
        if name != "Fat":
            active = part["id"] in (59, 60, 62, 63, 64)
            if active or name.startswith("Forearm_"):
                attach = graph.node("FKinematicMuscleAttachmentsDataflowNode", "Ends",
                                    SkeletalMeshIn=ROOT + "/SK_AttachmentWeights")
                graph.wire(last, attach)
                last = attach
                if active:
                    fibers = graph.node("FComputeFiberFieldNode", "Fibers", bShowMuscleColor="False", MaxIterations=500)
                    activation = graph.node("FComputeMuscleActivationDataNode_v2", "Activation")
                for cap, low, high in (("Origin", part["max"][2] - .08 * (part["max"][2] - part["min"][2]), 1000),
                                       ("Insertion", -1000, part["min"][2] + .08 * (part["max"][2] - part["min"][2]))):
                    select = graph.node("FCollectionVertexSelectionByBoxDataflowNode", cap,
                        Box=f"(Min=(X=-1000,Y=-1000,Z={low}),Max=(X=1000,Y=1000,Z={high}))")
                    indices = graph.node("FSelectionToVertexListDataflowNode", cap + "Indices")
                    graph.wire(tet, select)
                    graph.wire(select, indices, "VertexSelection", "VertexSelection")
                    graph.wire(indices, attach, "VertexList", cap + "VertexIndicesIn")
                    if active:
                        graph.wire(indices, fibers, "VertexList", cap + "Indices")
                        graph.wire(indices, activation, "VertexList", cap + "IndicesIn")
            # Endpoint ownership is assigned first. The native bone binding
            # skips already kinematic nodes, so it cannot overwrite tendon ends.
            bone = graph.node("FSetFleshBonePositionTargetBindingDataflowNode_v2", "BoneBinding",
                              SkeletalMeshIn=SOURCE + "/Meshes/SKM_skeleton_upper_body", SearchRadius=.25 if active else .8,
                              SkeletalBindingMode="Dataflow_SkeletalBinding_Kinematic")
            if active or name.startswith("Forearm_"):
                lo, hi = part["min"][2], part["max"][2]
                middle = graph.node("FCollectionVertexSelectionByBoxDataflowNode", "BellyOnly",
                    Box=f"(Min=(X=-1000,Y=-1000,Z={lo + .08 * (hi - lo)}),Max=(X=1000,Y=1000,Z={hi - .08 * (hi - lo)}))")
                graph.wire(tet, middle)
                graph.wire(middle, bone, "VertexSelection", "VertexSelection")
            graph.wire(last, bone)
            last = bone
            if active:
                graph.wire(last, fibers)
                graph.wire(fibers, activation)
                params = graph.node("FSetMuscleActivationParameterNode", "Parameters", GlobalFiberLengthRatioAtMaxActivation=.65)
                graph.wire(activation, params)
                last = params
        flesh = graph.save(name, last)
        report["volumes"].append({"name": name, "asset": flesh.get_path_name()})
        if repair:
            if name not in revised:
                revised.append(name)
            if refine_tendon:
                revised.append("Forearm_44_fine_tendon")
            revision_path.write_text(json.dumps(revised))
        if time.monotonic() - start > 65:
            break
    report["remaining"] = [p["name"] for p in records if (p["name"] not in revised if repair else not unreal.EditorAssetLibrary.does_asset_exist(ROOT + "/Volumes/Flesh_" + p["name"]))]
    report["ok"] = True


def assemble(report, fiber_driver=None):
    from prepare_emil import PROJECT, ROOT
    if fiber_driver is None:
        fiber_driver = (PROJECT / "data/epic/emil/fiber-driver-active.json").exists()
    records = json.loads((PROJECT / "data/epic/emil/surfaces.json").read_text())["muscles"]
    composite_biceps = fiber_driver and unreal.EditorAssetLibrary.does_asset_exist(ROOT + "/Volumes/Flesh_BicepsComposite")
    graph = Graph(ROOT, "CoupledArm_biceps_composite_v1" if composite_biceps else ("CoupledArm_fiber_free_v1" if fiber_driver else "CoupledArm_v2"))
    last = None
    for part in records + [{"name": "Fat"}]:
        name = part["name"]
        path = ROOT + "/Volumes/Flesh_" + name
        if name == "Biceps" and composite_biceps:
            path = ROOT + "/Volumes/Flesh_BicepsComposite"
        if not unreal.EditorAssetLibrary.does_asset_exist(path):
            raise RuntimeError("Missing native volume " + path)
        source = graph.node("FGetFleshAssetDataflowNode", "Volume_" + name, FleshAsset=path)
        source_output = "Output"
        if fiber_driver and name == "Biceps" and not composite_biceps:
            lo, hi = part["min"][2], part["max"][2]
            middle = graph.node("FCollectionVertexSelectionByBoxDataflowNode", "BicepsBelly",
                Box=f"(Min=(X=-1000,Y=-1000,Z={lo + .08*(hi-lo)}),Max=(X=1000,Y=1000,Z={hi - .08*(hi-lo)}))")
            free = graph.node("FGeometryCollectionSetKinematicVertexSelectionNode", "FreeBicepsBelly", KinematicValue="SetNonKinematic")
            graph.wire(source, middle, output="Output")
            graph.wire(middle, free, "VertexSelection", "VertexSelection")
            graph.wire(source, free, output="Output")
            source, source_output = free, "Collection"
        if last is None:
            last = source
            last_output = source_output
        else:
            append = graph.node("FAppendTetrahedralCollectionDataflowNode_v2", "Append_" + name, bMergeTransform="True")
            graph.wire(last, append, output=last_output)
            graph.wire(source, append, output=source_output, input="CollectionToAppend")
            last = append
            last_output = "Collection"
    if fiber_driver:
        params = graph.node("FSetMuscleActivationParameterNode", "FiberRetarget",
            ParameterMethod="Custom", GlobalFiberLengthRatioAtMaxActivation=.65,
            ParameterArray='((MuscleName="'+("SM_Biceps_Belly_Tet0" if composite_biceps else "SM_Muscle_059_Tet0")+'",FiberLengthRatioAtMaxActivation=0.5,ContractionVolumeScale=1,InflationVolumeScale=1))')
        graph.wire(last, params)
        last = params
    fascia = graph.node("FSetVertexTrianglePositionTargetBindingDataflowNode", "FasciaAndFatCoupling",
                        PositionTargetStiffness=10, SearchRadius=.65, bAllowSliding="True")
    graph.wire(last, fascia)
    last = fascia
    # Stabilize the anatomical shoulder cut. The wrist follows through the
    # muscles and springs; no skin surface is imposed as a moving kinematic cage.
    select = graph.node("FCollectionVertexSelectionByBoxDataflowNode", "ShoulderCut",
                        Box="(Min=(X=-100,Y=-100,Z=-100),Max=(X=10.5,Y=100,Z=200))")
    indices = graph.node("FSelectionToVertexListDataflowNode", "ShoulderCutIndices")
    fixed = graph.node("FSetVerticesKinematicDataflowNode", "FixedShoulderCut")
    graph.wire(last, select)
    graph.wire(select, indices, "VertexSelection", "VertexSelection")
    graph.wire(indices, fixed, "VertexList", "VertexIndicesIn")
    graph.wire(last, fixed)
    mapping = ((("FleshBicepsFiberDrive" if fiber_driver else "EmilBiceps"), "SM_Biceps_Belly_Tet0" if composite_biceps else "SM_Muscle_059_Tet0"), ("EmilBrachialis", "SM_Muscle_060_Tet0"),
               ("EmilTricepsLong", "SM_Muscle_063_Tet0"), ("EmilTricepsLateral", "SM_Muscle_062_Tet0"),
               ("EmilTricepsMedial", "SM_Muscle_064_Tet0"))
    curves = graph.node("FReadSkeletalMeshCurvesDataflowNode", "MuJoCoActivations", SkeletalMesh=ROOT + "/SK_Bones",
                        CurveMuscleNameArray="(" + ",".join(f'(CurveName="{c}",MuscleName="{m}")' for c, m in mapping) + ")")
    graph.wire(fixed, curves)
    last = curves
    for name in ("SK_Muscles", "SK_Fat_v2", "SK_Skin"):
        binding = graph.node("FGenerateSurfaceBindings", "Bind_" + name, SkeletalMeshIn=ROOT + "/" + name,
                             SurfaceProjectionSearchRadius=3.)
        graph.wire(last, binding)
        last = binding
    flesh = graph.save("CoupledArm", last)
    report.update(ok=True, flesh=flesh.get_path_name(), muscle_count=len(records),
                  render_deformer="/ChaosFlesh/Deformers/DG_FleshDeformer", physics_feedback=False)
