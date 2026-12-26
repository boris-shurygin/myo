"""Rebuild joint-frontier attachments without editing the anatomical mesh.

Co-located kinematic targets and zero-rest springs constrain all three axes.
Original real particles, tetrahedra, material parameters and retained pins are
checked against the frozen collection before any native solve is authorized.
"""

import importlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import unreal

from emil_flesh import Graph
from emil_tutorial_aligned import DATA, ROOT, BASE, write, protected_inputs, assert_protected
from emil_tutorial_interactive_assets import editor_only, file_record

sys.path.insert(0, str(DATA.parents[4]))
from scripts.analyze_emil_inversions import NativeCollection
import scripts.emil_attachment_plan as attachment_plan
attachment_plan = importlib.reload(attachment_plan)
attachment_frontier = attachment_plan.attachment_frontier
rest_elastic_diagonal = attachment_plan.rest_elastic_diagonal
hard_pin_sweep = attachment_plan.hard_pin_sweep
source_guided_frontier = attachment_plan.source_guided_frontier
same_bone_weights = attachment_plan.same_bone_weights

DIRECTORY = DATA / "attachments-v5" / "vector-frontier"
ASSETS = ROOT + "/AttachmentsV5/VectorFrontier"
LEVEL = ASSETS + "/L_NativeGeometryProbe"
VARIANT = "VectorFrontier"
ACTIVE_VARIANTS = ("PaintedBicepsActive", "PaintedBicepsSOR19", "PaintedBicepsBatch", "PaintedBicepsDeep")
CONTACT_VARIANTS = ("PaintedContact", "PaintedFatContact")


class Arrays:
    def __init__(self, graph):
        self.g, self.serial = graph, itertools.count()

    def join(self, a, b):
        node = self.g.node("FDataflowMakeArrayNode", "Join"+str(next(self.serial)))
        self.g.wire(a, node, "Array", "Elements[0]")
        self.g.wire(b, node, "Array", "Elements[1]")
        return node

    def one(self, node, pin):
        result = self.g.node("FDataflowConvertToArrayNode", "One"+str(next(self.serial)))
        self.g.wire(node, result, pin, "Element")
        return result

    def combine(self, nodes):
        while len(nodes) > 1:
            nodes = [self.join(nodes[i], nodes[i+1]) if i+1 < len(nodes) else nodes[i]
                     for i in range(0, len(nodes), 2)]
        return nodes[0]

    def repeated_bool(self, value, count):
        literal = self.g.node("FMakeLiteralBoolDataflowNode_v2", "Bool"+str(next(self.serial)), Bool=value)
        power, parts = self.one(literal, "Bool"), []
        while count:
            if count & 1:
                parts.append(power)
            count //= 2
            if count:
                power = self.join(power, power)
        return self.combine(parts)


def attribute(g, source, group, name):
    node = g.node("FGetCollectionAttributeDataTypedDataflowNode", "Read"+group+name,
                  GroupName="Dataflow_EStandardGroupNameEnum_Custom", CustomGroupName=group, AttrName=name)
    g.wire(source, node, "Output")
    return node


def setter(g, source, array, group, name, pin, source_pin="Collection"):
    node = g.node("FSetCollectionAttributeDataTypedDataflowNode", "Set"+group+name,
                  GroupName="Dataflow_EStandardGroupNameEnum_Custom", CustomGroupName=group, AttrName=name)
    g.wire(source, node, source_pin)
    g.wire(array, node, "Array", pin)
    return node


def prepare_vector():
    editor_only()
    if (DIRECTORY/"coupled.json").exists():
        info = json.loads((DIRECTORY/"coupled.json").read_text())
        asset = unreal.load_asset(info["flesh"])
        original = unreal.load_asset(info["source_flesh"])
        if file_record(asset) != info["flesh_record"] or file_record(original) != info["source_record"]:
            raise RuntimeError("The prepared native attachment checkpoint changed")
        old, current = (NativeCollection(file_record(a)["path"]) for a in (original, asset))
        diagonal = rest_elastic_diagonal(old.read("Vertices", "Vertex", 1, 3).astype(float),
            old.read("Tetrahedral", "Tetrahedron", 33, 4, "<i4"),
            old.read("Vertices", "Stiffness", 9).ravel(), old.read("Vertices", "Incompressibility", 9).ravel())
        old_k = old.read("PositionTargets", "Stiffness", 9).ravel()
        k = current.read("PositionTargets", "Stiffness", 9).ravel()
        order = [int(source) for _, source in sorted(info["target_to_source"].items(), key=lambda pair:int(pair[0]))]
        if not np.array_equal(k[:len(old_k)], old_k) or not np.allclose(k[len(old_k):], diagonal[order], rtol=2e-6):
            raise RuntimeError("The saved vector anchor stiffness is inconsistent")
        preflight = hard_pin_sweep(current, json.loads((DATA/"passive-bound/rig.json").read_text()))
        write(DIRECTORY, "hard-pin-preflight.json", preflight)
        if not preflight["passed"]:
            raise RuntimeError("The saved hard boundary prescribes inverted cells")
        return info
    source_info = json.loads((DATA/"passive-bound/coupled.json").read_text())
    if VARIANT == "SourceGuided":
        weights_info = json.loads((DATA/"attachments-v5/source-weight-prepare.json").read_text())
        source_info = dict(source_info, flesh=weights_info["flesh"])
    original = unreal.load_asset(source_info["flesh"])
    before = file_record(original)
    old = NativeCollection(before["path"])
    rest = old.read("Vertices", "Vertex", 1, 3)
    cells = old.read("Tetrahedral", "Tetrahedron", 33, 4, "<i4")
    fixed = old.read("Vertices", "KinematicWeight", 9).ravel() == 1
    bones = old.read("Vertices", "BoneIndices", 37, dtype="<i4", nested=True)
    if VARIANT == "SourceGuided":
        if before != weights_info["record"]:
            raise RuntimeError("The inspected source-weight transfer changed")
        selected, mixed, blended = source_guided_frontier(cells, fixed, bones,
            old.read("Vertices", "BoneWeights", 38, nested=True),
            json.loads((DATA/"passive-bound/rig.json").read_text())["reference"])
        if len(selected) != 841 or blended != 841 or len(mixed):
            raise RuntimeError("The inspected source-guided transition changed")
    else:
        if any(len(bones[i]) != 1 for i in np.flatnonzero(fixed)):
            raise RuntimeError("The inspected original pin map is no longer single-bone")
        ids = np.array([b[0] if k else -1 for b, k in zip(bones, fixed)])
        selected, mixed = attachment_frontier(cells, fixed, ids)
        if len(selected) != 238 or len(mixed) != 311:
            raise RuntimeError("The protected source frontier changed")
    diagonal = rest_elastic_diagonal(rest.astype(float), cells,
        old.read("Vertices", "Stiffness", 9).ravel(), old.read("Vertices", "Incompressibility", 9).ravel())

    intermediate = unreal.load_asset(ASSETS+"/Flesh_BoneTargetProjection")
    if intermediate is None:
        g = Graph(ASSETS, "BoneTargetProjection")
        n = g.node("FGetFleshAssetDataflowNode", "OriginalRest", FleshAsset=original.get_path_name())
        weights = np.zeros(len(rest), dtype=int)
        weights[selected] = -1
        release = g.node("FDataflowCollectionAddScalarVertexPropertyNode", "ReleaseJointFrontier",
            Name="KinematicWeight", TargetGroup='(Name="Vertices")', OverrideType="AddDifference",
            VertexWeights="("+",".join(map(str, weights.tolist()))+")")
        g.wire(n, release, "Output")
        choose = g.node("FCollectionVertexSelectionCustomDataflowNode", "JointFrontier",
                        VertexIndicies=" ".join(map(str, selected.tolist())))
        g.wire(release, choose)
        attach = g.node("FSetFleshBonePositionTargetBindingDataflowNode_v2", "BoneTargets",
            SkeletalMeshIn=BASE+("/SK_RightMusclesClosed" if VARIANT=="SourceGuided" else "/SK_RightBones"),
            SearchRadius=2. if VARIANT=="SourceGuided" else .8,
            SkeletalBindingMode="Dataflow_SkeletalBinding_PositionTarget", PositionTargetStiffness=1.)
        g.wire(release, attach)
        g.wire(choose, attach, "VertexSelection", "VertexSelection")
        intermediate = g.save("BoneTargetProjection", attach)
    stage = NativeCollection(file_record(intermediate)["path"])
    targets = stage.read("PositionTargets", "TargetIndex", 37, dtype="<i4", nested=True)
    sources = stage.read("PositionTargets", "SourceIndex", 37, dtype="<i4", nested=True)
    mapping = {int(t[0]):int(s[0]) for s, t in zip(sources, targets)
               if len(s)==len(t)==1 and t[0]>=len(rest)}
    if sorted(mapping) != list(range(len(rest), len(rest)+len(selected))) or sorted(mapping.values()) != selected.tolist():
        raise RuntimeError("The native target/source correspondence changed")
    order = [mapping[i] for i in sorted(mapping)]
    graph_path = ASSETS+"/DF_VectorBoneAttachments"
    if unreal.EditorAssetLibrary.does_asset_exist(graph_path) and not unreal.EditorAssetLibrary.does_asset_exist(ASSETS+"/Flesh_VectorBoneAttachments"):
        # The first preparation stopped before creating its terminal: the
        # GetFleshAsset node exposes Output, not Collection. Keep the verified
        # intermediate and replace only this unfinished owned graph.
        if not unreal.EditorAssetLibrary.delete_asset(graph_path):
            raise RuntimeError("Cannot replace the unfinished owned vector graph")
    def build():
        g = Graph(ASSETS, "VectorBoneAttachments")
        arrays = Arrays(g)
        n = g.node("FGetFleshAssetDataflowNode", "NativeAttachments", FleshAsset=intermediate.get_path_name())
        source = g.node("FGetFleshAssetDataflowNode", "OriginalRestPoints", FleshAsset=original.get_path_name())
        points = attribute(g, source, "Vertices", "Vertex")
        prefix = g.node("FDataflowMakeArrayNode", "AllRealAndTargetPoints")
        g.wire(points, prefix, "Vector3fAttributeData", "Elements[0]")
        individual = []
        for i in order:
            point = g.node("FDataflowGetArrayElementNode", "TargetPosition"+str(i), Index=i)
            g.wire(points, point, "Vector3fAttributeData", "Array")
            individual.append(arrays.one(point, "Element"))
        g.wire(arrays.combine(individual), prefix, "Array", "Elements[1]")
        last = setter(g, n, prefix, "Vertices", "Vertex", "Vector3fAttributeData", "Output")
        zero = arrays.join(arrays.repeated_bool(False, source_info["native_audit"]["counts"]["PositionTargets"]),
                           arrays.repeated_bool(True, len(selected)))
        last = setter(g, last, zero, "PositionTargets", "IsZeroRestLength", "BoolAttributeData")
        original_k = attribute(g, source, "PositionTargets", "Stiffness")
        prefix_k = g.node("FDataflowMakeArrayNode", "AllSpringStiffness")
        g.wire(original_k, prefix_k, "FloatAttributeData", "Elements[0]")
        values = []
        for i in order:
            value = g.node("FMakeLiteralFloatDataflowNode_v2", "AnchorK"+str(i), Float=float(diagonal[i]))
            values.append(arrays.one(value, "Float"))
        g.wire(arrays.combine(values), prefix_k, "Array", "Elements[1]")
        last = setter(g, last, prefix_k, "PositionTargets", "Stiffness", "FloatAttributeData")
        if VARIANT == "SourceGuided":
            # Compare attachment maps at the same bulk-control material. Anchor
            # scaling remains the frozen baseline (nu=0.3) elastic diagonal, as
            # in Bulk049; no simultaneous retuning of anchor stiffness.
            nu = old.read("Vertices", "Incompressibility", 9).ravel()
            if not np.allclose(nu, .3, rtol=0, atol=2e-8):
                raise RuntimeError("The source-guided control expects the baseline material")
            delta = np.r_[np.full(len(rest), .49-float(nu[0])), np.zeros(len(selected))]
            material = g.node("FDataflowCollectionAddScalarVertexPropertyNode", "SameBulk049Material",
                Name="Incompressibility", TargetGroup='(Name="Vertices")', OverrideType="AddDifference",
                VertexWeights="("+",".join(map(str,delta.tolist()))+")")
            g.wire(last, material)
            last = material
        asset = g.save("VectorBoneAttachments", last)
        asset.set_editor_property("skeletal_mesh", original.get_editor_property("skeletal_mesh"))
        asset.set_editor_property("target_deformation_skeleton", None)
        if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
            raise RuntimeError("Cannot save vector attachment collection")
        return asset

    # Resume a saved native checkpoint after validation errors without rebuilding
    # thousands of nodes. All physical arrays below are still checked.
    asset = unreal.load_asset(ASSETS+"/Flesh_VectorBoneAttachments") or build()
    current = NativeCollection(file_record(asset)["path"])
    positions = current.read("Vertices", "Vertex", 1, 3)
    if not np.array_equal(positions[:len(rest)], rest) or not np.array_equal(positions[len(rest):], rest[order]):
        raise RuntimeError("Native co-located vector targets did not match original points")
    if not np.array_equal(cells, current.read("Tetrahedral", "Tetrahedron", 33, 4, "<i4")):
        raise RuntimeError("Tetrahedra changed")
    actual_fixed = current.read("Vertices", "KinematicWeight", 9).ravel() == 1
    expected = fixed.copy(); expected[selected] = False
    if not np.array_equal(actual_fixed, np.r_[expected, np.ones(len(selected), dtype=bool)]):
        raise RuntimeError("Unexpected source/target pin mask")
    flags = current.read("PositionTargets", "IsZeroRestLength", 6, dtype="u1").ravel()
    if not np.array_equal(flags, np.r_[np.zeros(len(targets)-len(selected)), np.ones(len(selected))]):
        raise RuntimeError("Native vector spring flags did not match")
    k = current.read("PositionTargets", "Stiffness", 9).ravel()
    old_k = old.read("PositionTargets", "Stiffness", 9).ravel()
    if not np.array_equal(k[:len(old_k)], old_k) or not np.allclose(k[len(old_k):], diagonal[order], rtol=2e-6):
        raise RuntimeError("Native anchor stiffness differs from the planned rest elastic diagonal")
    new_bones = current.read("Vertices", "BoneIndices", 37, dtype="<i4", nested=True)
    new_weights = current.read("Vertices", "BoneWeights", 38, nested=True)
    old_weights = old.read("Vertices", "BoneWeights", 38, nested=True)
    for j,i in mapping.items():
        # Native TMap iteration can reorder influences. Compare paired bone
        # weights, never the independent array orders (8/841 reordered here).
        if not same_bone_weights(bones[i],old_weights[i],new_bones[j],new_weights[j]):
            raise RuntimeError("Target bone weights differ from their intended source-point weights")
    for name in ("Mass", "Stiffness", "Incompressibility", "Inflation"):
        expected_material = old.read("Vertices", name, 9)
        if name == "Incompressibility" and VARIANT == "SourceGuided":
            expected_material = np.full_like(expected_material, .49)
        if not np.array_equal(current.read("Vertices", name, 9)[:len(rest)], expected_material):
            raise RuntimeError("The real particle material changed: "+name)
    if file_record(original) != before:
        raise RuntimeError("Protected source changed")
    from emil_tutorial_diagnostics import audit
    topology = audit(asset.get_path_name(), ASSETS, "VectorAttachments", details=True)
    preflight = hard_pin_sweep(current, json.loads((DATA/"passive-bound/rig.json").read_text()))
    write(DIRECTORY, "hard-pin-preflight.json", preflight)
    if not preflight["passed"]:
        raise RuntimeError("The rebuilt hard boundary still prescribes inverted cells")
    result = {"flesh":asset.get_path_name(),"native_audit":topology,
        "source_flesh":source_info["flesh"],"source_record":before,"flesh_record":file_record(asset),
        "selected_source_vertices":selected.tolist(),"mixed_source_cells":mixed.tolist(),
        "target_to_source":mapping,"retained_hard_source_pins":int(expected.sum()),
        "target_rest_gap_cm":0.,"anchor_stiffness":"1 x local rest elastic Hessian trace/3, native units; proxy",
        "anchor_k_min":float(diagonal[selected].min()),"anchor_k_max":float(diagonal[selected].max()),
        "real_geometry_changed":False,"tetrahedra_changed":False,"material_changed":VARIANT=="SourceGuided",
        "real_particle_poisson_ratio":.49 if VARIANT=="SourceGuided" else .3,
        "anchor_stiffness_calibration_poisson_ratio":.3,
        "selection_rule":"Authored skinning transition: blended hinge weights are compliant; rigid endpoints retained"
            if VARIANT=="SourceGuided" else "Hard corners of tetrahedra with different original bone ownership",
        "geometry_accepted":False,"production_cache_allowed":False,"ml_training_allowed":False}
    return write(DIRECTORY, "coupled.json", result)


def prepare_bulk(source_directory=None, target=.49, expected=.3, name="Bulk049"):
    """One-field diagnostic: change Poisson ratio while preserving the rig."""
    editor_only()
    if (DIRECTORY/"coupled.json").exists():
        info = json.loads((DIRECTORY/"coupled.json").read_text())
        if (file_record(unreal.load_asset(info["flesh"])) != info["flesh_record"]
                or file_record(unreal.load_asset(info["source_flesh"])) != info["source_record"]):
            raise RuntimeError("The prepared bulk-control checkpoint changed")
        return info
    source_directory = source_directory or DATA/"attachments-v5/vector-frontier"
    source = json.loads((source_directory/"coupled.json").read_text())
    original = unreal.load_asset(source["flesh"])
    before = file_record(original)
    old = NativeCollection(before["path"])
    rest = old.read("Vertices", "Vertex", 1, 3)
    nu = old.read("Vertices", "Incompressibility", 9).ravel()
    real_count = sum(g["VertexCount"] for g in source["native_audit"]["geometries"])
    if not np.allclose(nu[:real_count], expected, rtol=0, atol=2e-8):
        raise RuntimeError("This control expects the inspected uniform Poisson ratio "+str(expected))
    delta = np.zeros(len(rest)); delta[:real_count] = target-float(nu[0])
    g = Graph(ASSETS, name)
    n = g.node("FGetFleshAssetDataflowNode", "UnchangedVectorRig", FleshAsset=source["flesh"])
    material = g.node("FDataflowCollectionAddScalarVertexPropertyNode", "OnlyPoissonRatio",
        Name="Incompressibility", TargetGroup='(Name="Vertices")', OverrideType="AddDifference",
        VertexWeights="("+",".join(map(str,delta.tolist()))+")")
    g.wire(n, material, "Output")
    asset = g.save(name, material)
    asset.set_editor_property("skeletal_mesh", original.get_editor_property("skeletal_mesh"))
    asset.set_editor_property("target_deformation_skeleton", None)
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Cannot save the private bulk-compliance control")
    current = NativeCollection(file_record(asset)["path"])
    if not np.allclose(current.read("Vertices", "Incompressibility", 9).ravel(), nu+delta, rtol=0, atol=2e-8):
        raise RuntimeError("The native Poisson-ratio control did not match")
    checks = [("Vertices","Vertex",1,3,"<f4",False),
              ("Tetrahedral","Tetrahedron",33,4,"<i4",False)]
    checks += [("Vertices",name,9,1,"<f4",False) for name in ("Mass","Stiffness","KinematicWeight","Inflation")]
    checks += [("Vertices",name,kind,1,dtype,True) for name,kind,dtype in
               (("BoneIndices",37,"<i4"),("BoneWeights",38,"<f4"))]
    checks += [("PositionTargets",name,kind,1,dtype,nested) for name,kind,dtype,nested in
               (("Stiffness",9,"<f4",False),("IsZeroRestLength",6,"u1",False),
                ("IsAnisotropic",6,"u1",False),("SourceIndex",37,"<i4",True),
                ("TargetIndex",37,"<i4",True),("SourceWeights",38,"<f4",True),("TargetWeights",38,"<f4",True))]
    for args in checks:
        a,b = (reader.read(*args) for reader in (old,current))
        same = len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:
            raise RuntimeError("The bulk-only control changed "+args[0]+"."+args[1])
    if file_record(original) != before:
        raise RuntimeError("The frozen vector rig changed")
    from emil_tutorial_diagnostics import audit
    topology = audit(asset.get_path_name(), ASSETS, name, details=True)
    preflight = hard_pin_sweep(current, json.loads((DATA/"passive-bound/rig.json").read_text()))
    write(DIRECTORY, "hard-pin-preflight.json", preflight)
    if not preflight["passed"]:
        raise RuntimeError("The bulk control changed the hard-boundary admissibility")
    return write(DIRECTORY, "coupled.json", dict(source, flesh=asset.get_path_name(), native_audit=topology,
        source_flesh=source["flesh"], source_record=before, flesh_record=file_record(asset),
        anchor_stiffness=source.get("anchor_stiffness", "No added guide springs; original fascia stiffness unchanged"),
        material_changed=True, real_particle_poisson_ratio=target,
        diagnostic_change=f"Only real-particle Poisson ratio {expected} -> {target}; anchor/fascia stiffness unchanged",
        physical_calibration="Numerical bulk-compliance control; anatomical material validity unproven"))


def prepare():
    if VARIANT in CONTACT_VARIANTS:
        editor_only()
        source_directory = DATA/"attachments-v5/painted-attachments-049"
        source = json.loads((source_directory/"coupled.json").read_text())
        input_flesh, input_record = source["flesh"], source["flesh_record"]
        if file_record(unreal.load_asset(source["flesh"])) != source["flesh_record"]:
            raise RuntimeError("The passive attachment checkpoint changed")
        write(DIRECTORY, "hard-pin-preflight.json", json.loads((source_directory/"hard-pin-preflight.json").read_text()))
        if VARIANT == "PaintedFatContact":
            path = ASSETS+"/Flesh_FatContactOnly"
            asset = unreal.load_asset(path)
            old = NativeCollection(source["flesh_record"]["path"])
            rest = old.read("Vertices","Vertex",1,3)
            first = sum(g["VertexCount"] for g in source["native_audit"]["geometries"][:-1])
            selected = np.arange(first,len(rest))
            if asset is None:
                if "IsCollisionEnabled" in old.names:
                    raise RuntimeError("Review the pre-existing collision selection before replacing it")
                graph=Graph(ASSETS,"FatContactOnly")
                node=graph.node("FGetFleshAssetDataflowNode","UnchangedPassiveRig",FleshAsset=source["flesh"])
                choose=graph.node("FCollectionVertexSelectionCustomDataflowNode","FatContactPoints",VertexIndicies=" ".join(map(str,selected)))
                graph.wire(node,choose,"Output")
                collide=graph.node("FSetCollidableVerticesDataflowNode","OnlyFatCanInitiateContact")
                graph.wire(node,collide,"Output")
                graph.wire(choose,collide,"VertexSelection","VertexSelection")
                asset=graph.save("FatContactOnly",collide)
                asset.set_editor_property("skeletal_mesh",unreal.load_asset(source["flesh"]).get_editor_property("skeletal_mesh"))
                asset.set_editor_property("target_deformation_skeleton",None)
                unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
            current=NativeCollection(file_record(asset)["path"])
            mask=current.read("Vertices","IsCollisionEnabled",6,dtype="u1").ravel().astype(bool)
            if not np.array_equal(np.flatnonzero(mask),selected):
                raise RuntimeError("Native contact selection is not exactly the Fat geometry")
            arrays=[("Vertices","Vertex",1,3,"<f4",False),("Tetrahedral","Tetrahedron",33,4,"<i4",False)]
            arrays += [("Vertices",n,9,1,"<f4",False) for n in ("Mass","KinematicWeight","Stiffness","Incompressibility","Inflation")]
            arrays += [("Vertices",n,t,1,d,True) for n,t,d in (("BoneIndices",37,"<i4"),("BoneWeights",38,"<f4"))]
            arrays += [("PositionTargets",n,t,1,d,k) for n,t,d,k in (("Stiffness",9,"<f4",False),
                ("IsZeroRestLength",6,"u1",False),("IsAnisotropic",6,"u1",False),
                ("SourceIndex",37,"<i4",True),("TargetIndex",37,"<i4",True),("SourceWeights",38,"<f4",True),("TargetWeights",38,"<f4",True))]
            for args in arrays:
                a,b=(n.read(*args) for n in (old,current))
                same=len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
                if not same:raise RuntimeError("Contact selection changed "+args[0]+"."+args[1])
            from emil_tutorial_diagnostics import audit
            native_audit=audit(asset.get_path_name(),ASSETS,"FatContactOnly",details=True)
            source=dict(source,source_flesh=source["flesh"],source_record=source["flesh_record"],
                flesh=asset.get_path_name(),flesh_record=file_record(asset),native_audit=native_audit,
                contact_vertices=int(mask.sum()),physical_arrays_exactly_equal=True)
        return write(DIRECTORY, "coupled.json", dict(source, source_flesh=input_flesh, source_record=input_record,
            diagnostic_change="Same physical arrays; native in-component spring contact; 5x200 batching"))
    if VARIANT in ("PaintedBicepsSOR19", "PaintedBicepsBatch", "PaintedBicepsDeep"):
        editor_only()
        source_directory = DATA/"attachments-v5/painted-biceps-active"
        source = json.loads((source_directory/"coupled.json").read_text())
        if file_record(unreal.load_asset(source["flesh"])) != source["flesh_record"]:
            raise RuntimeError("The activated biceps checkpoint changed")
        write(DIRECTORY, "hard-pin-preflight.json",
              json.loads((source_directory/"hard-pin-preflight.json").read_text()))
        return write(DIRECTORY, "coupled.json", dict(source,
            source_flesh=source["flesh"], source_record=source["flesh_record"],
            diagnostic_change=("Same activated native collection; only solver SOR omega 1.6 -> 1.9"
                if VARIANT == "PaintedBicepsSOR19" else
                "Same activated native collection and SOR 1.6; native 5x200 iteration batching, longer strict settling budget")))
    if VARIANT == "PaintedBicepsActive":
        import emil_tutorial_painted_attachments as painted
        return importlib.reload(painted).prepare_active(ASSETS,DIRECTORY)
    if VARIANT == "PaintedAttachments049":
        import emil_tutorial_painted_attachments as painted
        return importlib.reload(painted).prepare(ASSETS,DIRECTORY)
    if VARIANT == "SourceGuidedFree049":
        return prepare_bulk(DATA/"attachments-v5/source-guided-free",.49,.3,"FreeTransitionNu049")
    if VARIANT == "SourceGuidedFree":
        return prepare_free()
    if VARIANT == "SourceGuidedRest03":
        return prepare_bulk(DATA/"attachments-v5/source-guided",.3,.49,"ReferenceNu03")
    if VARIANT == "SourceGuidedNeo03":
        return prepare_bulk(DATA/"attachments-v5/source-guided",.3,.49,"NeoReferenceNu03")
    if VARIANT in ("SourceGuidedRest", "SourceGuidedNeo", "VectorRestNeo"):
        editor_only()
        source_directory = DATA/("attachments-v5/bulk-049" if VARIANT=="VectorRestNeo" else "attachments-v5/source-guided")
        source = json.loads((source_directory/"coupled.json").read_text())
        if file_record(unreal.load_asset(source["flesh"])) != source["flesh_record"]:
            raise RuntimeError("The source-guided checkpoint changed")
        info = dict(source, source_flesh=source["flesh"], source_record=source["flesh_record"],
                    diagnostic_change="Same SourceGuided collection; start at exact reference pose before ramps"
                    + ("; native UseGSNeohookean enabled" if VARIANT in ("SourceGuidedNeo","VectorRestNeo") else ""))
        write(DIRECTORY, "hard-pin-preflight.json",
              json.loads((source_directory/"hard-pin-preflight.json").read_text()))
        return write(DIRECTORY, "coupled.json", info)
    return prepare_bulk() if VARIANT == "Bulk049" else prepare_vector()


def prepare_free():
    """Keep rigid attachment regions; skinning blends are free FEM tissue."""
    editor_only()
    if (DIRECTORY/"coupled.json").exists():
        info = json.loads((DIRECTORY/"coupled.json").read_text())
        if file_record(unreal.load_asset(info["flesh"]))!=info["flesh_record"]:
            raise RuntimeError("The free-transition native checkpoint changed")
        return info
    source = json.loads((DATA/"attachments-v5/source-weight-prepare.json").read_text())
    original = unreal.load_asset(source["flesh"]); before = file_record(original)
    if before!=source["record"]:
        raise RuntimeError("The verified native source-weight transfer changed")
    old = NativeCollection(before["path"])
    cells = old.read("Tetrahedral","Tetrahedron",33,4,"<i4")
    fixed = old.read("Vertices","KinematicWeight",9).ravel()==1
    rig = json.loads((DATA/"passive-bound/rig.json").read_text())
    selected,mixed,blended = source_guided_frontier(cells,fixed,
        old.read("Vertices","BoneIndices",37,dtype="<i4",nested=True),
        old.read("Vertices","BoneWeights",38,nested=True),rig["reference"])
    if len(selected)!=841 or len(mixed) or blended!=841:
        raise RuntimeError("The inspected compliant transition changed")
    g = Graph(ASSETS,"FreeTransition")
    n = g.node("FGetFleshAssetDataflowNode","NativeSourceWeightMap",FleshAsset=source["flesh"])
    delta = np.zeros(len(fixed)); delta[selected] = -1
    release = g.node("FDataflowCollectionAddScalarVertexPropertyNode","FreeMixedSkinningZone",
        Name="KinematicWeight",TargetGroup='(Name="Vertices")',OverrideType="AddDifference",
        VertexWeights="("+",".join(map(str,delta.tolist()))+")")
    g.wire(n,release,"Output")
    asset = g.save("FreeTransition",release)
    asset.set_editor_property("skeletal_mesh",original.get_editor_property("skeletal_mesh"))
    asset.set_editor_property("target_deformation_skeleton",None)
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False):
        raise RuntimeError("Cannot save free-transition checkpoint")
    current = NativeCollection(file_record(asset)["path"])
    if not np.array_equal(current.read("Vertices","KinematicWeight",9).ravel(),fixed.astype(float)+delta):
        raise RuntimeError("The free transition did not preserve the intended hard regions")
    checks = [("Vertices","Vertex",1,3,"<f4",False),("Tetrahedral","Tetrahedron",33,4,"<i4",False)]
    checks += [("Vertices",name,9,1,"<f4",False) for name in ("Mass","Stiffness","Incompressibility","Inflation")]
    checks += [("Vertices",name,kind,1,dtype,True) for name,kind,dtype in
               (("BoneIndices",37,"<i4"),("BoneWeights",38,"<f4"))]
    checks += [("PositionTargets",name,kind,1,dtype,nested) for name,kind,dtype,nested in
               (("Stiffness",9,"<f4",False),("IsZeroRestLength",6,"u1",False),
                ("IsAnisotropic",6,"u1",False),("SourceIndex",37,"<i4",True),
                ("TargetIndex",37,"<i4",True),("SourceWeights",38,"<f4",True),("TargetWeights",38,"<f4",True))]
    for args in checks:
        a,b = (reader.read(*args) for reader in (old,current))
        same = len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:
            raise RuntimeError("Freeing the transition changed "+args[0]+"."+args[1])
    if file_record(original)!=before:
        raise RuntimeError("The frozen source changed")
    from emil_tutorial_diagnostics import audit
    topology = audit(asset.get_path_name(),ASSETS,"FreeTransition",details=True)
    preflight = hard_pin_sweep(current,rig)
    write(DIRECTORY,"hard-pin-preflight.json",preflight)
    if not preflight["passed"]:
        raise RuntimeError("The free-transition hard zones prescribe inverted cells")
    return write(DIRECTORY,"coupled.json",{"flesh":asset.get_path_name(),"native_audit":topology,
        "source_flesh":source["flesh"],"source_record":before,"flesh_record":file_record(asset),
        "released_skin_blend_vertices":selected.tolist(),"retained_hard_source_pins":int(fixed.sum()-len(selected)),
        "extra_guide_springs":0,"extra_markers":0,"real_particle_poisson_ratio":.3,
        "real_geometry_changed":False,"tetrahedra_changed":False,"material_changed":False,
        "geometry_accepted":False,"production_cache_allowed":False,"ml_training_allowed":False})


def record():
    editor_only()
    if (DIRECTORY/"dataset/report.json").exists():
        raise RuntimeError("Preserve an existing native checkpoint")
    info = prepare()
    if not json.loads((DIRECTORY/"hard-pin-preflight.json").read_text()).get("passed"):
        raise RuntimeError("A successful hard-pin preflight is required before FEM")
    before = protected_inputs()
    before.update({info["flesh"]:info["flesh_record"], info["source_flesh"]:info["source_record"]})
    if not unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
        world = unreal.EditorLoadingAndSavingUtils.load_map(ROOT+"/PassiveBound/L_NativeGeometryProbe")
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, LEVEL):
            raise RuntimeError("Cannot save the private attachment map")
    world = unreal.EditorLoadingAndSavingUtils.load_map(LEVEL)
    target = ASSETS+"/SK_RightDriver"
    if not unreal.EditorAssetLibrary.does_asset_exist(target):
        driver = unreal.EditorAssetLibrary.duplicate_asset(ROOT+"/PassiveBound/SK_RightDriver", target)
        unreal.EditorAssetLibrary.save_loaded_asset(driver, only_if_is_dirty=False)
    from emil_tutorial import actors, meshes
    from emil_tutorial_diagnostics import animation_compatible
    arm = actors(world)
    body = arm.get_editor_property("flesh_component")
    body.set_rest_collection(unreal.load_asset(info["flesh"]))
    if not animation_compatible(body, meshes(arm)["Bones"]):
        raise RuntimeError("The native attachment driver is incompatible")
    if VARIANT in ("SourceGuidedNeo", "SourceGuidedNeo03", "SourceGuidedFree", "SourceGuidedFree049", "VectorRestNeo", "PaintedAttachments049") + ACTIVE_VARIANTS + CONTACT_VARIANTS:
        from emil_tutorial_ml import _NativeTrainingAPI
        solver = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
        constraints = solver.get_editor_property("solver_constraints")
        gs = constraints.get_editor_property("gauss_seidel_constraints")
        gs.set_editor_property("use_gs_neohookean",True)
        if VARIANT == "PaintedBicepsSOR19":
            gs.set_editor_property("use_sor", True)
            gs.set_editor_property("omega_sor", 1.9)
            if not math.isclose(gs.get_editor_property("omega_sor"), 1.9, abs_tol=1e-6):
                raise RuntimeError("Cannot select the native SOR 1.9 control")
        if VARIANT in ("PaintedBicepsBatch", "PaintedBicepsDeep") + CONTACT_VARIANTS:
            gs.set_editor_property("use_sor", True)
            gs.set_editor_property("omega_sor", 1.6)
            timing = solver.get_editor_property("solver_timing")
            timing.set_editor_property("NumSolverIterations", 200)
            solver.set_editor_property("solver_timing", timing)
        if VARIANT in CONTACT_VARIANTS:
            collision = gs.get_editor_property("spring_collision")
            collision.set_editor_property("do_spring_collision", True)
            inside = collision.get_editor_property("InComponentSpringCollision")
            inside.set_editor_property("do_in_component_spring_collision", True)
            collision.set_editor_property("InComponentSpringCollision", inside)
            collision.set_editor_property("collision_search_radius", .5)
            collision.set_editor_property("spring_collision_stiffness", 500.)
            gs.set_editor_property("spring_collision", collision)
        if not gs.get_editor_property("use_gs_neohookean"):
            raise RuntimeError("Cannot select the native Neo-Hookean material law")
        constraints.set_editor_property("gauss_seidel_constraints",gs)
        solver.set_editor_property("solver_constraints",constraints)
        if VARIANT in ACTIVE_VARIANTS:
            activation=solver.get_editor_property("solver_muscle_activation")
            activation.set_editor_property("do_muscle_activation",True)
            activation.set_editor_property("override_muscle_activation_with_animated_curves",True)
            solver.set_editor_property("solver_muscle_activation",activation)
            if not solver.get_editor_property("solver_muscle_activation").get_editor_property("do_muscle_activation"):
                raise RuntimeError("The native biceps activation solver is disabled")
        if VARIANT in CONTACT_VARIANTS:
            activation=solver.get_editor_property("solver_muscle_activation")
            activation.set_editor_property("do_muscle_activation",False)
            solver.set_editor_property("solver_muscle_activation",activation)
            api=_NativeTrainingAPI()
            if not api.import_property(solver,"PrimaryComponentTick.bStartWithTickEnabled","False"):
                raise RuntimeError("Disable solver startup ticks before reference-pose initialization")
            solver.set_editor_property("auto_activate",False)
            solver.set_component_tick_enabled(False)
        write(DIRECTORY,"control.json",{"native_model":"UseGSNeohookean=True",
            "source_flesh_asset":info["flesh"],"rest_geometry_changed":False,
            "attachments_changed":False,"material_parameters_changed":VARIANT in ("SourceGuidedNeo03", "SourceGuidedFree049"),
            "solver_constraints":_NativeTrainingAPI().property_text(solver,"SolverConstraints"),
            "solver_muscle_activation":_NativeTrainingAPI().property_text(solver,"SolverMuscleActivation")})
    unreal.EditorLoadingAndSavingUtils.save_map(world, LEVEL)
    write(DIRECTORY, "rig.json", json.loads((DATA/"passive-bound/rig.json").read_text()))
    write(DIRECTORY, "protected-inputs.json", before)
    import emil_tutorial_interactive_dataset as p
    p.stop(); p = importlib.reload(p)
    p.ROOT, p.DATA, p.LEVEL = ASSETS, DIRECTORY, LEVEL
    p.ANIMATION, p.BENCH_ANIMATION = ASSETS+"/A_AttachmentProbe", ASSETS+"/A_AttachmentBenchmark"
    p.POSE_STEP_DEGREES = 2.; p.REVIEW_HOLD = False
    p.write = lambda name, value: write(DIRECTORY, name, value)
    angles = [75.,142.4,160.]
    if VARIANT in ("SourceGuidedRest", "SourceGuidedNeo", "SourceGuidedRest03", "SourceGuidedNeo03", "SourceGuidedFree", "SourceGuidedFree049", "VectorRestNeo", "PaintedAttachments049") + ACTIVE_VARIANTS + CONTACT_VARIANTS:
        rig = json.loads((DIRECTORY/"rig.json").read_text())
        angles.insert(0,math.degrees(rig["mapping"]["rest_flexion_rad"]))
        p.EXACT_REFERENCE_PREFLIGHT_ANGLE = angles[0]
    p.plan = lambda benchmark=False: [{"angle_deg":q,"activations":[0.,0.,0.]} for q in angles]
    if VARIANT in ACTIVE_VARIANTS:
        rows=[(angles[0],0.),(75.,0.),(75.,1.),(75.,0.),(142.4,0.),(160.,0.),(160.,1.),(160.,0.)]
        if VARIANT == "PaintedBicepsDeep":
            rows=[(angles[0],0.),(75.,0.),(142.4,0.),(160.,0.),(160.,1.),(160.,0.)]
        p.plan=lambda benchmark=False:[{"angle_deg":q,"activations":[a,0.,0.]} for q,a in rows]
    result = p.start(False)
    if VARIANT in ("PaintedAttachments049",) + ACTIVE_VARIANTS + CONTACT_VARIANTS:
        p.REPORT["initial_budget_gs_sweeps"]=p.REPORT["budget_gs_sweeps"]
        p.REPORT["budget_gs_sweeps"]=50000
        p.REPORT["budget_reason"]="Near-incompressible tissue with explicit end attachments; unchanged three stability windows and drift threshold"
    if VARIANT in ("PaintedBicepsBatch", "PaintedBicepsDeep") + CONTACT_VARIANTS:
        p.REPORT["budget_gs_sweeps"] = 150000
        p.REPORT["batching_control"] = {
            "native_substeps":5, "native_iterations":200, "sweeps_per_saved_frame":1000,
            "transitions":"Same 2 degree / 0.05 activation steps; more GS work at each intermediate pose",
            "same_physical_collection":True, "same_convergence_test":True,
            "reason":"Preserve stable SOR 1.6; amortize per-frame publication while allowing slow tissue modes to settle"}
    if VARIANT in CONTACT_VARIANTS:
        p.REPORT["contact_control"] = {"native_in_component_contact":True,"search_radius_cm":.5,
            "native_stiffness":500.,"n_ring_excluded":1,"material_and_attachments_unchanged":True,
            "activation":False,"acceptance_includes_surface_intersections":True}
    p.REPORT["geometry_accepted"] = p.REPORT["ml_training_allowed"] = False
    p.save(); assert_protected(before)
    return result


def finalize():
    editor_only()
    report = json.loads((DIRECTORY/"dataset/report.json").read_text())
    if not report.get("finished") or not report.get("ok"):
        raise RuntimeError("Only a completed converged native control can be finalized")
    import emil_tutorial_interactive_cache as p
    p = importlib.reload(p)
    p.ROOT, p.DATA, p.LEVEL = ASSETS, DIRECTORY, LEVEL
    p.MANIFEST = DIRECTORY/"cache.json"
    result = p.finalize(expected_solver_timing=(5,200) if VARIANT in ("PaintedBicepsBatch", "PaintedBicepsDeep") else (5,20))
    result.update(diagnostic_only=True, geometry_accepted=False, ml_training_allowed=False)
    write(DIRECTORY, "cache.json", result)
    unreal.load_module("ChaosCachingUSD")
    from pxr import Usd, Tf
    Tf.Type.FindByName("UEUsdGeomTetMesh")
    stage = Usd.Stage.Open(result["training_usd"]["usd_path"])
    prim = next(p for p in stage.Traverse() if p.HasAttribute("tetVertexIndices"))
    attr = prim.GetAttribute("points")
    samples = attr.GetTimeSamples()[:len(report["states"])]
    np.savez_compressed(DIRECTORY/"native-particles.npz",
        rest=np.asarray(attr.Get(Usd.TimeCode.Default()), dtype=np.float32),
        positions=np.asarray([np.asarray(attr.Get(t), dtype=np.float32) for t in samples]),
        tet=np.asarray(prim.GetAttribute("tetVertexIndices").Get(), dtype=np.int32),
        faces=np.asarray(prim.GetAttribute("faceVertexIndices").Get(), dtype=np.int32).reshape(-1,3))
    assert_protected(json.loads((DIRECTORY/"protected-inputs.json").read_text()))
    return {"finalized_native_states":len(report["states"]), "directory":str(DIRECTORY),
            "geometry_accepted":False, "ml_training_allowed":False}


if "REQUEST" in globals():
    VARIANT = REQUEST.get("variant", "VectorFrontier")
    if VARIANT not in ("VectorFrontier", "Bulk049", "SourceGuided", "SourceGuidedRest", "SourceGuidedNeo", "SourceGuidedRest03", "SourceGuidedNeo03", "SourceGuidedFree", "SourceGuidedFree049", "VectorRestNeo", "PaintedAttachments049") + ACTIVE_VARIANTS + CONTACT_VARIANTS:
        raise RuntimeError("Unknown attachment diagnostic variant")
    if VARIANT == "Bulk049":
        DIRECTORY = DATA/"attachments-v5/bulk-049"
        ASSETS = ROOT+"/AttachmentsV5/Bulk049"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "SourceGuided":
        DIRECTORY = DATA/"attachments-v5/source-guided"
        ASSETS = ROOT+"/AttachmentsV5/SourceGuided"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "SourceGuidedNeo":
        DIRECTORY = DATA/"attachments-v5/source-guided-neo"
        ASSETS = ROOT+"/AttachmentsV5/SourceGuidedNeo"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "SourceGuidedRest":
        DIRECTORY = DATA/"attachments-v5/source-guided-rest"
        ASSETS = ROOT+"/AttachmentsV5/SourceGuidedRest"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "SourceGuidedRest03":
        DIRECTORY = DATA/"attachments-v5/source-guided-rest-03"
        ASSETS = ROOT+"/AttachmentsV5/SourceGuidedRest03"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "SourceGuidedNeo03":
        DIRECTORY = DATA/"attachments-v5/source-guided-neo-03"
        ASSETS = ROOT+"/AttachmentsV5/SourceGuidedNeo03"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "SourceGuidedFree":
        DIRECTORY = DATA/"attachments-v5/source-guided-free"
        ASSETS = ROOT+"/AttachmentsV5/SourceGuidedFree"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "SourceGuidedFree049":
        DIRECTORY = DATA/"attachments-v5/source-guided-free-049"
        ASSETS = ROOT+"/AttachmentsV5/SourceGuidedFree049"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "VectorRestNeo":
        DIRECTORY = DATA/"attachments-v5/vector-rest-neo"
        ASSETS = ROOT+"/AttachmentsV5/VectorRestNeo"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "PaintedAttachments049":
        DIRECTORY = DATA/"attachments-v5/painted-attachments-049"
        ASSETS = ROOT+"/AttachmentsV5/PaintedAttachments049"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "PaintedBicepsActive":
        DIRECTORY = DATA/"attachments-v5/painted-biceps-active"
        ASSETS = ROOT+"/AttachmentsV5/PaintedBicepsActive"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "PaintedBicepsSOR19":
        DIRECTORY = DATA/"attachments-v5/painted-biceps-sor19"
        ASSETS = ROOT+"/AttachmentsV5/PaintedBicepsSOR19"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "PaintedBicepsBatch":
        DIRECTORY = DATA/"attachments-v5/painted-biceps-batch"
        ASSETS = ROOT+"/AttachmentsV5/PaintedBicepsBatch"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "PaintedBicepsDeep":
        DIRECTORY = DATA/"attachments-v5/painted-biceps-deep"
        ASSETS = ROOT+"/AttachmentsV5/PaintedBicepsDeep"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "PaintedContact":
        DIRECTORY = DATA/"attachments-v5/painted-contact"
        ASSETS = ROOT+"/AttachmentsV5/PaintedContact"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    elif VARIANT == "PaintedFatContact":
        DIRECTORY = DATA/"attachments-v5/painted-fat-contact"
        ASSETS = ROOT+"/AttachmentsV5/PaintedFatContact"
        LEVEL = ASSETS+"/L_NativeGeometryProbe"
    RESULT = {"prepare":prepare,"record":record,"finalize":finalize}[REQUEST.get("action", "prepare")]()
