"""Regenerate only Fat/Skin render bindings with an explicit native selection.

No FEM, rest geometry, material parameters or physical constraints are changed.
The original rejected probe and the default viewer remain separate inputs.
"""

import ctypes
import hashlib
import json
import re
from pathlib import Path
import sys

import unreal

from emil_flesh import Graph
from emil_tutorial_aligned import DATA, ROOT, BASE, write
from emil_tutorial_interactive_assets import editor_only, file_record


def prepare(source_directory=None, root=None, directory=None):
    editor_only()
    source_directory = source_directory or DATA / "attachments-bound"
    source = json.loads((source_directory / "coupled.json").read_text())
    topology = source["native_audit"]
    if "Fat" not in topology["geometries"][-1]["name"]:
        raise RuntimeError("The final native Geometry must be Fat")
    root = root or ROOT + "/FatBindingsV4"
    directory = directory or DATA / "fat-bindings-v4"
    path = root + "/Flesh_FatOnlyBindings"
    asset = unreal.load_asset(path)
    if asset is not None:
        return json.loads((directory / "prepare.json").read_text())
    original = unreal.load_asset(source["flesh"])
    before = file_record(original)
    g = Graph(root, "FatOnlyBindings")
    native = g.node("FGetFleshAssetDataflowNode", "UnchangedNativeCollection", FleshAsset=source["flesh"])
    select = g.node("FCollectionTransformSelectionCustomDataflowNode", "ExplicitFatGeometryTransform",
                    BoneIndicies=str(topology["geometries"][-1]["TransformIndex"]))
    g.wire(native, select, "Output")
    last, output = native, "Output"
    for role, name in (("Fat", "SK_RightFatV1"), ("Skin", "SK_RightSkinImportedV2")):
        bind = g.node("FGenerateSurfaceBindings", role + "ToFatOnly", SkeletalMeshIn=BASE + "/" + name)
        g.wire(last, bind, output)
        g.wire(select, bind, "TransformSelection", "TransformSelection")
        last, output = bind, "Collection"
    asset = g.save("FatOnlyBindings", last)
    asset.set_editor_property("skeletal_mesh", original.get_editor_property("skeletal_mesh"))
    asset.set_editor_property("target_deformation_skeleton", None)
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Cannot save the private Fat bindings")
    from emil_tutorial_diagnostics import audit
    native_audit = audit(asset.get_path_name(), root, "FatOnlyBindings", details=True)
    if native_audit["counts"] != topology["counts"]:
        raise RuntimeError("Regenerating surface bindings changed native topology or constraints")
    if file_record(original) != before:
        raise RuntimeError("The source rejected probe changed")
    sys.path.insert(0,str(DATA.parents[4]))
    from scripts.analyze_emil_inversions import NativeCollection
    previous,current = NativeCollection(before["path"]),NativeCollection(file_record(asset)["path"])
    physical = [("Vertices","Vertex",1,3,"<f4",False),("Tetrahedral","Tetrahedron",33,4,"<i4",False)]
    physical += [("Vertices",name,9,1,"<f4",False) for name in ("Mass","KinematicWeight","Stiffness","Incompressibility","Inflation")]
    physical += [("Vertices",name,kind,1,dtype,True) for name,kind,dtype in
                 (("BoneIndices",37,"<i4"),("BoneWeights",38,"<f4"))]
    physical += [("PositionTargets",name,kind,1,dtype,nested) for name,kind,dtype,nested in
                 (("Stiffness",9,"<f4",False),("IsZeroRestLength",6,"u1",False),
                  ("IsAnisotropic",6,"u1",False),("SourceIndex",37,"<i4",True),
                  ("TargetIndex",37,"<i4",True),("SourceWeights",38,"<f4",True),("TargetWeights",38,"<f4",True))]
    import numpy as np
    for args in physical:
        a,b = (reader.read(*args) for reader in (previous,current))
        same = len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:
            raise RuntimeError("The render-only binding operation changed "+args[0]+"."+args[1])
    result = {"flesh":asset.get_path_name(),"native_audit":native_audit,
        "source_flesh":source["flesh"],"source_record":before,"flesh_record":file_record(asset),
        "selection":"Native explicit TransformSelection of the Fat Geometry; no optional GUID filter",
        "fat_transform_index":topology["geometries"][-1]["TransformIndex"],
        "geometry_changed":False,"physical_constraints_changed":False,"physical_arrays_exactly_equal":True,"fem_rerun":False,
        "geometry_accepted":False,"ml_training_allowed":False}
    write(directory, "coupled.json", result)
    return write(directory, "prepare.json", result)


def normals_deformer():
    """Use deformed geometric normals on the private Fat renderer copy."""
    editor_only()
    from emil_tutorial_ml import _NativeTrainingAPI
    api = _NativeTrainingAPI()
    engine = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir()))
    source_file = engine / "Plugins/Experimental/ChaosFlesh/Content/Deformers/DG_FleshDeformer.uasset"
    with source_file.open("rb") as stream:
        before = hashlib.file_digest(stream, "sha256").hexdigest()
    root, directory = ROOT + "/FatBindingsV4", DATA / "fat-bindings-v4"
    path = root + "/DG_FatGeometricNormals"
    asset = unreal.load_asset(path)
    if asset is None:
        asset = unreal.EditorAssetLibrary.duplicate_asset("/ChaosFlesh/Deformers/DG_FleshDeformer", path)
    if asset is None:
        raise RuntimeError("Cannot duplicate the private Fat normals deformer")
    changed = 0
    for graph_path in re.findall(r"'([^']+)'", api.property_text(asset, "Graphs")):
        graph = unreal.find_object(None, graph_path)
        for node_path in re.findall(r"'([^']+)'", api.property_text(graph, "Nodes")):
            node = unreal.find_object(None, node_path)
            if node.get_class().get_name() != "OptimusNode_CustomComputeKernel":
                continue
            text = api.property_text(node, "ShaderSource.ShaderText")
            old = "float BlendFactor = saturate(dot(VertexColor, BlendMask));"
            if old not in text:
                continue
            text = text.replace(old, "float BlendFactor = 1.0; // Recompute normals for deformed Fat")
            if not api.import_property(node, "ShaderSource.ShaderText", text):
                raise RuntimeError("Cannot set the owned normal kernel")
            if api.property_text(node, "ShaderSource.ShaderText") != text:
                raise RuntimeError("Native FString shader source did not round-trip")
            changed += 1
    if changed != 1 and not (directory / "normals-deformer.json").exists():
        raise RuntimeError("The inspected native normal kernel was not found exactly once")
    api.dlls["optimus"] = ctypes.PyDLL(str(engine / "Plugins/Animation/DeformerGraph/Binaries/Win64/UnrealEditor-OptimusCore.dll"))
    compile_graph = api._function("optimus", "?Compile@UOptimusDeformer@@QEAA_NXZ", ctypes.c_bool, [ctypes.c_void_p])
    if not compile_graph(api.pointer(asset)):
        raise RuntimeError("Native normal-deformer graph compilation failed")
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Cannot save the private Fat normals deformer")
    with source_file.open("rb") as stream:
        after = hashlib.file_digest(stream, "sha256").hexdigest()
    if after != before:
        raise RuntimeError("The installed native deformer changed")
    return write(directory, "normals-deformer.json", {
        "asset":asset.get_path_name(), "source_sha256":before, "graph_compiled":True,
        "shader_status":"Pending: require all native SM5 kernel successes before use",
        "surface_positions_modified":False,"solver_modified":False,"engine_installation_modified":False})


if "REQUEST" in globals():
    RESULT = normals_deformer() if REQUEST.get("action") == "normals" else prepare()
