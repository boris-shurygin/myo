"""Finite native bone springs only on measured incompatible hard-pin regions.

This is an explicit departure from the unmodified tutorial control. Source
surface geometry, tetrahedra and all other attachments remain unchanged.
"""

import json

import unreal

from emil_flesh import Graph
from emil_tutorial_diagnostics import audit, _Snapshot
from emil_tutorial_aligned import DATA, BASE, write
from emil_tutorial_interactive_assets import file_record


def collection(root, directory):
    source_dir = DATA / "passive-bound"
    selection = json.loads((source_dir / "incompatible-attachment-selection.json").read_text())
    source = unreal.load_asset(selection["source_flesh"])
    if source is None or file_record(source) != selection.get("source_flesh_record"):
        raise RuntimeError("The measured attachment selection lacks a matching native source fingerprint")
    chosen = selection["selected_vertices"]
    count = selection["native_original_vertices"]
    if not chosen or len(set(chosen)) != len(chosen) or min(chosen) < 0 or max(chosen) >= count:
        raise RuntimeError("The native attachment selection is empty, duplicated or outside the measured source")
    path = root + "/Flesh_LocalBoneSprings"
    manifest = directory / "coupled.json"
    unfinished = unreal.EditorAssetLibrary.does_asset_exist(path)
    if unfinished:
        if manifest.is_file():
            return json.loads(manifest.read_text())
        # The inspected preparation selected62 of64: FString retained literal
        # quotes around the index list, invalidating its first/last tokens.
        # Resume this owned graph with the corrected plain FString value.
        if root != "/Game/Generated/EmilTutorialRight/TutorialAlignedV3/AttachmentsBound":
            raise RuntimeError("Unfinished graph is outside the inspected attachment probe")
    g = Graph(root,"LocalBoneSprings",edit=unfinished)
    original = g.node("FGetFleshAssetDataflowNode","UnchangedDetailedRestCollection",FleshAsset=selection["source_flesh"])
    values = [0] * count
    for index in chosen:
        values[index] = -1
    relax = g.node("FDataflowCollectionAddScalarVertexPropertyNode","ReleaseOnlyIncompatiblePins",
        Name="KinematicWeight",TargetGroup='(Name="Vertices")',OverrideType="AddDifference",
        VertexWeights="("+",".join(map(str,values))+")")
    g.wire(original,relax,"Output")
    selected = g.node("FCollectionVertexSelectionCustomDataflowNode","MeasuredIncompatibleCorners",
        VertexIndicies=" ".join(map(str,chosen)))
    g.wire(relax,selected)
    springs = g.node("FSetFleshBonePositionTargetBindingDataflowNode_v2","FiniteBoneAttachments",
        SkeletalMeshIn=BASE+"/SK_RightBones",SearchRadius=.8,
        SkeletalBindingMode="Dataflow_SkeletalBinding_PositionTarget",PositionTargetStiffness=10000)
    g.wire(relax,springs)
    g.wire(selected,springs,"VertexSelection","VertexSelection")
    asset = g.save("LocalBoneSprings",springs)
    asset.set_editor_property("skeletal_mesh",unreal.load_asset(root+"/SK_RightBones"))
    asset.set_editor_property("target_deformation_skeleton",None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    topology = audit(asset.get_path_name(),root,"LocalBoneSpringsR3",details=True)
    counts=topology["counts"]
    if (counts["Vertices"]!=count+len(chosen) or counts["Tetrahedral"]!=74869
            or counts["Geometry"]!=31 or counts["PositionTargets"]!=16769+len(chosen)
            or topology["pinned_particles"]!=selection["native_original_pinned"]):
        raise RuntimeError("The local native spring probe changed unexpected topology: "+str(counts))
    snapshot=_Snapshot(asset.get_path_name(),root,"CheckLocalPinReplacement")
    node,pin=snapshot.attribute("Vertices","KinematicWeight","FloatAttributeData")
    for column,indices in (("source",chosen),("target",range(count,count+len(chosen)))):
        for index in indices:
            scalar=snapshot.graph.node("FGetFloatArrayElementDataflowNode",column+str(index),Index=index)
            snapshot.graph.wire(node,scalar,pin,"FloatArray")
            snapshot.emit(column+str(index),scalar,"FloatValue")
    observed,diagnostic=snapshot.save()
    if (any(float(observed["source"+str(i)])!=0 for i in chosen)
            or any(float(observed["target"+str(i)])!=1 for i in range(count,count+len(chosen)))):
        raise RuntimeError("The measured source vertices were not replaced by finite native attachments")
    return write(directory,"coupled.json",{"flesh":asset.get_path_name(),"native_audit":topology,
        "change_scope":"Finite native bone springs on64 corners of measured fully fixed inverted tetrahedra",
        "selected_source_vertices":chosen,"source_vertex_count":count,"added_kinematic_targets":len(chosen),
        "bone_search_radius_cm":.8,"bone_spring_stiffness":10000,
        "original_pins_retained":selection["native_original_pinned"]-len(chosen),
        "native_mask_diagnostic":diagnostic,"source_flesh":selection["source_flesh"],
        "render_geometry_modified":False,"tetrahedra_modified":False,"production_training_allowed":False})
