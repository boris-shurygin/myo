"""Native, editable source-surface paint for the right-arm Epic tutorial rebuild.

Collection conversion reorders skeletal vertices. A diagnostic mesh carries each
collection vertex index in its floating-point source color alpha, so paint never
depends on GeometryScript vertex numbering. The original skeletal mesh and the
simulation collection are not changed by this diagnostic export.
"""

import hashlib
import json
import math
from pathlib import Path
import re

import unreal

from emil_flesh import Graph
from prepare_emil import PROJECT


COUNT_MARKER = "TUTORIAL_SOURCE_VERTEX_COUNT="


def _asset_file(path):
    package = path.split(".", 1)[0]
    if not package.startswith("/Game/"):
        raise ValueError("Diagnostic assets must be under /Game")
    return PROJECT / "integrations/unreal/MyoD1/Content" / (package[6:] + ".uasset")


def _native_count(asset_path):
    """Read the scalar explicitly serialized by the native diagnostic graph."""
    data = _asset_file(asset_path).read_bytes()
    patterns = [rb"TUTORIAL_SOURCE_VERTEX_COUNT=(\d+)"]
    found = [int(v) for p in patterns for v in re.findall(p, data)]
    if not found:
        wide = data.decode("utf-16-le", errors="ignore")
        found = [int(v) for v in re.findall(COUNT_MARKER + r"(\d+)", wide)]
    if len(set(found)) != 1 or not 0 < found[0] < 2**23:
        raise RuntimeError("Missing or inconsistent native source vertex count")
    return found[0]


def _count_node(graph, source, group, name):
    node = graph.node("FGetNumElementsInCollectionGroupDataflowNode", name,
                      GroupName="Dataflow_EStandardGroupNameEnum_Custom", CustomGroupName=group)
    graph.wire(source, node)
    return node


def _count_manifest(graph, source, count):
    """Attach an independently evaluated native count to a diagnostic copy."""
    text = graph.node("FIntToStringDataflowNode", "CountText")
    prefix = graph.node("FStringAppendDataflowNode", "CountMarker", String1=COUNT_MARKER)
    array = graph.node("FDataflowConvertToArrayNode", "CountArray")
    add = graph.node("FAddCustomCollectionAttributeDataflowNode", "CountAttribute",
                     GroupName="Dataflow_EStandardGroupNameEnum_Custom",
                     CustomGroupName="TutorialDiagnostics", AttrName="SourceVertexCount",
                     CustomAttributeType="Dataflow_CustomAttributeType_String", NumElements=1)
    write = graph.node("FSetCollectionAttributeDataTypedDataflowNode", "WriteCount",
                       GroupName="Dataflow_EStandardGroupNameEnum_Custom",
                       CustomGroupName="TutorialDiagnostics", AttrName="SourceVertexCount")
    graph.wire(count, text, "NumElements", "Int")
    graph.wire(text, prefix, "String", "String2")
    graph.wire(prefix, array, "String", "Element")
    graph.wire(source, add)
    graph.wire(add, write)
    graph.wire(array, write, "Array", "StringAttributeData")
    return write


def export_source_vertices(mesh_path, root="/Game/Generated/EmilTutorialRight"):
    """Return positions in native SkeletalMeshToCollection vertex order.

    Uses a diagnostic copy, a native static-mesh terminal, and SOURCE_MODEL
    extraction. Floating-point alpha markers must survive exactly enough to
    recover every original collection index. Reordered/split output vertices are
    handled explicitly; quantization, missing indices or ambiguous positions fail.
    This function does not start simulation or modify an actor.
    """
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End Play before exporting editable source-surface paint data")
    source_asset = unreal.load_asset(mesh_path)
    if not isinstance(source_asset, unreal.SkeletalMesh):
        raise ValueError("Expected an existing skeletal mesh: " + mesh_path)
    source_file = _asset_file(mesh_path)
    digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    name = "SourceOrder_" + source_asset.get_name() + "_" + digest[:12] + "_v3"
    folder = root + "/Diagnostics"
    mesh_package = folder + "/SM_" + name
    mesh_object_path = mesh_package + ".SM_" + name
    flesh_path = folder + "/Flesh_" + name
    static_mesh = unreal.load_asset(mesh_package)
    if static_mesh is None or not _asset_file(flesh_path).exists():
        graph = Graph(folder, name)
        if not graph.fresh:
            raise RuntimeError("Incomplete diagnostic graph; use a new diagnostic revision")
        source = graph.node("FSkeletalMeshToCollectionDataflowNode", "SourceSurface",
                            SkeletalMesh=mesh_path, bImportTransformOnly="False")
        vertices = _count_node(graph, source, "Vertices", "VertexCount")
        transforms = _count_node(graph, source, "Transform", "TransformCount")

        # CollectionToMesh filters for rigid geometry. This flag changes only
        # the diagnostic copy; it is not a physical property of the muscle.
        rigid_values = graph.node("FMakeFloatArrayDataflowNode", "RigidValues", Value=1.)
        rigid_ints = graph.node("FConvertNumericArrayTypesDataflowNode", "RigidIntValues")
        rigid = graph.node("FSetCollectionAttributeDataTypedDataflowNode", "DiagnosticRigidGeometry",
                           GroupName="Dataflow_EStandardGroupNameEnum_Custom",
                           CustomGroupName="Transform", AttrName="SimulationType")
        graph.wire(transforms, rigid_values, "NumElements", "NumElements")
        graph.wire(rigid_values, rigid_ints, "FloatArray", "In")
        graph.wire(rigid_ints, rigid, "Out", "Int32AttributeData")
        graph.wire(source, rigid)

        # Alpha is deliberately an integer >= 1 in float source colors. RGB
        # color-space conversions cannot alter it. Render-data colors would
        # quantize/clamp these markers, which the validation below rejects.
        indices = graph.node("FMakeIntArrayDataflowNode", "CollectionVertexIds", Start=1)
        index_floats = graph.node("FConvertNumericArrayTypesDataflowNode", "FloatVertexIds")
        colors = graph.node("FCreateColorArrayFromFloatArrayDataflowNode", "VertexIdColors",
                            bNormalizeInput="False", Color="(R=0,G=0,B=0,A=1)")
        marked = graph.node("FSetCollectionAttributeDataTypedDataflowNode", "WriteVertexIdColors",
                            GroupName="Dataflow_EStandardGroupNameEnum_Custom",
                            CustomGroupName="Vertices", AttrName="Color")
        graph.wire(vertices, indices, "NumElements", "Count")
        graph.wire(indices, index_floats, "IntArray", "In")
        graph.wire(index_floats, colors, "Out", "FloatArray")
        graph.wire(rigid, marked)
        graph.wire(colors, marked, "ColorArray", "LinearColorAttributeData")
        manifest = _count_manifest(graph, marked, vertices)

        dynamic = graph.node("FCollectionToMeshDataflowNode", "DiagnosticSurfaceMesh",
                             bWeldVertices="False", bPreserveIsolatedVertices="True", bCenterPivot="False")
        geometry_selection = graph.node("FCollectionSelectTransformStringDataflowNode", "GeometryLeavesOnly",
                                        SearchText=source_asset.get_name() + "_SplitMesh", Method="StartsWith")
        terminal = graph.node("FDataflowStaticMeshTerminalNode", "DiagnosticMeshTerminal",
                              AssetPath=mesh_object_path)
        # The converter sanitizes ancestor/descendant selections. Selecting all
        # diagnostic rigid transforms would keep only the skeleton's root (which
        # has no geometry) and produce an empty mesh. Select geometry leaves.
        graph.wire(marked, geometry_selection)
        graph.wire(marked, dynamic)
        graph.wire(geometry_selection, dynamic, "TransformSelection", "TransformSelection")
        graph.wire(dynamic, terminal, "Mesh", "Mesh")
        graph.save(name, manifest)
        static_mesh = unreal.load_asset(mesh_package)
        if static_mesh is None:
            # Some asset-owned evaluation paths select only their associated
            # Flesh terminal. The explicit native terminal API can evaluate the
            # diagnostic static-mesh terminal with its own output object path.
            unreal.DataflowBlueprintLibrary.evaluate_terminal_node_by_name(graph.graph, terminal, None)
            static_mesh = unreal.load_asset(mesh_package)
        if static_mesh is None:
            raise RuntimeError("Native static-mesh terminal did not produce " + mesh_package)
        if not unreal.EditorAssetLibrary.save_loaded_asset(static_mesh, only_if_is_dirty=False):
            raise RuntimeError("Cannot save diagnostic source-order mesh")

    expected = _native_count(flesh_path)
    mesh = unreal.DynamicMesh()
    mesh, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_static_mesh(
        static_mesh, mesh, unreal.GeometryScriptCopyMeshFromAssetOptions(
            apply_build_settings=False, use_build_scale=False),
        unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL, lod_index=0))
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError("Cannot read diagnostic SOURCE_MODEL")
    _, positions, gaps = mesh.get_all_vertex_positions(False)
    _, color_list, valid, color_gaps = mesh.get_mesh_per_vertex_colors(False)
    positions = positions.convert_vector_list_to_array()
    colors = color_list.convert_color_list_to_array()
    if gaps or color_gaps or not valid or len(positions) != len(colors):
        raise RuntimeError("Diagnostic mesh has missing positions or source colors")
    ordered = [None] * expected
    for position, color in zip(positions, colors):
        value = float(color.a)
        if not math.isfinite(value) or abs(value - round(value)) > .01:
            raise RuntimeError("Collection vertex marker lost floating-point precision")
        index = round(value) - 1
        if not 0 <= index < expected:
            raise RuntimeError("Collection vertex marker was clamped or corrupted")
        point = tuple(float(v) for v in position.to_tuple())
        if not all(math.isfinite(v) for v in point):
            raise RuntimeError("Non-finite source position")
        if ordered[index] is not None and math.dist(ordered[index], point) > 1e-4:
            raise RuntimeError("One collection vertex marker maps to distinct positions")
        ordered[index] = point
    if any(point is None for point in ordered):
        raise RuntimeError("Diagnostic export omitted native collection vertices")
    report = {"mesh":mesh_path, "sha256":digest, "native_vertices":expected,
              "diagnostic_mesh_vertices":len(positions), "marker":"float source color alpha = collection index + 1",
              "diagnostic_mesh":mesh_package, "diagnostic_collection":flesh_path,
              "positions_cm":ordered}
    directory = PROJECT / "data/epic/emil/tutorial-right"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (name + ".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return ordered


def paint_source(graph, source_node, maps):
    """Add fresh, native editable PaintWeightMap nodes from authored source masks.

    Values must already be in the ordering returned by export_source_vertices.
    No mask or anatomical landmark is inferred here.
    """
    if not graph.fresh:
        raise RuntimeError("Do not overwrite existing paint snapshots through VertexWeights")
    lengths = {len(values) for values in maps.values()}
    if not maps or len(lengths) != 1 or not next(iter(lengths)):
        raise ValueError("Paint maps must have one common nonzero source vertex count")
    nodes = {}
    last = source_node
    for name, values in maps.items():
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError("Paint values must be finite and in [0, 1]")
        node = graph.node("FDataflowCollectionAddScalarVertexPropertyNode", "Paint" + name,
                          Name=name, TargetGroup='(Name="Vertices")', OverrideType="ReplaceAll",
                          VertexWeights="(" + ",".join(format(v, ".9g") for v in values) + ")")
        graph.wire(last, node)
        nodes[name] = node
        last = node
    return last, nodes


def transfer_maps(graph, target_node, painted_source_node, names, threshold=0.,source_output="Collection"):
    """Transfer named source paints to a target collection and expose index lists."""
    last = target_node
    selections = {}
    for name in names:
        key = '(Attribute="' + name + '",Group="Vertices")'
        transfer = graph.node("FGeometryCollectionTransferVertexAttributeNode", "Transfer" + name,
                              AttributeKey=key)
        graph.wire(last, transfer)
        graph.wire(painted_source_node, transfer, output=source_output,input="FromCollection")
        indices = graph.node("FGeometryCollectionVertexScalarToVertexIndicesNode", name + "VertexIndices",
                             AttributeKey=key, SelectionThreshold=threshold)
        graph.wire(transfer, indices)
        selections[name] = indices
        last = transfer
    return last, selections
