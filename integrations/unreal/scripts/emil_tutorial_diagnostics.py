"""Audit native Flesh collections through Dataflow, without reading engine memory."""

import re
from pathlib import Path
import unreal
from emil_flesh import Graph


PREFIX = "MYO_FLESH_AUDIT_"
CUSTOM = "Dataflow_EStandardGroupNameEnum_Custom"


def animation_compatible(body, mesh_component):
    """Call the actual read-only native compatibility check, absent in Python.

    This public C++ export is checked against the installed 5.8.4 build by the
    existing bridge. Equal bone counts alone do not match TransformSource keys.
    """
    import ctypes
    from emil_tutorial_ml import _NativeTrainingAPI
    api = _NativeTrainingAPI()
    engine = Path(api.dlls["core"]._name).parents[2]
    api.dlls["flesh"] = ctypes.PyDLL(str(engine / "Plugins/Experimental/ChaosFlesh/Binaries/Win64/UnrealEditor-ChaosFleshEngine.dll"))
    check = api._function("flesh",
        "?IsSkeletalMeshAnimationCompatible@UDeformableTetrahedralComponent@@UEBA_NPEBVUSkeletalMeshComponent@@@Z",
        ctypes.c_bool, [ctypes.c_void_p, ctypes.c_void_p])
    interface_class = unreal.load_class(None, "/Script/DataflowSimulation.DataflowGeometryCachable")
    if interface_class is None:
        raise RuntimeError("The native Dataflow geometry-cache interface is unavailable")
    get_interface = api._function("objects",
        "?GetInterfaceAddress@UObjectBaseUtility@@QEAAPEAXPEAVUClass@@@Z",
        ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p])
    interface = get_interface(api.pointer(body), api.pointer(interface_class))
    if not interface:
        raise RuntimeError("The Flesh component does not implement the native cache interface")
    # The exported secondary-interface override expects the interface 'this'.
    # Resolve it through UObject; do not assume or hard-code its byte offset.
    return bool(check(interface, api.pointer(mesh_component)))


class _Snapshot:
    def __init__(self, flesh_path, root, name):
        self.name = name
        self.graph = Graph(root.rstrip("/")+"/Diagnostics", name, edit=True)
        self.source = self.graph.node("FGetFleshAssetDataflowNode", "Input", FleshAsset=flesh_path)
        self.last, self.output = self.source, "Output"
        self.attributes = {}
        self.keys = []
        self.text = None

    def attribute(self, group, attribute, output):
        key = (group, attribute)
        if key not in self.attributes:
            node = self.graph.node("FGetCollectionAttributeDataTypedDataflowNode", "Read"+group+attribute,
                GroupName=CUSTOM, CustomGroupName=group, AttrName=attribute)
            self.graph.wire(self.source, node, "Output")
            self.attributes[key] = node
        return self.attributes[key], output

    def emit(self, key, node, pin):
        g = self.graph
        convert = g.node("FStringAppendDataflowNode_v2", "Text"+key)
        g.wire(node, convert, pin, "Inputs[0]")
        prefix = g.node("FStringAppendDataflowNode", "Marker"+key, String1=PREFIX+key+"=")
        g.wire(convert, prefix, "String", "String2")
        line = g.node("FStringAppendDataflowNode", "Line"+key, String2="|")
        g.wire(prefix,line,"String","String1")
        if self.text is not None:
            join = g.node("FStringAppendDataflowNode", "Join"+key)
            g.wire(self.text,join,"String","String1")
            g.wire(line,join,"String","String2")
            self.text = join
        else:
            self.text = line
        self.keys.append(key)

    def _manifest(self):
        # Keep one collection copy. A collection for every scalar made diagnostic
        # graph caches exceed the guarded UE memory budget on the full arm.
        g = self.graph
        array = g.node("FDataflowConvertToArrayNode", "ManifestArray")
        g.wire(self.text,array,"String","Element")
        add = g.node("FAddCustomCollectionAttributeDataflowNode", "ManifestAttribute",
            GroupName=CUSTOM, CustomGroupName="TutorialDiagnostics", AttrName="Manifest",
            CustomAttributeType="Dataflow_CustomAttributeType_String", NumElements=1)
        g.wire(self.source,add,"Output")
        write = g.node("FSetCollectionAttributeDataTypedDataflowNode", "WriteManifest",
            GroupName=CUSTOM, CustomGroupName="TutorialDiagnostics", AttrName="Manifest")
        g.wire(add, write)
        g.wire(array, write, "Array", "StringAttributeData")
        self.last, self.output = write, "Collection"

    def size(self, key, node, pin):
        size = self.graph.node("FDataflowGetArraySizeNode", "Size"+key)
        self.graph.wire(node, size, pin, "Array")
        self.emit(key, size, "Size")

    def save(self):
        self._manifest()
        asset = self.graph.save(self.name, self.last)
        package = asset.get_path_name().split(".", 1)[0]
        if not package.startswith("/Game/"):
            raise RuntimeError("Diagnostic snapshot must be inside /Game")
        content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
        binary = (content/(package[len("/Game/"):]+".uasset")).read_bytes()
        # Empty string attributes are valid data (for example unset Geometry
        # GUIDs); retain their markers so they are not reported as missing.
        entries = re.findall(re.escape(PREFIX.encode("ascii"))+rb"([A-Za-z0-9_]+)=([^|\x00]*)", binary)
        values = {key.decode("ascii"):value.decode("ascii") for key,value in entries}
        missing = set(self.keys)-values.keys()
        if missing:
            raise RuntimeError("Native snapshot omitted diagnostics: "+str(sorted(missing)))
        return values, asset.get_path_name()


def audit(flesh_asset_path, root, name,details=False):
    """Return native topology, pin/mass statistics and per-geometry records.

    Only ignored diagnostic copies are saved. The supplied asset is read, never
    changed. This audits the rest collection; it does not prove solver response.
    """
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world():
        raise RuntimeError("End Play before creating diagnostic assets")
    name += "CompactV2"
    snapshot = _Snapshot(flesh_asset_path, root, name+"Counts")
    for group in ("Vertices", "Tetrahedral", "Geometry", "Transform", "PositionTargets", "MuscleActivation"):
        node = snapshot.graph.node("FGetNumElementsInCollectionGroupDataflowNode", "Count"+group,
            GroupName=CUSTOM, CustomGroupName=group)
        snapshot.graph.wire(snapshot.source, node, "Output")
        snapshot.emit("count_"+group, node, "NumElements")
    for group, attribute, label in (("Vertices", "Mass", "mass"),
                                    ("Vertices", "KinematicWeight", "kinematic"),
                                    ("PositionTargets", "Stiffness", "spring_stiffness")):
        node, pin = snapshot.attribute(group, attribute, "FloatAttributeData")
        snapshot.size(label+"_count", node, pin)
        for operation in ("Min", "Max", "Sum"):
            stat = snapshot.graph.node("FFloatArrayComputeStatisticsDataflowNode", label+operation,
                OperationName="Dataflow_EStatisticsOperationEnum_"+operation)
            snapshot.graph.wire(node, stat, pin, "FloatArray")
            snapshot.emit(label+"_"+operation.lower(), stat, "Value")
            if label=="kinematic" and operation!="Sum":
                snapshot.size(label+"_"+operation.lower()+"_indices", stat, "Indices")
    values, scalar_asset = snapshot.save()
    counts = {group:int(values["count_"+group]) for group in
              ("Vertices", "Tetrahedral", "Geometry", "Transform", "PositionTargets", "MuscleActivation")}
    stats = {}
    for label in ("mass", "kinematic", "spring_stiffness"):
        size = int(values[label+"_count"])
        stats[label] = {"count":size, **{operation:float(values[label+"_"+operation]) if size else None
                                       for operation in ("min", "max", "sum")}}
    kinematic = stats["kinematic"]
    # UE5.8 IsKinematicVertex checks equality to 1, rather than non-zero weight.
    pinned = int(values["kinematic_max_indices"]) if kinematic["max"]==1. else 0
    zero = int(values["kinematic_min_indices"]) if kinematic["min"]==0. else 0
    classified = kinematic["count"]==counts["Vertices"]
    result = {"asset":flesh_asset_path, "counts":counts, "statistics":stats,
        "pinned_particles":pinned if classified else None,
        "free_particles":counts["Vertices"]-pinned if classified else None,
        "zero_kinematic_weight_particles":zero,
        "scope":"native rest collection, KinematicWeight schema; not solver convergence or anatomy",
        "snapshots":[scalar_asset], "geometries":[]}
    if not details or not counts["Geometry"]:
        return result
    geometry = _Snapshot(flesh_asset_path, root, name+"Geometry")
    fields = ("VertexCount", "FaceCount", "TransformIndex")
    if counts["Tetrahedral"]:
        fields += ("TetrahedronCount",)
    for index in range(counts["Geometry"]):
        transform = None
        for attribute in fields:
            node, pin = geometry.attribute("Geometry", attribute, "Int32AttributeData")
            element = geometry.graph.node("FDataflowGetArrayElementNode", attribute+str(index), Index=index)
            geometry.graph.wire(node, element, pin, "Array")
            geometry.emit(str(index)+"_"+attribute, element, "Element")
            if attribute=="TransformIndex":
                transform = element
        names, pin = geometry.attribute("Transform", "BoneName", "StringAttributeData")
        element = geometry.graph.node("FDataflowGetArrayElementNode", "Name"+str(index))
        geometry.graph.wire(names, element, pin, "Array")
        geometry.graph.wire(transform, element, "Element", "Index")
        geometry.emit(str(index)+"_name", element, "Element")
    values, geometry_asset = geometry.save()
    result["snapshots"].append(geometry_asset)
    for index in range(counts["Geometry"]):
        result["geometries"].append({"index":index, "name":values[str(index)+"_name"],
            "TetrahedronCount":0,
            **{attribute:int(values[str(index)+"_"+attribute]) for attribute in fields}})
    return result
