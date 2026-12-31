"""Version-pinned public UE writer and ML ground-truth reader.

No installed-engine edits, object offsets, optimizer or OS input. The writer
is constructed in oversized owned opaque storage; only its public methods
access it. Public value arguments use the inspected Win64 container ABI.
"""

import ctypes
import hashlib
from pathlib import Path
import re

import numpy as np
import unreal

from emil_tutorial_interactive_assets import editor_only, file_record
from emil_tutorial_ml import _NativeTrainingAPI


HEADERS = {
    "Plugins/Runtime/GeometryCache/Source/GeometryCache/Public/GeometryCacheConstantTopologyWriter.h":
        "32c816d4f34a3f787bdabf045a76494f870259c747a032ce9f0b876a945cd44f",
    "Plugins/Runtime/GeometryCache/Source/GeometryCache/Private/GeometryCacheConstantTopologyWriter.cpp":
        "c5811012f23d441e6481e36b6eb70750478f9db1774d37fda2ad4980cc54074e",
    "Source/Runtime/Core/Public/Containers/ContainerAllocationPolicies.h":
        "b7f6fb8f4fc817183a990d329fd5ca316ed5997efa443170de547634dec2351e",
    "Plugins/Animation/MLDeformer/MLDeformerFramework/Source/MLDeformerFramework/Private/MLDeformerGeomCacheHelpers.cpp":
        "c02caeac2bc626ae745568a5d503712985ed9c3b46e7cce1346c4312e42b44bb",
}


class Config(ctypes.Structure):
    _fields_ = [("fps", ctypes.c_float), ("precision", ctypes.c_float), ("uv_bits", ctypes.c_uint32)]


class Array(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("num", ctypes.c_int32), ("capacity", ctypes.c_int32)]


class View(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("num", ctypes.c_int32)]


def require_cpu_mesh_buffers():
    # This pinned build's render-LOD converter asserted during a CPU read under
    # D3D11. The exact empty buffer is not localized. NullRHI export is verified;
    # render replay needs no such CPU conversion.
    if "-nullrhi" not in unreal.SystemLibrary.get_command_line().lower().split():
        raise RuntimeError("Prepare/read render LODs in the verified NullRHI session; use graphics only for replay")


class API(_NativeTrainingAPI):
    def __init__(self):
        super().__init__()
        engine = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir()))
        for name, digest in HEADERS.items():
            if hashlib.sha256((engine/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Revalidate the public native cache ABI after an engine change: "+name)
        if (ctypes.sizeof(Config), ctypes.sizeof(Array), ctypes.sizeof(View)) != (12, 16, 16):
            raise RuntimeError("Unexpected public cache argument ABI")
        try:
            self.dlls["core"]["?ArraySlackTrackInit@@YAXXZ"]
        except AttributeError:
            pass
        else:
            raise RuntimeError("Owned array moves require the inspected build with array-slack tracking disabled")
        self.dlls["cache"] = ctypes.PyDLL(str(engine/"Plugins/Runtime/GeometryCache/Binaries/Win64/UnrealEditor-GeometryCache.dll"))
        ptr = ctypes.c_void_p
        self.construct = self._function("cache", "??0FGeometryCacheConstantTopologyWriter@GeometryCacheHelpers@UE@@QEAA@AEAVUGeometryCache@@AEBUFConfig@012@@Z", None, [ptr, ptr, ctypes.POINTER(Config)])
        self.destroy = self._function("cache", "??1FGeometryCacheConstantTopologyWriter@GeometryCacheHelpers@UE@@QEAA@XZ", None, [ptr])
        self.add = self._function("cache", "?AddTrackWriterFromSkinnedAsset@GeometryCacheHelpers@UE@@YAHAEAVFGeometryCacheConstantTopologyWriter@12@AEBVUSkinnedAsset@@@Z", ctypes.c_int32, [ptr, ptr])
        self.track = self._function("cache", "?GetTrackWriter@FGeometryCacheConstantTopologyWriter@GeometryCacheHelpers@UE@@QEAAAEAUFTrackWriter@123@H@Z", ptr, [ptr, ctypes.c_int32])
        self.write = self._function("cache", "?WriteAndClose@FTrackWriter@FGeometryCacheConstantTopologyWriter@GeometryCacheHelpers@UE@@QEAA_NV?$TArrayView@V?$TArray@U?$TVector@M@Math@UE@@V?$TSizedDefaultAllocator@$0CA@@@@@H@@@Z", ctypes.c_bool, [ptr, View])
        self.count_imported = self._function("ml_runtime", "?ExtractNumImportedGeomCacheVertices@MLDeformer@UE@@YAHPEAVUGeometryCache@@@Z", ctypes.c_int32, [ptr])
        self.sample = self._function("ml_runtime", "?SampleGroundTruthPositionsAtFrame@UMLDeformerGeomCacheModel@@UEAAXHAEAV?$TArray@U?$TVector@M@Math@UE@@V?$TSizedDefaultAllocator@$0CA@@@@@@Z", None, [ptr, ctypes.c_int32, ctypes.POINTER(Array)])
        self.malloc = self._function("core", "?Malloc@FMemory@@SAPEAX_KI@Z", ptr, [ctypes.c_size_t, ctypes.c_uint32])
        self.free = self._function("core", "?Free@FMemory@@SAXPEAX@Z", None, [ptr])


def write_cache(template, mesh, frames, base_count, target, precision=.0005):
    """Write new tracks from corrected render positions and native import IDs."""
    editor_only()
    require_cpu_mesh_buffers()
    if not target.startswith("/Game/Generated/EmilTutorialRight/TutorialAlignedV3/"):
        raise RuntimeError("Write only an owned V3 cache")
    if unreal.EditorAssetLibrary.does_asset_exist(target):
        raise RuntimeError("Preserve an existing native geometry cache")
    frames = np.ascontiguousarray(frames, dtype=np.float32)
    if frames.ndim != 3 or frames.shape[2] != 3 or len(frames) < 2 or not np.isfinite(frames).all():
        raise RuntimeError("Expected finite frame/render-vertex/xyz positions")
    if not 1e-6 <= precision <= .01:
        raise RuntimeError("Choose an explicit bounded cache compression precision")
    dynamic = unreal.DynamicMesh()
    _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(mesh, dynamic,
        unreal.GeometryScriptCopyMeshFromAssetOptions(apply_build_settings=False),
        unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.RENDER_DATA, lod_index=0))
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS or dynamic.get_vertex_count() != frames.shape[1]:
        raise RuntimeError("Corrected positions do not cover the actual native render LOD")
    api = API()
    asset = unreal.EditorAssetLibrary.duplicate_asset(template.get_path_name(), target)
    if asset is None:
        raise RuntimeError("Cannot create a private native geometry cache")
    # Remove the template's importer/provenance: this cache has new native tracks.
    for prop, value in (("AssetImportData", "None"), ("AssetUserData", "()")):
        if not api.import_property(asset, prop, value):
            raise RuntimeError("Cannot clear copied template metadata: "+prop)
    if asset.get_editor_property("asset_import_data") is not None or asset.get_editor_property("asset_user_data"):
        raise RuntimeError("The new native cache retained its template provenance")
    storage = ctypes.create_string_buffer(4096+64)
    address = (ctypes.addressof(storage)+31)//16*16
    ctypes.memset(address-16, 0xA7, 16)
    ctypes.memset(address+4096, 0xC9, 16)
    arrays = (Array*len(frames))()
    config, constructed = Config(30., precision, 16), False
    try:
        api.construct(address, api.pointer(asset), ctypes.byref(config))
        constructed = True
        index = api.add(address, api.pointer(mesh))
        if index != 0:
            raise RuntimeError("Cannot initialize the native skinned-asset track")
        for array, frame in zip(arrays, frames):
            buffer = api.malloc(frame.nbytes, 16)
            if not buffer:
                raise RuntimeError("Cannot allocate a bounded native frame")
            array.data, array.num, array.capacity = buffer, len(frame), len(frame)
            ctypes.memmove(buffer, frame.ctypes.data, frame.nbytes)
        if not api.write(api.track(address, index), View(ctypes.addressof(arrays), len(arrays))):
            raise RuntimeError("Native writer rejected the corrected frames")
        if any(a.data or a.num or a.capacity for a in arrays):
            raise RuntimeError("Native writer did not consume its owned frame arrays")
    finally:
        for array in arrays:
            if array.data:
                api.free(array.data)
        if constructed:
            api.destroy(address)
    if ctypes.string_at(address-16, 16) != b'\xA7'*16 or ctypes.string_at(address+4096, 16) != b'\xC9'*16:
        raise RuntimeError("Native writer exceeded its inspected opaque storage bound")
    if api.count_imported(api.pointer(asset)) != base_count:
        raise RuntimeError("Native writer lost the actual source vertex IDs")
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Cannot save the corrected native geometry cache")
    return asset, {"asset":asset.get_path_name(), "record":file_record(asset), "frames":len(frames),
        "render_vertices":frames.shape[1], "base_vertices":base_count, "precision_cm":precision,
        "native_api":"FGeometryCacheConstantTopologyWriter", "engine_modified":False,
        "source_import_metadata_cleared":True, "native_source_vertex_ids_preserved":True}


def sample_ground_truth(cache, mesh, frames, base_count, output_info=None):
    """Read the engine's actual source-ID mapping, without editor or training."""
    editor_only()
    api = API()
    if any(not np.isfinite(track.get_editor_property("duration")) for track in cache.get_editor_property("tracks")):
        raise RuntimeError("Do not decode a cache with an invalid sample clock")
    if api.count_imported(api.pointer(cache)) != base_count:
        raise RuntimeError("Native cache source IDs do not cover the expected mesh")
    model = unreal.new_object(unreal.NeuralMorphModel)
    model.set_editor_property("skeletal_mesh", mesh)
    api.update_base_vertices(api.pointer(model))
    if int(api.property_text(model, "NumBaseMeshVerts")) != base_count:
        raise RuntimeError("Bounded native output must cover the actual source mesh")
    paths = re.findall(r"'([^']+)'", api.property_text(model, "VizSettings"))
    if len(paths) != 1:
        raise RuntimeError("Expected one native visualization settings object")
    viz = unreal.find_object(None, paths[0])
    if viz is None or viz.get_class().get_name() != "NeuralMorphModelVizSettings":
        raise RuntimeError("Unexpected native ground-truth settings class")
    if not api.import_property(viz, "GroundTruth", cache.get_path_name()):
        raise RuntimeError("Cannot assign the private ground truth")
    # The sampler sizes output from MeshDescription, while model base count
    # and native imported IDs use MaxImportVertex. A source may retain unused
    # vertices which were omitted from the imported/render mesh.
    source = unreal.DynamicMesh()
    _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(mesh, source,
        unreal.GeometryScriptCopyMeshFromAssetOptions(apply_build_settings=False),
        unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL, lod_index=0))
    source_count = source.get_vertex_count()
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS or not base_count <= source_count <= 2*base_count:
        raise RuntimeError("Cannot bound the native source-description output")
    # Let the public native function own/resize its TArray. Reset may change
    # capacity; treating a preallocated buffer as borrowed is not its contract.
    array, result = Array(), []
    try:
        for frame in frames:
            api.sample(api.pointer(model), int(frame), ctypes.byref(array))
            if not array.data or array.num != source_count or not source_count <= array.capacity <= 4*source_count:
                raise RuntimeError("Unexpected native ground-truth array: "+str({"num":array.num,"capacity":array.capacity,"expected":source_count}))
            values = np.ctypeslib.as_array(ctypes.cast(array.data, ctypes.POINTER(ctypes.c_float)), shape=(source_count*3,)).reshape(source_count, 3)
            if np.any(values[base_count:] != 0):
                raise RuntimeError("Extra native output is not unused zero padding")
            result.append(values[:base_count].copy())
    finally:
        if array.data:
            api.free(array.data)
    if output_info is not None:
        output_info.update(native_output_vertices=source_count, native_imported_vertices=base_count,
            unused_output_padding_vertices=source_count-base_count, unused_output_padding_exactly_zero=True)
    return np.asarray(result)
