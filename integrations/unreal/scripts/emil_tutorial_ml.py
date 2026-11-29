"""Native Neural Morph preparation/training without mouse, clipboard or focus changes.

UE 5.8's Model, VertexMap and BoneIncludeList properties are not exposed to
Python property access. ObjectIterator and bounded native property exports inspect
the objects. A version-checked bridge calls installed property/training APIs
that have no generated Python wrapper. No vertex map or training data is invented.
"""

import hashlib
import importlib.abc
import importlib.machinery
import itertools
import json
import math
import ctypes
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
import types

import unreal


ROOT = "/Game/Generated/EmilTutorialRight"
ASSET_NAME = "MLD_RightSkinImportedV1"
FRAME_START = 0
FRAME_END = 89


class _NativeTrainingAPI:
    """Typed calls to installed public UE5.8.4 Win64 exports, on the game thread.

    The only value layouts supplied by Python are FString/TArray<TCHAR> and
    FStringView from Core's public Containers headers. UObject/editor/model
    objects are opaque pointers obtained through native functions. No engine
    object offsets, vtable reads, property-flag changes or OS input are used.
    """
    class FString(ctypes.Structure):
        _fields_ = [("data", ctypes.c_void_p), ("num", ctypes.c_int32), ("capacity", ctypes.c_int32)]

    class FStringView(ctypes.Structure):
        _fields_ = [("data", ctypes.c_void_p), ("length", ctypes.c_int32)]

    def __init__(self):
        version = unreal.SystemLibrary.get_engine_version()
        if os.name != "nt" or not version.startswith("5.8.4-58902052"):
            raise RuntimeError("Native ML bridge is verified only for UE5.8.4 CL58902052 on Win64")
        if (ctypes.sizeof(ctypes.c_void_p), ctypes.sizeof(ctypes.c_wchar),
                ctypes.sizeof(self.FString), ctypes.sizeof(self.FStringView)) != (8, 2, 16, 16):
            raise RuntimeError("Public UE string ABI does not match this Python process")
        engine = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir()))
        plugins = engine/"Plugins/Animation/MLDeformer"
        self.dlls = {"core": ctypes.PyDLL(str(engine/"Binaries/Win64/UnrealEditor-Core.dll")),
            "objects": ctypes.PyDLL(str(engine/"Binaries/Win64/UnrealEditor-CoreUObject.dll")),
            "property": ctypes.PyDLL(str(engine/"Binaries/Win64/UnrealEditor-PropertyPath.dll")),
            "editor": ctypes.PyDLL(str(engine/"Binaries/Win64/UnrealEditor-UnrealEd.dll")),
            "ml": ctypes.PyDLL(str(plugins/"MLDeformerFramework/Binaries/Win64/UnrealEditor-MLDeformerFrameworkEditor.dll")),
            "ml_runtime": ctypes.PyDLL(str(plugins/"MLDeformerFramework/Binaries/Win64/UnrealEditor-MLDeformerFramework.dll")),
            "neural": ctypes.PyDLL(str(plugins/"NeuralMorphModel/Binaries/Win64/UnrealEditor-NeuralMorphModelEditor.dll"))}
        ptr, boolean = ctypes.c_void_p, ctypes.c_bool
        self.is_game_thread = self._function("core", "?IsInGameThread@@YA_NXZ", boolean, [])
        self.find = self._function("objects", "?StaticFindObject@@YAPEAVUObject@@PEAVUClass@@PEAV1@V?$TStringView@_W@@W4EFindObjectFlags@@@Z",
                                   ptr, [ptr, ptr, self.FStringView, ctypes.c_int32])
        self.set_text = self._function("property", "?SetPropertyValueFromString@PropertyPathHelpers@@YA_NPEAVUObject@@AEBVFString@@1I@Z",
                                       boolean, [ptr, ctypes.POINTER(self.FString), ctypes.POINTER(self.FString), ctypes.c_uint32])
        self.get_text = self._function("property", "?GetPropertyValueAsString@PropertyPathHelpers@@YA_NPEAVUObject@@AEBVFString@@AEAV3@I@Z",
                                       boolean, [ptr, ctypes.POINTER(self.FString), ctypes.POINTER(self.FString), ctypes.c_uint32])
        self.empty_string = self._function("core", "?Empty@FString@@QEAAXXZ", None, [ctypes.POINTER(self.FString)])
        self.find_editor = self._function("editor", "?FindEditorForAsset@UAssetEditorSubsystem@@QEAAPEAVIAssetEditorInstance@@PEAVUObject@@_N@Z",
                                          ptr, [ptr, ptr, boolean])
        self.ready = self._function("ml", "?IsTrainButtonEnabled@FMLDeformerEditorToolkit@MLDeformer@UE@@QEBA_NXZ", boolean, [ptr])
        self.train = self._function("ml", "?Train@FMLDeformerEditorToolkit@MLDeformer@UE@@QEAA_N_N@Z", boolean, [ptr, boolean])
        self.get_editor_model = self._function("ml", "?GetEditorModel@UMLDeformerTrainingModel@@IEBAPEAVFMLDeformerEditorModel@MLDeformer@UE@@XZ", ptr, [ptr])
        self.init_trainer = self._function("neural", "?Init@UNeuralMorphTrainingModel@@UEAAXPEAVFMLDeformerEditorModel@MLDeformer@UE@@@Z", None, [ptr, ptr])
        self.update_inputs = self._function("ml", "?UpdateEditorInputInfo@FMLDeformerEditorModel@MLDeformer@UE@@QEAAXXZ", None, [ptr])
        self.init_input_info = self._function("ml", "?InitInputInfo@FMLDeformerEditorModel@MLDeformer@UE@@UEAAXPEAVUMLDeformerInputInfo@@@Z",
                                             None, [ptr, ptr])
        self.update_base_vertices = self._function("ml_runtime", "?UpdateNumBaseMeshVertices@UMLDeformerModel@@UEAAXXZ",
                                                  None, [ptr])
        self.generate_masks = self._function("neural", "?GenerateBoneMaskInfos@FNeuralMorphEditorModel@NeuralMorphModel@UE@@QEAAXH@Z", None, [ptr, ctypes.c_int32])
        self.rebuild_masks = self._function("neural", "?RebuildEditorMaskInfo@FNeuralMorphEditorModel@NeuralMorphModel@UE@@QEAAXXZ", None, [ptr])
        self.update_ready = self._function("neural", "?UpdateIsReadyForTrainingState@FNeuralMorphEditorModel@NeuralMorphModel@UE@@UEAAXXZ", None, [ptr])
        if not self.is_game_thread():
            raise RuntimeError("Native ML calls must run on Unreal's game thread")

    def _function(self, module, name, result, args):
        function = self.dlls[module][name]  # GetProcAddress for an exact exported symbol.
        function.restype, function.argtypes = result, args
        return function

    def _string(self, value, view=False):
        encoded = value.encode("utf-16-le")
        buffer = ctypes.create_string_buffer(encoded+b"\0\0")
        length = len(encoded)//2
        data = ctypes.cast(buffer, ctypes.c_void_p)
        record = self.FStringView(data, length) if view else self.FString(data, length+1, length+1)
        return record, buffer  # Borrowed buffers remain alive through every call.

    def pointer(self, obj):
        class_name, class_buffer = self._string(obj.get_class().get_path_name(), view=True)
        object_name, object_buffer = self._string(obj.get_path_name(), view=True)
        cls = self.find(None, None, class_name, 0)
        result = self.find(cls, None, object_name, 1) if cls else None
        if not result:
            raise RuntimeError("Native StaticFindObject could not resolve exact object: "+obj.get_path_name())
        return result

    def import_property(self, obj, name, value):
        path, path_buffer = self._string(name)
        text, text_buffer = self._string(value)
        return bool(self.set_text(self.pointer(obj), ctypes.byref(path), ctypes.byref(text), 0))

    def property_text(self, obj, name, max_characters=1000000):
        if not 1<=max_characters<=8000000:
            raise ValueError("Native property text requires a bounded character count")
        path, path_buffer = self._string(name)
        output = self.FString()
        try:
            if not self.get_text(self.pointer(obj), ctypes.byref(path), ctypes.byref(output), 0):
                raise RuntimeError("Native property text export failed: "+name)
            if not 0 <= output.num <= max_characters or output.num > output.capacity:
                raise RuntimeError("Unexpected native FString output size")
            return ctypes.wstring_at(output.data, max(0, output.num-1)) if output.data else ""
        finally:
            # Native FString::Empty uses this build's actual allocator/slack
            # tracking configuration. Python never frees native allocations.
            self.empty_string(ctypes.byref(output))

    def toolkit(self, asset):
        subsystem = unreal.get_editor_subsystem(unreal.AssetEditorSubsystem)
        result = self.find_editor(self.pointer(subsystem), self.pointer(asset), False)
        if not result:
            raise RuntimeError("The stock ML Deformer editor was not initialized")
        # Source first-base chain: FMLDeformerEditorToolkit ->
        # FPersonaAssetEditorToolkit -> FWorkflowCentricApplication ->
        # FAssetEditorToolkit -> IAssetEditorInstance. No pointer adjustment is
        # required by Win64's primary-base ABI for this verified hierarchy.
        return result


def _isolated_ml_desktop():
    """Require the isolated desktop before creating any native editor windows."""
    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentThreadId.restype = ctypes.c_uint32
    user.GetThreadDesktop.argtypes, user.GetThreadDesktop.restype = [ctypes.c_uint32], ctypes.c_void_p
    user.GetUserObjectInformationW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                              ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    desktop = user.GetThreadDesktop(kernel.GetCurrentThreadId())
    name, required = ctypes.create_unicode_buffer(512), ctypes.c_uint32()
    if not user.GetUserObjectInformationW(desktop, 2, name, ctypes.sizeof(name), ctypes.byref(required)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not name.value.startswith("CodexSandboxDesktop"):
        raise RuntimeError("Background ML editor windows require the isolated Codex desktop")
    return name.value


def _native_training_context():
    # The uclass callbacks outlive runpy's request namespace. A tiny Python
    # module retains only paths and native pointers until this request finishes.
    key = "_myo_emil_native_training_context"
    context = sys.modules.get(key)
    if context is None:
        context = types.ModuleType(key)
        context.editor_models = {}
        sys.modules[key] = context
    if not hasattr(context, "prepared_assets"):
        context.prepared_assets = {}
    return context


def _register_native_trainer():
    # Native TrainModel uses GetDerivedClasses(..., false). Do not register a
    # competing direct child: the installed stock Python UClass remains selected.
    # The training_helpers callback captures its initialized editor context.
    _install_bounded_training_hook()
    return unreal.NeuralMorphTrainingModel


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_journal_update(**values):
    active = getattr(_native_training_context(), "active_training", None)
    if active:
        active["report"].update(values)
        active["journal"].write_text(json.dumps(active["report"], indent=2), encoding="utf-8")


class _TrainingReloadLoader(importlib.abc.Loader):
    def __init__(self, loader, name):
        self.loader, self.name = loader, name

    def create_module(self, spec):
        creator = getattr(self.loader, "create_module", None)
        return creator(spec) if creator else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        if self.name == "mldeformer.morph_helpers":
            module.extract_morph_targets = _bounded_extract_morph_targets
        elif self.name == "mldeformer.training_helpers":
            original = module.update_training_device_list

            def update_training_device_list(training_model):
                api = _NativeTrainingAPI()
                context = _native_training_context()
                context.editor_models[training_model.get_model().get_path_name()] = api.get_editor_model(api.pointer(training_model))
                context.stock_trainer_class = training_model.get_class()
                return original(training_model)

            module.update_training_device_list = update_training_device_list
        elif self.name == "nmm_shared":
            original = module.train

            def train(training_model, create_network_function):
                context = _native_training_context()
                if getattr(context, "probe_training_entry", False):
                    context.probe_result = {"callback_invoked": True,
                        "trainer_class": training_model.get_class().get_path_name(),
                        "installed_trainer_module": module.__file__,
                        "bounded_transfer_installed": sys.modules["mldeformer.morph_helpers"].extract_morph_targets is _bounded_extract_morph_targets,
                        "optimizer_started": False}
                    return 5  # Explicit diagnostic failure code, before sampling/optimizer.
                _training_journal_update(project_transfer_hook_invoked=True,
                    actual_trainer_class=training_model.get_class().get_path_name(),
                    delta_transfer="float32 memoryview iterator -> reflected TArray<float>, no giant Python list")
                resume = getattr(_native_training_context(), "resume_checkpoint", None)
                if not resume:
                    # Enforce this on the actual callback as well: the stock
                    # toolkit clears its editor-model flag after a successful
                    # run, while the training directory is shared by assets.
                    training_model.set_needs_resampling(True)
                    if not training_model.get_needs_resampling():
                        raise RuntimeError("Fresh native training requires resampled inputs/outputs")
                    _training_journal_update(native_resampling_requested=True)
                result = (_resume_native_export(training_model, create_network_function, resume)
                          if resume else original(training_model, create_network_function))
                _training_journal_update(official_python_training_result=int(result))
                return result

            module.train = train
            module._myo_bounded_transfer = True


class _TrainingReloadFinder(importlib.abc.MetaPathFinder):
    """Delegate installed Epic modules, replacing only their float marshalling."""
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in ("nmm_shared", "mldeformer.morph_helpers", "mldeformer.training_helpers"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if not spec or not spec.loader:
            raise ImportError("Cannot resolve installed Epic training source: "+fullname)
        spec.loader = _TrainingReloadLoader(spec.loader, fullname)
        return spec


def _install_bounded_training_hook():
    context = _native_training_context()
    # Queue requests use runpy and get new function objects. Replace the old
    # request's finder so subsequent reloads call this exact checked version.
    previous = getattr(context, "reload_finder", None)
    if previous in sys.meta_path:
        sys.meta_path.remove(previous)
    context.reload_finder = _TrainingReloadFinder()
    sys.meta_path.insert(0, context.reload_finder)
    # A stock trainer reloads these modules itself. Reload explicitly as well so
    # the bounded hook is verified before native Train can start an optimizer.
    import importlib
    import nmm_shared
    importlib.reload(nmm_shared)
    if not getattr(nmm_shared, "_myo_bounded_transfer", False):
        raise RuntimeError("Project bounded transfer hook was not installed")
    import mldeformer.morph_helpers
    if mldeformer.morph_helpers.extract_morph_targets is not _bounded_extract_morph_targets:
        raise RuntimeError("Installed trainer reload did not retain bounded morph transfer")


def validate_float_transfer(root=ROOT):
    """Compare tiny actual native buffers with Epic's list route, bit for bit."""
    _editor_only()
    _isolated_ml_desktop()
    api = _NativeTrainingAPI()
    import numpy as np
    import torch
    mean = torch.tensor([-0.5, 0.25, 0., 1., -2., 4.], dtype=torch.float32)
    morph = torch.arange(-6, 6, dtype=torch.float32).reshape(6, 2)*0.125
    std = torch.tensor([1., 2., 0.5, 4., 1., 2.], dtype=torch.float32)
    matrix = morph*std.unsqueeze(dim=-1)
    stock = mean.numpy().tolist()
    stock.extend(matrix.T.flatten().numpy().tolist())
    bounded = np.concatenate((mean.numpy(), matrix.T.flatten().numpy()))
    readings = []
    for name, values in (("MLD_FloatTransferListAudit", stock),
                          ("MLD_FloatTransferArrayAudit", memoryview(bounded))):
        asset = _create(root, name)
        model = _model(asset)
        # First verify the owned FString return/free ABI on a scalar.
        int(api.property_text(model, "NumBaseMeshVerts"))
        model.set_morph_target_delta_floats(values)
        native = api.property_text(model, "MorphTargetDeltas")
        numbers = re.findall(r"[XYZ]=([-+0-9.eE]+)", native)
        result = np.asarray([float(value) for value in numbers], dtype=np.float32)
        if result.shape != bounded.shape or not np.array_equal(result.view(np.uint32), bounded.view(np.uint32)):
            raise RuntimeError("Native float32 morph delta bits/order differ: "+name)
        readings.append({"asset": asset.get_path_name(), "native_vectors": len(result)//3,
                         "native_delta_float32_sha256": hashlib.sha256(result.tobytes()).hexdigest()})
        model.set_morph_target_delta_floats([])  # The diagnostic contains no trained model.
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    report = {"ok": True, "float_count": int(bounded.size), "dtype": str(bounded.dtype),
              "native_list_and_float32_view_bitwise_equal": True, "mean_then_transposed_morph_order": True,
              "native_readings": readings, "engine": unreal.SystemLibrary.get_engine_version(),
              "conversion_source": "PyWrapperArray.cpp CastPyObject: length, native Resize, iterator; no PySequence_Fast"}
    _native_training_context().float_transfer_validation = report
    return report


def _probe_stock_training_entry(asset, editor_model):
    context = _native_training_context()
    cls = getattr(context, "stock_trainer_class", None)
    if cls is None or "NeuralMorphPythonTrainingModel" not in cls.get_path_name():
        raise RuntimeError("The installed stock Python trainer was not captured")
    trainer_type = unreal.get_type_from_class(cls)
    trainer = unreal.new_object(trainer_type)
    api = _NativeTrainingAPI()
    api.init_trainer(api.pointer(trainer), editor_model)
    context.probe_training_entry, context.probe_result = True, None
    try:
        result = trainer.train()  # Actual stock UFUNCTION -> reloaded installed Python -> scoped project hook.
    finally:
        context.probe_training_entry = False
    if result != 5 or not context.probe_result or not context.probe_result["bounded_transfer_installed"]:
        raise RuntimeError("Actual native stock callback did not enter the bounded project hook")
    return context.probe_result


def _network_configuration(training_model, network):
    model = training_model.get_model()
    if model.mode == unreal.NeuralMorphMode.GLOBAL:
        return {"model_mode":1,"num_vertices":training_model.get_number_sample_deltas(),
                "num_inputs":int(network.input_mean.numel()),
                "num_morph_targets":int(model.global_num_morph_targets),
                "num_bones":training_model.get_number_sample_transforms(),
                "num_curves":training_model.get_number_sample_curves(),
                "num_hidden_layers":int(model.global_num_hidden_layers),
                "num_units_per_hidden_layer":int(model.global_num_neurons_per_layer),
                "feature_groups":[]}
    if model.mode != unreal.NeuralMorphMode.LOCAL:
        raise RuntimeError("Tutorial checkpoints require a native Local or Global model")
    groups = network.feature_groups.detach().cpu().tolist() if network.feature_groups is not None else []
    return {"num_vertices": training_model.get_number_sample_deltas(),
            "num_inputs": int(network.input_mean.numel()),
            "num_morph_targets": int(model.local_num_morph_targets_per_bone),
            "num_bones": training_model.get_number_sample_transforms(),
            "num_curves": training_model.get_number_sample_curves(),
            "num_hidden_layers": int(model.local_num_hidden_layers),
            "num_units_per_hidden_layer": int(model.local_num_neurons_per_layer),
            "feature_groups": groups}


def _write_official_network(training_model, network, configuration, filename):
    import nmm_shared
    mode = configuration.get("model_mode",0)  # Existing Local checkpoint schema stays unchanged.
    if mode not in (0,1):
        raise RuntimeError("Unsupported native Neural Morph checkpoint mode")
    nmm_shared.save_neural_morph_network(network=network, filename=str(filename),
        model_mode=mode, num_inputs=configuration["num_inputs"],
        num_outputs=configuration["num_morph_targets"]*(configuration["num_bones"] if mode==0 else 1),
        num_hidden_layers=configuration["num_hidden_layers"],
        num_units_per_hidden_layer=configuration["num_units_per_hidden_layer"],
        num_morphs_per_bone=configuration["num_morph_targets"] if mode==0 else 0,
        num_bones=configuration["num_bones"], num_curves=configuration["num_curves"],
        num_floats_per_curve=6 if mode==0 else 1, inputs_mean=network.input_mean,
        inputs_std=network.input_std, groups=configuration["feature_groups"])


def _checkpoint_before_export(training_model, network, deltas, inputs, training_set, dataset):
    import numpy as np
    import torch
    import mldeformer.training_helpers
    active = getattr(_native_training_context(), "active_training", None)
    if not active:
        raise RuntimeError("Bounded export requires its tracked native training journal")
    directory = active["checkpoint"]
    directory.mkdir(parents=True, exist_ok=True)
    configuration = _network_configuration(training_model, network)
    metadata = {"stage": "post_optimizer_before_native_export", "configuration": configuration,
                "provenance": active["provenance"], "float_count": int(deltas.size),
                "delta_dtype": str(deltas.dtype), "delta_order": "mean first, then (morph_tensor*std[:,None]).T.flatten()",
                "train_indices": list(getattr(training_set, "indices", range(len(training_set))))}
    np.save(directory/"deltas.npy", deltas, allow_pickle=False)
    np.save(directory/"inputs.npy", np.asarray(inputs), allow_pickle=False)
    # State dict and normalization are actual trained tensors. Masks are stored
    # explicitly because Epic's unsqueezed mask tensor is not a registered buffer.
    state = {name: tensor.detach().cpu() for name, tensor in network.state_dict().items()}
    torch.save({"state_dict": state,
        "input_mean": network.input_mean.detach().cpu(), "input_std": network.input_std.detach().cpu(),
        "output_mean": network.output_mean.detach().cpu(), "output_std": network.output_std.detach().cpu(),
        "morph_target_masks": network.morph_target_masks.detach().cpu()
            if getattr(network,"morph_target_masks",None) is not None else None},
        directory/"network-state.pt")
    del state
    shutil.copyfile(dataset.outputs.filename, directory/"outputs.bin")
    _write_official_network(training_model, network, configuration, directory/"NeuralMorphModel.nmn")
    metadata["files"] = {name: {"bytes": (directory/name).stat().st_size,
                               "sha256": _sha256_file(directory/name)} for name in
                         ("deltas.npy", "inputs.npy", "network-state.pt", "outputs.bin", "NeuralMorphModel.nmn")}
    (directory/"checkpoint.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    native_dir = Path(mldeformer.training_helpers.get_training_dir(training_model))
    native_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(directory/"NeuralMorphModel.nmn", native_dir/"NeuralMorphModel.nmn")
    _training_journal_update(checkpoint=str(directory/"checkpoint.json"), checkpoint_complete=True,
                            native_network_written_before_delta_export=True)


def _bounded_extract_morph_targets(morph_tensor, training_model, output_mean, output_std,
                                   network, inputs, training_set, dataset):
    import numpy as np
    import mldeformer.morph_helpers
    with unreal.ScopedSlowTask(2, "Extracting Morph Targets") as task:
        task.make_dialog(False)
        # Identical Epic tensor multiplication and flatten order. Only the final
        # Pythonfloat-list representation is replaced by a contiguous float32 array.
        matrix = morph_tensor*output_std.unsqueeze(dim=-1)
        task.enter_progress_frame(1)
        deltas = np.concatenate((output_mean.cpu().detach().numpy(),
                                 matrix.T.flatten().cpu().detach().numpy()))
        if deltas.dtype != np.float32 or not deltas.flags.c_contiguous:
            raise RuntimeError("Expected native float32 contiguous morph deltas")
        _checkpoint_before_export(training_model, network, deltas, inputs, training_set, dataset)
        # UE's float converter rejects numpy.float32 scalars. A float32
        # memoryview yields one ordinary Python float at a time, without a list.
        training_model.get_model().set_morph_target_delta_floats(memoryview(deltas))
        task.enter_progress_frame(1)
    del deltas, matrix
    # Keep the installed Epic helper, including its exact 1.05 bound scaling.
    mldeformer.morph_helpers.save_morphs_minmax_weights(training_model, network, inputs, training_set, dataset)


def _resume_native_export(training_model, create_network_function, checkpoint):
    import numpy as np
    import torch
    import mldeformer.training_helpers
    import mldeformer.morph_helpers
    directory = Path(checkpoint).parent
    metadata = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    active = _native_training_context().active_training
    if metadata["provenance"] != active["provenance"]:
        raise RuntimeError("Checkpoint model/input/source hashes do not match the current native training asset")
    for name, details in metadata["files"].items():
        if _sha256_file(directory/name) != details["sha256"]:
            raise RuntimeError("Checkpoint file changed: "+name)
    configuration = metadata["configuration"]
    current_mode = 0 if training_model.get_model().mode==unreal.NeuralMorphMode.LOCAL else 1
    if configuration.get("model_mode",0)!=current_mode:
        raise RuntimeError("Checkpoint Local/Global mode differs from the current native training model")
    state = torch.load(directory/"network-state.pt", map_location="cpu", weights_only=True)
    override=active.get("resume_device")
    device=override if override is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    if override is not None and override!="cpu":
        raise RuntimeError("Only the explicitly scoped CPU native-export override is supported")
    constructor = {key:value for key,value in configuration.items() if key not in ("num_curves","model_mode")}
    network = create_network_function(**constructor, device=device,
        input_mean=state["input_mean"].to(device), input_std=state["input_std"].to(device),
        output_mean=state["output_mean"].to(device), output_std=state["output_std"].to(device), morph_target_masks=None)
    network.load_state_dict(state["state_dict"])
    if current_mode==0:
        network.morph_target_masks = state["morph_target_masks"].to(device) if state["morph_target_masks"] is not None else None
    elif state["morph_target_masks"] is not None:
        raise RuntimeError("A Global checkpoint must not contain Local morph masks")
    del state
    inputs = np.load(directory/"inputs.npy", mmap_mode="r", allow_pickle=False)
    outputs = np.memmap(directory/"outputs.bin", dtype=np.float32, mode="r",
                        shape=(len(inputs), configuration["num_vertices"]*3))
    dataset = mldeformer.training_helpers.TensorUploadDataset(inputs, outputs, device)
    training_set = torch.utils.data.Subset(dataset, metadata["train_indices"])
    deltas = np.load(directory/"deltas.npy", mmap_mode="r", allow_pickle=False)
    training_model.get_model().set_morph_target_delta_floats(memoryview(deltas))
    mldeformer.morph_helpers.save_morphs_minmax_weights(training_model, network, inputs, training_set, dataset)
    native_network=Path(mldeformer.training_helpers.get_training_dir(training_model))/"NeuralMorphModel.nmn"
    _write_official_network(training_model,network,configuration,native_network)
    if override is not None:
        if _sha256_file(native_network)!=metadata["files"]["NeuralMorphModel.nmn"]["sha256"]:
            raise RuntimeError("CPU export changed the learned official Neural Morph network bytes")
        _training_journal_update(export_device="cpu",optimizer_state_loaded=False,
            native_network_bytewise_checkpoint_equal=True,learned_weights_or_deltas_changed=False)
    _training_journal_update(optimizer_rerun=False, resumed_export_from=str(checkpoint))
    return 0


def _editor_only():
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End PIE before preparing or inspecting ML training assets")
    return editor.get_editor_world()


def _load(value, cls):
    asset = unreal.load_asset(value) if isinstance(value, str) else value
    if not isinstance(asset, cls):
        raise RuntimeError(f"Expected {cls.__name__}: {value}")
    return asset


def _model(asset):
    # The native factory calls Init on this exact owned subobject.
    models = [obj for obj in unreal.ObjectIterator(unreal.MLDeformerModel)
              if obj.get_outer() == asset]
    if len(models) != 1 or not isinstance(models[0], unreal.NeuralMorphModel):
        raise RuntimeError("Asset must contain one factory-initialized NeuralMorphModel")
    return models[0]


def _create(root, name):
    if not root.startswith("/Game/") or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("Use a /Game root and a simple generated asset name")
    path = root.rstrip("/") + "/ML/" + name
    asset = unreal.load_asset(path)
    if asset is None:
        asset = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, root.rstrip("/") + "/ML", unreal.MLDeformerAsset,
            unreal.MLDeformerFactory())
    return _load(asset, unreal.MLDeformerAsset)


def _bone_names(mesh):
    modifier = unreal.SkeletonModifier()
    if not modifier.set_skeletal_mesh(mesh):
        raise RuntimeError("Could not read the skin reference skeleton")
    return [str(name) for name in modifier.get_all_bone_names()]


def _ml_material(material, root, records):
    directory = root.rstrip("/")+"/ML/Materials/"
    source_path = material.get_path_name()
    changed = False
    if source_path.startswith(directory):
        result = material
    else:
        suffix = hashlib.sha256(source_path.encode()).hexdigest()[:8]
        path = directory+material.get_name()+"_ML_"+suffix
        result = unreal.load_asset(path)
        if result is None:
            result = unreal.EditorAssetLibrary.duplicate_asset(source_path, path)
            changed = True
        if result is None:
            raise RuntimeError("Cannot duplicate skin material: "+source_path)
        if changed:
            unreal.EditorAssetLibrary.set_metadata_tag(result, "MyoMLMaterialSource", source_path)
    if isinstance(result, unreal.Material):
        if not result.get_editor_property("used_with_morph_targets"):
            result.set_editor_property("used_with_morph_targets", True)
            unreal.MaterialEditingLibrary.recompile_material(result)
            changed = True
    elif isinstance(result, unreal.MaterialInstanceConstant):
        parent = result.get_editor_property("parent")
        if parent is None:
            raise RuntimeError("Skin material instance has no parent")
        copied_parent = _ml_material(parent, root, records)
        if copied_parent != parent:
            unreal.MaterialEditingLibrary.set_material_instance_parent(result, copied_parent)
            unreal.MaterialEditingLibrary.update_material_instance(result)
            changed = True
    else:
        raise RuntimeError("Expected a persistent Material or MaterialInstanceConstant")
    if changed:
        unreal.EditorAssetLibrary.save_loaded_asset(result, only_if_is_dirty=False)
    records[source_path] = result.get_path_name()
    return result


def _interactive_imported_role(mesh):
    """Recognize only the three independently verified InteractiveV1 imports."""
    if mesh is None:
        return None
    package = mesh.get_path_name().split(".",1)[0]
    directory = ROOT+"/InteractiveV1/"
    for role in ("Muscles","Fat","Skin"):
        if package==directory+"SK_Right"+role+"ImportedV1":
            tags = {name:unreal.EditorAssetLibrary.get_metadata_tag(mesh,name) for name in (
                "MyoInteractiveRole","MyoRoundtripVerified","MyoSourceAsset",
                "MyoSourceUAssetSHA256","MyoInteractiveSourceParts","MyoInteractivePointCount")}
            if (tags["MyoInteractiveRole"]!=role or tags["MyoRoundtripVerified"]!="True"
                    or not tags["MyoSourceAsset"] or not tags["MyoSourceUAssetSHA256"]
                    or tags["MyoInteractiveSourceParts"]!="1"
                    or not tags["MyoInteractivePointCount"].isdigit()
                    or int(tags["MyoInteractivePointCount"])<1):
                raise RuntimeError("Interactive native import is missing its verified source/point contract")
            return role
    return None


def prepare_rendering(asset_path, root=ROOT, training_device=None):
    """Set native preview/runtime graphs and clone shared skin materials before enabling morphs."""
    _editor_only()
    asset = _load(asset_path, unreal.MLDeformerAsset)
    model = _model(asset)
    skin = model.get_editor_property("skeletal_mesh")
    interactive = root.rstrip("/")==ROOT+"/InteractiveV1"
    allowed = (_interactive_imported_role(skin) is not None if interactive else
               skin is not None and skin.get_path_name().startswith(root.rstrip("/")+"/SK_RightSkinImported"))
    if not allowed:
        raise RuntimeError("Rendering preparation only edits the generated imported skin")
    from emil_tutorial_ml_view import GRAPH
    graph = _load(GRAPH, unreal.MeshDeformer)
    materials = list(skin.get_editor_property("materials"))
    records = {}
    for slot in materials:
        original = slot.get_editor_property("material_interface")
        if original:
            slot.set_editor_property("material_interface", _ml_material(original, root, records))
    skin.set_editor_property("materials", materials)
    skin.set_editor_property("default_mesh_deformer", graph)
    # VizSettings' base class has no generated Python wrapper in this build.
    settings = unreal.find_object(model, "VizSettings")
    if settings is None:
        raise RuntimeError("Native Neural Morph visualization settings were not initialized")
    settings.set_editor_property("DeformerGraph", graph)
    if training_device:
        # Native training_helpers matches this against torch.cuda.get_device_name.
        # A CUDA device index string such as cuda:0 is not the expected value.
        model.set_editor_property("training_device", training_device)
    for value in (skin, asset):
        if not unreal.EditorAssetLibrary.save_loaded_asset(value, only_if_is_dirty=False):
            raise RuntimeError("Cannot save ML rendering preparation: "+value.get_path_name())
    return {"asset": asset.get_path_name(), "skin": skin.get_path_name(),
            "native_default_mesh_deformer": graph.get_path_name(),
            "native_visualization_deformer": settings.get_editor_property("DeformerGraph").get_path_name(),
            "generated_materials": records, "training_device": str(model.get_editor_property("training_device")),
            "original_shared_materials_modified": False}


def inspect(asset_path):
    """Return actual native configuration and explicitly incomplete cache mapping evidence."""
    _editor_only()
    asset = _load(asset_path, unreal.MLDeformerAsset)
    model = _model(asset)
    api = _NativeTrainingAPI()
    # Whole-model T3D includes editor mask subobjects (253MB for this crop).
    # Public native property text exports copy only the inspected fields.
    large_fat_map = (asset.get_path_name().split(".",1)[0] in {
        ROOT+"/InteractiveV1/ML/MLD_ImportMapFatV1", ROOT+"/InteractiveV1/ML/MLD_FatV1",
        ROOT+"/InteractiveV2/ML/MLD_FatV2"}
        and model.get_editor_property("skeletal_mesh").get_path_name().split(".",1)[0]
            ==ROOT+"/InteractiveV1/SK_RightFatImportedV1")
    native = {name: (api.property_text(model,name,8000000) if large_fat_map and name=="VertexMap"
                     else api.property_text(model,name)) for name in (
        "VertexMap", "BoneIncludeList", "CurveIncludeList", "NumBaseMeshVerts", "NumTargetMeshVerts", "NeuralMorphNetwork")}
    vertex_map = [int(value) for value in re.findall(r"-?\d+", native["VertexMap"])]
    complete = True  # One native property export supplies the complete TArray.
    bone_names = [quoted or plain.strip() for quoted, plain in
                  re.findall(r'BoneName=(?:"([^"]*)"|([^,)]+))', native["BoneIncludeList"])]
    curve_names = [quoted or plain.strip() for quoted, plain in
                   re.findall(r'CurveName=(?:"([^"]*)"|([^,)]+))', native["CurveIncludeList"])]
    inputs = []
    for entry in model.get_editor_property("training_input_anims"):
        cache = entry.get_editor_property("geometry_cache")
        animation = entry.get_editor_property("anim_sequence")
        cache_soft_path = re.search(r'GeometryCache="([^"]*)"', entry.export_text())
        inputs.append({
            "animation": animation.get_path_name() if animation else None,
            "geometry_cache": cache.get_path_name() if cache else None,
            "geometry_cache_soft_path": cache_soft_path.group(1) if cache_soft_path else None,
            "enabled": bool(entry.get_editor_property("enabled")),
            "use_custom_range": bool(entry.get_editor_property("use_custom_range")),
            "start_frame": int(entry.get_editor_property("start_frame")),
            "end_frame": int(entry.get_editor_property("end_frame")),
            "tracks": [{"name": track.get_name(),
                        "duration_s": float(track.get_editor_property("duration"))}
                       for track in cache.get_editor_property("tracks")] if cache else [],
        })
    mesh = model.get_editor_property("skeletal_mesh")
    result = {
        "asset": asset.get_path_name(), "model": model.get_path_name(),
        "skin_mesh": mesh.get_path_name() if mesh else None,
        "mode": str(model.get_editor_property("mode")),
        "skinning_mode": str(model.get_editor_property("skinning_mode")),
        "num_iterations": int(model.get_editor_property("num_iterations")),
        "training_device": str(model.get_editor_property("training_device")),
        "max_training_frames": int(model.get_editor_property("max_training_frames")),
        "input_bones": bone_names, "input_bone_count": len(bone_names),
        "input_curves": curve_names, "input_curve_count": len(curve_names),
        "native_bone_masks_enabled": bool(model.get_editor_property("enable_bone_masks")),
        "training_inputs": inputs,
        "mesh_to_import_vertex_map": {
            "source": "UMLDeformerModel::PreSave -> InitVertexMap -> LOD0.MeshToImportVertexMap",
            "count": len(vertex_map), "complete_text_export": complete,
            "min": min(vertex_map) if vertex_map else None,
            "max": max(vertex_map) if vertex_map else None,
            "unique_imported_vertices": len(set(vertex_map)),
            "nonnegative": all(value >= 0 for value in vertex_map),
            "sha256_of_csv_indices": hashlib.sha256(
                ",".join(map(str, vertex_map)).encode()).hexdigest() if vertex_map else None,
        },
        "cached_native_base_vertices": int(native["NumBaseMeshVerts"]),
        "cached_native_target_vertices": int(native["NumTargetMeshVerts"]),
        "native_network_present": native["NeuralMorphNetwork"] != "None",
        "native_property_export": "PropertyPathHelpers::GetPropertyValueAsString (six properties only)",
        "cache_correspondence_verified": False,
        "training_started_by_helper": False,
        "ready_for_training": None,
        "required_native_editor_checks": [
            "Geometry Cache ImportedVertexNumbers exist (Store Imported Vertex Numbers)",
            "LOD0 MeshDescription has SourceGeometryParts with matching cache track names/counts",
            "Native ML Deformer editor finds nonempty mesh mappings and enables Train Model",
        ],
    }
    blockers = []
    if not vertex_map:
        blockers.append("LOD0 MeshToImportVertexMap is empty; do not train this derived mesh")
    elif not complete or min(vertex_map) < 0:
        blockers.append("Native vertex-map diagnostic is incomplete or has negative indices")
    if not bone_names:
        blockers.append("No explicit bone inputs; UE5.8 InitInputInfo does not expand an empty list")
    if not inputs or any(entry["enabled"] and (not entry["geometry_cache"] or not entry["tracks"])
                         for entry in inputs):
        blockers.append("Enabled training inputs need a loadable, saved Geometry Cache with tracks")
    result["blockers"] = blockers
    if blockers:
        result["ready_for_training"] = False
    return result


def inspect_mesh(skin_mesh_path, root=ROOT, name="MLD_RightSkinMappingAudit"):
    """Save a native untrained diagnostic asset to obtain the real LOD0 import map."""
    _editor_only()
    mesh = _load(skin_mesh_path, unreal.SkeletalMesh)
    asset = _create(root, name)
    model = _model(asset)
    model.set_editor_property("skeletal_mesh", mesh)
    # A freshly factory-created model starts with a zero cached count.
    # PreSave initializes its VertexMap, but only PostLoad/editor initialization
    # normally refreshes this cache. Use the public native reader on this owned
    # audit model; it derives the count from LOD0.MaxImportVertex, not a guess.
    api = _NativeTrainingAPI()
    api.update_base_vertices(api.pointer(model))
    # PreSave refreshes VertexMap from the actual imported LOD; never write it.
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Could not save native vertex-map diagnostic asset")
    return inspect(asset)


def prepare(skin_mesh_path, animation_path, geometry_cache_path, root=ROOT,
            name=ASSET_NAME, bone_names=None, num_iterations=20000, frame_start=0, frame_end=None):
    """Prepare genuine pose inputs over the cache's inclusive native frame range."""
    _editor_only()
    mesh = _load(skin_mesh_path, unreal.SkeletalMesh)
    animation = _load(animation_path, unreal.AnimSequence)
    cache = _load(geometry_cache_path, unreal.GeometryCache)
    if not list(cache.get_editor_property("tracks")):
        raise RuntimeError("The native Geometry Cache has no tracks")
    if num_iterations < 20000:
        raise ValueError("Use at least20000 iterations; a separate training smoke is not final training")
    available = _bone_names(mesh)
    names = available if bone_names is None else list(bone_names)
    if not names or len(names) != len(set(names)) or set(names) - set(available):
        raise ValueError("Bone inputs must be unique names from the skin reference skeleton")
    asset = _create(root, name)
    model = _model(asset)
    model.set_editor_property("skeletal_mesh", mesh)
    if bone_names is None:
        api = _NativeTrainingAPI()
        api.update_base_vertices(api.pointer(model))
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
        names = relevant_skin_bones(mesh, asset)["input_bones"]
    first = int(frame_start)
    last = int(cache.get_editor_property("end_frame")) if frame_end is None else int(frame_end)
    if first < cache.get_editor_property("start_frame") or last > cache.get_editor_property("end_frame") or last < first:
        raise ValueError("Training frame range must be inside the actual native Geometry Cache")
    entry = unreal.MLDeformerGeomCacheTrainingInputAnim()
    entry.set_editor_property("anim_sequence", animation)
    entry.set_editor_property("geometry_cache", cache)
    entry.set_editor_property("enabled", True)
    entry.set_editor_property("use_custom_range", True)
    entry.set_editor_property("start_frame", first)
    entry.set_editor_property("end_frame", last)
    model.set_editor_property("training_input_anims", [entry])
    model.set_editor_property("num_iterations", int(num_iterations))
    refs = []
    for bone_name in names:
        reference = unreal.BoneReference()
        reference.set_editor_property("bone_name", unreal.Name(bone_name))
        refs.append(reference.export_text())
    if not _NativeTrainingAPI().import_property(model, "BoneIncludeList", "("+",".join(refs)+")"):
        raise RuntimeError("Could not import native bone inputs")
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Could not save native Neural Morph training asset")
    rendering = prepare_rendering(asset, root) if (mesh.get_name().startswith("SK_RightSkinImported")
        or root.rstrip("/")==ROOT+"/InteractiveV1" and _interactive_imported_role(mesh)) else None
    result = inspect(asset)
    if rendering:
        result["rendering"] = rendering
    if result["input_bones"] != names:
        raise RuntimeError("Prepared native bone input order differs")
    result["bone_input_status"] = "native_list_verified"
    result["frame_range"] = [first, last]
    result["bone_selection"] = "actual weighted bones and ancestors" if bone_names is None else "explicit selection"
    result["iterations_note"] = "UE5.8 default5000; explicitly20000+ for this training preparation"
    return result


def _interactive_model_paths():
    return {ROOT+"/InteractiveV"+str(version)+"/ML/MLD_"+role+"V"+str(version)
            for version in (1, 2) for role in ("Muscles", "Fat", "Skin")}


def set_bones_native(asset_path, bone_names=None, curve_names=None):
    """Import real native bone references without clipboard, mouse or editor SET."""
    _editor_only()
    api = _NativeTrainingAPI()
    desktop = _isolated_ml_desktop()
    asset = _load(asset_path, unreal.MLDeformerAsset)
    interactive_path = asset.get_path_name().split(".",1)[0]
    allowed_interactive = interactive_path in _interactive_model_paths()
    if not asset.get_path_name().startswith(ROOT+"/ML/") and not allowed_interactive:
        raise RuntimeError("Native bone preparation is restricted to generated tutorial ML assets")
    model = _model(asset)
    mesh = model.get_editor_property("skeletal_mesh")
    available = _bone_names(mesh)
    names = available if bone_names is None else list(bone_names)
    if not names or len(names) != len(set(names)) or set(names)-set(available):
        raise ValueError("Bone inputs must be unique names from the skin reference skeleton")
    # Reopening later initializes fresh editor input/mask state from this list.
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    unreal.get_editor_subsystem(unreal.AssetEditorSubsystem).close_all_editors_for_asset(asset)
    _native_training_context().prepared_assets.pop(asset.get_path_name(), None)
    unreal.SystemLibrary.collect_garbage()
    refs = []
    for name in names:
        ref = unreal.BoneReference()
        ref.set_editor_property("bone_name", unreal.Name(name))
        refs.append(ref.export_text())
    if not api.import_property(model, "BoneIncludeList", "("+",".join(refs)+")"):
        raise RuntimeError("Native PropertyPathHelpers could not import BoneIncludeList")
    if curve_names is not None:
        curve_names = list(curve_names)
        if len(curve_names) != len(set(curve_names)) or any(
                not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in curve_names):
            raise ValueError("Use unique native tutorial animation curve names")
        # The actual native property is TArray<FMLDeformerCurveReference>;
        # ImportText constructs those native structs, each with FName CurveName.
        refs = ["(CurveName="+json.dumps(name)+")" for name in curve_names]
        if not api.import_property(model, "CurveIncludeList", "("+",".join(refs)+")"):
            raise RuntimeError("Native PropertyPathHelpers could not import CurveIncludeList")
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Could not persist native input bones")
    report = inspect(asset)
    if report["input_bones"] != names:
        raise RuntimeError("Native bone import failed exact native-property order verification")
    if curve_names is not None and report["input_curves"] != curve_names:
        raise RuntimeError("Native animation curve import failed exact name/order verification")
    report.update(native_bone_order_verified=True, bone_input_status="native_list_verified",
                  native_property_api="PropertyPathHelpers::SetPropertyValueFromString",
                  isolated_desktop=desktop, training_started=False)
    return report


def relevant_skin_bones(skin_mesh_path=ROOT+"/SK_RightSkinImportedV1",
                        model_path=ROOT+"/ML/MLD_RightSkinImportedV1"):
    """Read actual nonzero skin influences and ancestors; do not modify any asset."""
    _editor_only()
    mesh = _load(skin_mesh_path, unreal.SkeletalMesh)
    dynamic = unreal.DynamicMesh()
    _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        mesh, dynamic, unreal.GeometryScriptCopyMeshFromAssetOptions(apply_build_settings=False,
            request_tangents=False, use_build_scale=False),
        unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL, lod_index=0))
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError("Cannot inspect the skin's native source LOD")
    dynamic.compact_mesh()
    _, information = dynamic.get_all_bones_info()
    bones = {int(bone.index): bone for bone in information}
    weighted = set()
    for vertex in range(dynamic.get_vertex_count()):
        _, weights, valid = dynamic.get_vertex_bone_weights(vertex)
        if not valid:
            raise RuntimeError("Skin contains a vertex without valid native weights")
        weighted.update(int(weight.bone_index) for weight in weights if weight.weight > 0.)
    selected = set(weighted)
    for index in list(weighted):
        parent = int(bones[index].parent_index)
        while parent >= 0:
            selected.add(parent)
            parent = int(bones[parent].parent_index)
    ordered = [str(bones[index].name) for index in sorted(selected)]
    model_asset = _load(model_path, unreal.MLDeformerAsset)
    model = _model(model_asset)
    if model.get_editor_property("skeletal_mesh") != mesh:
        raise RuntimeError("The estimation model uses a different skin")
    data = unreal.EditorAssetLibrary.find_asset_data(model_asset.get_path_name())
    vertices = int(data.get_tag_value(unreal.Name("MLDeformer.NumBaseMeshVerts")) or 0)
    per_bone = int(model.get_editor_property("local_num_morph_targets_per_bone"))
    if vertices <= 0:
        raise RuntimeError("Initialize/save the native ML model's base-vertex count first")
    byte_count = (len(ordered)*per_bone+1)*vertices*3*4
    full_bytes = (len(bones)*per_bone+1)*vertices*3*4
    return {"skin_mesh": mesh.get_path_name(), "source_vertices_scanned": dynamic.get_vertex_count(),
            "full_skeleton_bones": len(bones),
            "weighted_bones": [str(bones[index].name) for index in sorted(weighted)],
            "weighted_bone_count": len(weighted), "input_bones": ordered,
            "input_bone_count": len(ordered), "native_training_vertices": vertices,
            "morph_targets_per_bone": per_bone, "basis_morph_targets": len(ordered)*per_bone,
            "stored_morph_targets_including_mean": len(ordered)*per_bone+1,
            "morph_matrix_float32_bytes": byte_count, "morph_matrix_mib": byte_count/(1024**2),
            "full_skeleton_matrix_mib": full_bytes/(1024**2),
            "asset_modified": False, "rule": "Every strictly positive source skin weight plus all ancestors"}


def _training_ranges(model):
    ranges = []
    for index, entry in enumerate(model.get_editor_property("training_input_anims")):
        if not entry.get_editor_property("enabled"):
            continue
        if not entry.get_editor_property("use_custom_range"):
            raise RuntimeError("Tutorial inputs require explicit inclusive native frame ranges")
        first, last = int(entry.get_editor_property("start_frame")), int(entry.get_editor_property("end_frame"))
        cache = entry.get_editor_property("geometry_cache")
        animation = entry.get_editor_property("anim_sequence")
        if not animation or not cache or first < 0 or last < first:
            raise RuntimeError("Invalid native tutorial training range")
        if first < cache.get_editor_property("start_frame") or last > cache.get_editor_property("end_frame"):
            raise RuntimeError("Training range exceeds its native Geometry Cache frames")
        ranges.append({"entry": index, "animation": animation.get_path_name(),
                       "geometry_cache": cache.get_path_name(), "start_frame": first,
                       "end_frame": last, "samples": last-first+1})
    if not ranges:
        raise RuntimeError("No enabled native tutorial training inputs")
    return ranges


def prepare_curve_training(curve_animation_path, curve_geometry_cache_path,
                           curve_name="BicepsActivation", root=ROOT, name="MLD_RightSkinCurvesV1",
                           pose_asset_path=None):
    """Add the native11-state curve clip to the separate saved pose baseline."""
    _editor_only()
    _isolated_ml_desktop()
    baseline = _load(pose_asset_path or root+"/ML/"+ASSET_NAME, unreal.MLDeformerAsset)
    original = _model(baseline)
    data = unreal.EditorAssetLibrary.find_asset_data(baseline.get_path_name())
    if data.get_tag_value(unreal.Name("MLDeformer.IsTrained")) != "True":
        raise RuntimeError("Keep a saved, trained pose baseline before preparing the curve model")
    if name == baseline.get_name() or not name.startswith("MLD_RightSkinCurve"):
        raise ValueError("Use a separate generated curve model; preserve the pose baseline")
    animation = _load(curve_animation_path, unreal.AnimSequence)
    cache = _load(curve_geometry_cache_path, unreal.GeometryCache)
    if not hasattr(unreal, "AnimationLibrary"):
        unreal.load_module("AnimationBlueprintLibrary")
    available = list(map(str, unreal.AnimationLibrary.get_animation_curve_names(animation, unreal.RawCurveTrackTypes.RCT_FLOAT)))
    if curve_name not in available:
        raise RuntimeError("The native sampling animation does not contain its requested curve")
    first, last = int(cache.get_editor_property("start_frame")), int(cache.get_editor_property("end_frame"))
    # AnimationLibrary.GetNumFrames returns sampled keys minus one, i.e. the
    # last valid sample index. The native tutorial curve animation has11 keys.
    if (first, last) != (0, 10) or unreal.AnimationLibrary.get_num_frames(animation) < last:
        raise RuntimeError("Expected the converged native11-state tutorial curve cache/animation")
    api = _NativeTrainingAPI()
    before = _sha256_file((Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))/
                           baseline.get_path_name().split(".")[0][len("/Game/"):]).with_suffix(".uasset"))
    names = [quoted or plain.strip() for quoted, plain in
             re.findall(r'BoneName=(?:"([^"]*)"|([^,)]+))', api.property_text(original, "BoneIncludeList"))]
    asset = _create(root, name)
    model = _model(asset)
    model.set_editor_property("skeletal_mesh", original.get_editor_property("skeletal_mesh"))
    for prop in ("mode", "skinning_mode", "num_iterations", "training_device", "max_training_frames",
                 "local_num_morph_targets_per_bone", "local_num_hidden_layers", "local_num_neurons_per_layer",
                 "enable_bone_masks", "batch_size", "learning_rate", "regularization_factor", "smooth_loss_beta"):
        model.set_editor_property(prop, original.get_editor_property(prop))
    entries = list(original.get_editor_property("training_input_anims"))
    if len(entries) != 1 or _training_ranges(original)[0]["samples"] not in (90, 91):
        raise RuntimeError("Expected the native90-frame V1 or91-frame V2 pose baseline")
    entry = unreal.MLDeformerGeomCacheTrainingInputAnim()
    for prop, value in {"anim_sequence": animation, "geometry_cache": cache, "enabled": True,
                        "use_custom_range": True, "start_frame": first, "end_frame": last}.items():
        entry.set_editor_property(prop, value)
    model.set_editor_property("training_input_anims", entries+[entry])
    # The already trained imported skin/materials are shared read-only. Set only
    # this new model's owned preview settings, not the SkeletalMesh defaults.
    settings = unreal.find_object(model, "VizSettings")
    from emil_tutorial_ml_view import GRAPH
    settings.set_editor_property("DeformerGraph", _load(GRAPH, unreal.MeshDeformer))
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    result = set_bones_native(asset, names, [curve_name])
    result["training_ranges"] = _training_ranges(model)
    result["expected_native_samples"] = sum(item["samples"] for item in result["training_ranges"])
    result["basis_morph_targets"] = (len(names)+1)*int(model.local_num_morph_targets_per_bone)
    result["generalization_scope"] = "Source pose samples at curve0 plus11 reference-pose curve samples; untested pose/activation combinations"
    result["native_mask_default_preserved"] = bool(model.enable_bone_masks) == bool(original.enable_bone_masks)
    after = _sha256_file((Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))/
                          baseline.get_path_name().split(".")[0][len("/Game/"):]).with_suffix(".uasset"))
    if before != after:
        raise RuntimeError("Pose baseline package changed during separate curve model preparation")
    return result


def prepare_native_training(asset_path, empty_world=False, bone_names=None, curve_names=None):
    """Initialize the stock editor/model/masks on the isolated desktop, without UI input."""
    asset = _load(asset_path, unreal.MLDeformerAsset)
    model = _model(asset)
    mesh = model.get_editor_property("skeletal_mesh")
    if not mesh or (not mesh.get_path_name().startswith(ROOT+"/SK_RightSkinImported")
                    and _interactive_imported_role(mesh) is None):
        raise RuntimeError("Train only the verified native imported skin, not the GeometryScript source")
    source = _load(unreal.EditorAssetLibrary.get_metadata_tag(mesh, "MyoSourceAsset"), unreal.SkeletalMesh)
    _reuse_imported_skin(source, mesh)
    if bone_names is None:
        current = _NativeTrainingAPI().property_text(model, "BoneIncludeList")
        parsed = re.findall(r'BoneName=(?:"([^"]*)"|([^,)]+))', current)
        bone_names = [quoted or plain.strip() for quoted, plain in parsed]
        if not bone_names:
            bone_names = relevant_skin_bones(mesh, asset)["input_bones"]
    imported = set_bones_native(asset_path, bone_names, curve_names)
    if empty_world:
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        if not world.get_path_name().startswith((ROOT+"/", "/Temp/")):
            raise RuntimeError("Only the generated tutorial or temporary world can be released for training")
        world = None
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        unreal.SystemLibrary.collect_garbage()
    asset = _load(asset_path, unreal.MLDeformerAsset)
    model = _model(asset)
    api = _NativeTrainingAPI()
    trainer_class = _register_native_trainer()
    context = _native_training_context()
    context.editor_models.pop(model.get_path_name(), None)
    if not unreal.get_editor_subsystem(unreal.AssetEditorSubsystem).open_editor_for_assets([asset]):
        raise RuntimeError("Could not initialize the native ML Deformer editor")
    editor_model = context.editor_models.pop(model.get_path_name(), None)
    if not editor_model:
        raise RuntimeError("The native initialized trainer did not expose its editor-model context")
    api.update_inputs(editor_model)
    if model.get_editor_property("mode") == unreal.NeuralMorphMode.LOCAL:
        # Match the native Add Bones handler's default hierarchy depth and
        # rebuild both the persistent mask infos and editor input mask buffer.
        api.generate_masks(editor_model, 2)  # SNeuralMorphInputWidget.h: HierarchyDepth = 2.
        api.rebuild_masks(editor_model)
    api.update_ready(editor_model)
    probe = unreal.new_object(trainer_class)
    api.init_trainer(api.pointer(probe), editor_model)
    # The stock trainer uses one shared NeuralMorphModel directory. A new
    # pose/curve entry list must regenerate it even when older arrays exist.
    # This reflected native method updates the initialized editor-model flag.
    probe.set_needs_resampling(True)
    if not probe.get_needs_resampling():
        raise RuntimeError("Native training did not accept explicit input/output resampling")
    counts = {"bones": probe.get_number_sample_transforms(),
              "curves": probe.get_number_sample_curves(),
              "vertices": probe.get_number_sample_deltas(), "frames": probe.num_samples()}
    ranges = _training_ranges(model)
    expected_samples = sum(item["samples"] for item in ranges)
    if (counts["bones"] != len(imported["input_bones"]) or
            counts["curves"] != len(imported["input_curves"]) or counts["frames"] != expected_samples):
        raise RuntimeError("Native trainer inputs do not match their verified bones/curves/inclusive frame ranges")
    # Populate a transient value through Epic's actual input initializer, then
    # check the component overload, which checks all required curve metadata.
    # Do not replace the model's persistent trained InputInfo during preflight.
    information_class = unreal.load_class(None, "/Script/MLDeformerFramework.MLDeformerInputInfo")
    if information_class is None:
        raise RuntimeError("The native ML Deformer InputInfo class is unavailable")
    information = unreal.new_object(information_class)
    if information.get_class() != information_class:
        raise RuntimeError("Could not construct the actual native InputInfo diagnostic")
    api.init_input_info(editor_model, api.pointer(information))
    skin_component = unreal.new_object(unreal.SkeletalMeshComponent)
    skin_component.set_skeletal_mesh_asset(mesh)
    api.dlls["ml_runtime"] = ctypes.PyDLL(str(Path(api.dlls["ml"]._name).with_name("UnrealEditor-MLDeformerFramework.dll")))
    compatible = api._function("ml_runtime", "?IsCompatible@UMLDeformerInputInfo@@UEBA_NPEBVUSkeletalMeshComponent@@@Z",
                               ctypes.c_bool, [ctypes.c_void_p, ctypes.c_void_p])
    input_compatible = bool(compatible(api.pointer(information), api.pointer(skin_component)))
    native_curve_names = api.property_text(information, "CurveNames")
    # Native array property text may omit the outer array parentheses; curve
    # identifiers are restricted to this ASCII-name grammar by set_bones_native.
    curve_names_read = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", native_curve_names)
    if (not input_compatible or curve_names_read != imported["input_curves"] or
            mesh.get_path_name() not in api.property_text(information, "SkeletalMesh")):
        raise RuntimeError("Native initialized input bones/curves are incompatible with the actual skin component")
    ready = bool(api.ready(api.toolkit(asset)))
    callback_probe = _probe_stock_training_entry(asset, editor_model)
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    report = {"asset": asset.get_path_name(), "native_bone_order_verified": True,
            "input_bones": imported["input_bones"],
            "input_curves": imported["input_curves"], "training_ranges": ranges,
            "vertex_map_sha256": imported["mesh_to_import_vertex_map"]["sha256_of_csv_indices"],
            "native_training_data": counts, "native_masks_initialized": True,
            "native_resampling_requested": True,
            "native_input_component_compatible": input_compatible,
            "native_input_curve_names": native_curve_names,
            "native_bone_masks_enabled": bool(model.get_editor_property("enable_bone_masks")),
            "stock_training_callback_probe": callback_probe,
            "ready_for_training": ready, "training_started": False,
            "desktop": imported["isolated_desktop"], "os_input_used": False}
    if model.get_editor_property("mode")==unreal.NeuralMorphMode.GLOBAL:
        report.update(native_masks_initialized=False,native_masks_not_required=True)
    context.prepared_assets[asset.get_path_name()] = {"toolkit": api.toolkit(asset),
                                                   "editor_model": editor_model, "report": report}
    return report


def _training_provenance(asset, prepared):
    model = _model(asset)
    sources = {"skin": model.get_editor_property("skeletal_mesh")}
    for index, entry in enumerate(model.get_editor_property("training_input_anims")):
        sources[f"animation{index}"] = entry.get_editor_property("anim_sequence")
        sources[f"cache{index}"] = entry.get_editor_property("geometry_cache")
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    source_files = {}
    for key, value in sources.items():
        if not value or not value.get_path_name().startswith("/Game/"):
            raise RuntimeError("Checkpoint requires saved /Game training source assets")
        filename = (content/value.get_path_name().split(".")[0][len("/Game/"):]).with_suffix(".uasset")
        source_files[key] = {"asset": value.get_path_name(), "sha256": _sha256_file(filename)}
    settings = {key: str(model.get_editor_property(key)) for key in (
        "mode", "num_iterations", "local_num_morph_targets_per_bone", "local_num_hidden_layers",
        "local_num_neurons_per_layer", "enable_bone_masks", "batch_size", "learning_rate",
        "regularization_factor", "smooth_loss_beta", "training_device", "skinning_mode")}
    if model.get_editor_property("mode")==unreal.NeuralMorphMode.GLOBAL:
        settings.update({key:str(model.get_editor_property(key)) for key in (
            "global_num_morph_targets","global_num_hidden_layers","global_num_neurons_per_layer")})
    ranges = _training_ranges(model)
    result = {"engine": unreal.SystemLibrary.get_engine_version(), "asset": asset.get_path_name(),
            "input_bones": prepared["input_bones"], "vertex_map_sha256": prepared["vertex_map_sha256"],
            "native_training_data": prepared["native_training_data"],
            "frame_range": [ranges[0]["start_frame"], ranges[0]["end_frame"]] if len(ranges) == 1 else None,
            "settings": settings, "source_files": source_files}
    # Keep the already written pose checkpoint's identity stable. Mixed-input
    # checkpoints also include every source range and the actual curve order.
    if len(ranges) > 1 or prepared.get("input_curves"):
        result.update(training_ranges=ranges, input_curves=prepared.get("input_curves", []))
    return result


def train_native(asset_path, bone_names=None, resume_checkpoint=None,resume_device=None):
    """Run the complete stock Train(true) pipeline; never send window/input events."""
    asset = _load(asset_path, unreal.MLDeformerAsset)
    if resume_device is not None:
        expected_checkpoint=Path(__file__).resolve().parents[3]/"data/epic/emil/tutorial-right/ml-checkpoints/20261129T072837Z/checkpoint.json"
        if (resume_device!="cpu" or not resume_checkpoint or Path(resume_checkpoint).resolve()!=expected_checkpoint.resolve()
                or asset.get_path_name().split(".",1)[0]!=ROOT+"/InteractiveV1/ML/MLD_FatV1"):
            raise RuntimeError("CPU export is restricted to the exact saved completed Fat checkpoint")
    api = _NativeTrainingAPI()
    _isolated_ml_desktop()
    _install_bounded_training_hook()
    context = _native_training_context()
    if not getattr(context, "float_transfer_validation", {}).get("ok"):
        raise RuntimeError("Run validate_float_transfer on owned diagnostic assets before training")
    previous = _native_training_context().prepared_assets.get(asset.get_path_name())
    try:
        live_toolkit = api.toolkit(asset)
    except RuntimeError:
        live_toolkit = None
    if (previous and live_toolkit == previous["toolkit"] and api.ready(live_toolkit)
            and (bone_names is None or list(bone_names) == previous["report"]["input_bones"])):
        prepared = previous["report"]
    else:
        prepared = prepare_native_training(asset_path, empty_world=True, bone_names=bone_names)
    if not prepared["ready_for_training"]:
        raise RuntimeError("Native ML editor reports that training inputs are not ready")
    model = _model(asset)
    output = Path(__file__).resolve().parents[3]/"data/epic/emil/tutorial-right"
    output.mkdir(parents=True, exist_ok=True)
    journal = output/("ml-training.json" if asset.get_name() == ASSET_NAME else "ml-training-"+asset.get_name()+".json")
    provenance = _training_provenance(asset, prepared)
    if resume_checkpoint:
        metadata = json.loads(Path(resume_checkpoint).read_text(encoding="utf-8"))
        if metadata["provenance"] != provenance:
            raise RuntimeError("Checkpoint source hashes/settings differ; native training was not started")
        for name, details in metadata["files"].items():
            if _sha256_file(Path(resume_checkpoint).parent/name) != details["sha256"]:
                raise RuntimeError("Checkpoint file changed before native export: "+name)
    checkpoint = (Path(resume_checkpoint).parent if resume_checkpoint else
                  output/"ml-checkpoints"/time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    started = time.monotonic()
    report = {**prepared, "status": "running", "training_started": True,
              "engine": unreal.SystemLibrary.get_engine_version(),
              "num_iterations": int(model.get_editor_property("num_iterations")),
              "training_device": str(model.get_editor_property("training_device")),
              "native_training_api": "FMLDeformerEditorToolkit::Train(true)",
              "checkpoint_directory": str(checkpoint),
              "float_transfer_validation": context.float_transfer_validation,
              "engine_log": str(Path(SESSION_OUTPUT)/"engine.log") if "SESSION_OUTPUT" in globals() else None}
    journal.write_text(json.dumps(report, indent=2), encoding="utf-8")
    context.active_training = {"journal": journal, "report": report, "checkpoint": checkpoint,
                               "provenance": provenance}
    if resume_device is not None:
        context.active_training["resume_device"]=resume_device
        report.update(export_device=resume_device,optimizer_rerun=False)
    context.resume_checkpoint = resume_checkpoint
    # Native bool Train(bool bSuppressDialogs) includes pre-training, sampling,
    # official Python/PyTorch training, result import, morph generation and UI
    # refresh. This is the same path as the toolbar action, with no OS input.
    try:
        succeeded = bool(api.train(api.toolkit(asset), True))
        if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
            raise RuntimeError("Native training finished but its ML asset could not be saved")
        data = unreal.EditorAssetLibrary.find_asset_data(asset.get_path_name())
        tags = {key: data.get_tag_value(unreal.Name(key)) for key in (
            "MLDeformer.IsTrained", "MLDeformer.MorphModel.NumMorphTargets",
            "MLDeformer.Trained.NumBones", "MLDeformer.Trained.NumCurves",
            "MLDeformer.Trained.NumBaseMeshVertices")}
        if not succeeded or tags["MLDeformer.IsTrained"] != "True" or int(tags["MLDeformer.MorphModel.NumMorphTargets"] or 0) <= 0:
            raise RuntimeError("Native training did not produce a trained network and generated morph targets")
        for tag,key in (("MLDeformer.Trained.NumBones", "bones"),
                        ("MLDeformer.Trained.NumCurves", "curves"),
                        ("MLDeformer.Trained.NumBaseMeshVertices", "vertices")):
            if int(tags[tag] or 0) != prepared["native_training_data"][key]:
                raise RuntimeError("Saved trained input identity differs from native preflight: "+tag)
        report.update(status="complete", trained=True, native_asset_tags=tags)
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        report["elapsed_s"] = time.monotonic()-started
        journal.write_text(json.dumps(report, indent=2), encoding="utf-8")
        context.active_training, context.resume_checkpoint = None, None
    return report


def close_native_editors():
    """Close only owned ML training toolkits before a later editor shutdown.

    Do not issue QUIT_EDITOR in this callback: Slate must release the training
    preview scene while the engine world is still healthy. Submit any shutdown
    in a separate, later queue request after this action returns.
    """
    world = _editor_only()
    _isolated_ml_desktop()
    context = _native_training_context()
    if world is None or getattr(context, "active_training", None):
        raise RuntimeError("Close generated ML editors after training and PIE, while the editor world is alive")

    def owned_path(value):
        path = str(value).split(":", 1)[0]
        package, separator, name = path.rpartition(".")
        if (separator and re.fullmatch(r"MLD_Right[A-Za-z0-9_]*", name) and
                package == ROOT+"/ML/"+name):
            return path
        if separator and package in _interactive_model_paths():
            return path
        return None

    paths = set()
    for directory in (ROOT+"/ML",ROOT+"/InteractiveV1/ML",ROOT+"/InteractiveV2/ML"):
        for data in unreal.AssetRegistryHelpers.get_asset_registry().get_assets_by_path(directory, recursive=False):
            if str(data.asset_class_path.asset_name) == "MLDeformerAsset":
                path = owned_path(str(data.package_name)+"."+str(data.asset_name))
                if path: paths.add(path)
    for key in list(context.prepared_assets)+list(context.editor_models):
        path = owned_path(key)
        if path: paths.add(path)
    api = _NativeTrainingAPI()
    subsystem = unreal.get_editor_subsystem(unreal.AssetEditorSubsystem)
    subsystem_pointer = api.pointer(subsystem)
    closed, released, loaded = [], [], []
    for path in sorted(paths):
        # An unloaded model cannot own an open editor. Do not load large assets
        # merely to close them, and never close unrelated source/model editors.
        asset = unreal.find_object(None, path)
        if isinstance(asset, unreal.MLDeformerAsset):
            loaded.append(path)
            if api.find_editor(subsystem_pointer, api.pointer(asset), False):
                count = int(subsystem.close_all_editors_for_asset(asset))
                closed.append({"asset": path, "close_requests": count})
        if context.prepared_assets.pop(path, None) is not None:
            released.append(path)
        for key in list(context.editor_models):
            if owned_path(key) == path:
                context.editor_models.pop(key, None)
                released.append(key)
    return {"closed_owned_editors": closed, "loaded_owned_assets": loaded,
            "released_native_contexts": released, "quit_issued": False,
            "requires_later_slate_callback_before_quit": True,
            "asset_or_geometry_written": False, "unrelated_editors_closed": False}


def trim_native_allocator():
    """One documented game-thread FMemory::Trim(true); no GC or training changes."""
    api = _NativeTrainingAPI()
    _isolated_ml_desktop()

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("page_faults", ctypes.c_uint32)]+[
            (name, ctypes.c_size_t) for name in ("peak_working_set", "working_set", "peak_paged",
             "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]

    def private_bytes():
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.private)

    before = private_bytes()
    trim = api._function("core", "?Trim@FMemory@@SAX_N@Z", None, [ctypes.c_bool])
    trim(True)
    return {"native_api": "FMemory::Trim(true)", "private_bytes_before": before,
            "private_bytes_after": private_bytes(), "garbage_collection": False}


def _reference(mesh):
    modifier = unreal.SkeletonModifier()
    if not modifier.set_skeletal_mesh(mesh):
        raise RuntimeError("Could not inspect the saved mesh reference pose")
    result = []
    for name in modifier.get_all_bone_names():
        transform = modifier.get_bone_transform(name, False)
        origin = transform.transform_location(unreal.Vector())
        columns = [transform.transform_location(unreal.Vector(*axis)) - origin
                   for axis in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))]
        # Full local affine matrix, including scale, expressed as four columns.
        matrix = [list(column.to_tuple()) + [0.] for column in columns]
        matrix.append(list(origin.to_tuple()) + [1.])
        result.append({"name": str(name), "parent": str(modifier.get_parent_name(name)),
                       "matrix": matrix})
    return result


def _snapshot(mesh, include_normals=False):
    """Read saved LOD0 source positions, all weights and per-corner UVs natively."""
    dynamic = unreal.DynamicMesh()
    options = unreal.GeometryScriptCopyMeshFromAssetOptions(
        apply_build_settings=False, request_tangents=False, use_build_scale=False)
    lod = unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL,
                                          lod_index=0)
    _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        mesh, dynamic, options, lod)
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError("Could not read saved LOD0: " + mesh.get_path_name())
    dynamic.compact_mesh()  # Reindex this diagnostic copy only.
    _, position_list, _ = dynamic.get_all_vertex_positions(False)
    positions = [tuple(point.to_tuple()) for point in position_list.convert_vector_list_to_array()]
    _, bone_info = unreal.GeometryScript_BoneWeights.get_all_bones_info(dynamic)
    names = {int(bone.index): str(bone.name) for bone in bone_info}
    weights = []
    for index in range(len(positions)):
        _, values, valid = dynamic.get_vertex_bone_weights(index)
        if not valid:
            raise RuntimeError(f"Missing skin weights at vertex{index} of {mesh.get_name()}")
        weights.append({names[int(value.bone_index)]: float(value.weight) for value in values
                        if value.weight > 0.})
    _, triangle_list, _ = dynamic.get_all_triangle_indices(False)
    triangles = [tuple(int(value) for value in (tri.x, tri.y, tri.z))
                 for tri in triangle_list.convert_triangle_list_to_array()]
    uv_count = int(dynamic.get_num_uv_sets())
    uvs, normals = [], []
    for triangle_id in range(len(triangles)):
        channels = []
        for channel in range(uv_count):
            first, second, third, valid = dynamic.get_triangle_u_vs(channel, triangle_id)
            if not valid:
                raise RuntimeError(f"Missing UV channel{channel} on triangle{triangle_id}")
            channels.append([tuple(value.to_tuple()) for value in (first, second, third)])
        uvs.append(channels)
        if include_normals:
            _, first, second, third, valid = dynamic.get_triangle_normals(triangle_id)
            if not valid:
                raise RuntimeError(f"Missing source corner normals on triangle{triangle_id}")
            normals.append([tuple(value.to_tuple()) for value in (first, second, third)])
    result = {"reference": _reference(mesh), "positions": positions, "weights": weights,
              "triangles": triangles, "uvs": uvs, "uv_count": uv_count}
    if include_normals:
        result["normals"] = normals
    return result


def _verify_roundtrip(source, target, position_tolerance=1e-4,
                      weight_tolerance=2./65535.+1e-7, uv_tolerance=2e-6, normal_tolerance=5e-4):
    a, b = source["reference"], target["reference"]
    if len(a) != 87 or [(x["name"], x["parent"]) for x in a] != [
            (x["name"], x["parent"]) for x in b]:
        raise RuntimeError("FBX roundtrip changed the complete87-bone reference hierarchy")
    matrix_error = max(abs(x-y) for first, second in zip(a, b)
                       for row_a, row_b in zip(first["matrix"], second["matrix"])
                       for x, y in zip(row_a, row_b))
    if matrix_error > position_tolerance:
        raise RuntimeError(f"FBX roundtrip changed local reference-pose matrices: {matrix_error}")
    if source["uv_count"] != target["uv_count"]:
        raise RuntimeError("FBX roundtrip changed the UV channel count")
    if len(source["triangles"]) != len(target["triangles"]):
        raise RuntimeError("FBX roundtrip changed the triangle count")

    def cell(point):
        return tuple(math.floor(value/position_tolerance) for value in point)

    def lookup(points):
        grid = {}
        for index, point in enumerate(points):
            grid.setdefault(cell(point), []).append(index)
        return grid

    neighbors = list(itertools.product((-1, 0, 1), repeat=3))
    source_grid = lookup(source["positions"])
    target_grid = lookup(target["positions"])

    def candidates(point, grid):
        key = cell(point)
        return (index for offset in neighbors for index in grid.get(
            tuple(x+y for x, y in zip(key, offset)), ()))

    max_position = max_weight = 0.

    def match_points(first, second, grid):
        nonlocal max_position, max_weight
        mapping = []
        for point, weights in zip(first["positions"], first["weights"]):
            matches = []
            for index in candidates(point, grid):
                distance = math.dist(point, second["positions"][index])
                if distance > position_tolerance:
                    continue
                other = second["weights"][index]
                error = max(abs(weights.get(name, 0.)-other.get(name, 0.))
                            for name in weights.keys() | other.keys())
                if error <= weight_tolerance:
                    matches.append((distance, error, index))
            if not matches:
                raise RuntimeError("FBX roundtrip changed a vertex position or skin weight beyond quantization tolerance")
            distance, error, index = min(matches)
            max_position, max_weight = max(max_position, distance), max(max_weight, error)
            mapping.append(index)
        return mapping

    target_to_source = match_points(target, source, source_grid)
    match_points(source, target, target_grid)  # Both saved coordinate/weight sets must be covered.

    # Assign identical source positions one geometric identity, allowing native
    # FBX seam/normal vertex duplication while preserving actual face topology.
    canonical = []
    for index, point in enumerate(source["positions"]):
        same = [other for other in candidates(point, source_grid)
                if math.dist(point, source["positions"][other]) <= position_tolerance]
        canonical.append(min(same))

    def rotate(ids):
        offset = min(range(3), key=lambda start: ids[start:]+ids[:start])
        return ids[offset:]+ids[:offset], offset

    faces = {}
    check_normals = "normals" in source and "normals" in target
    for face_index, (tri, channels) in enumerate(zip(source["triangles"], source["uvs"])):
        key, offset = rotate(tuple(canonical[index] for index in tri))
        normal = source["normals"][face_index] if check_normals else []
        faces.setdefault(key, []).append(([uv[offset:]+uv[:offset] for uv in channels],
                                         normal[offset:]+normal[:offset]))
    max_uv = max_normal = 0.
    for face_index, (tri, channels) in enumerate(zip(target["triangles"], target["uvs"])):
        key, offset = rotate(tuple(canonical[target_to_source[index]] for index in tri))
        rotated = [uv[offset:]+uv[:offset] for uv in channels]
        normal = target["normals"][face_index] if check_normals else []
        rotated_normal = normal[offset:]+normal[:offset]
        choices = []
        for index, (original, original_normal) in enumerate(faces.get(key, ())):
            error = max((abs(x-y) for first, second in zip(original, rotated)
                         for point_a, point_b in zip(first, second)
                         for x, y in zip(point_a, point_b)), default=0.)
            normal_error = max((abs(x-y) for point_a, point_b in zip(original_normal, rotated_normal)
                                for x,y in zip(point_a, point_b)), default=0.)
            if error <= uv_tolerance and normal_error <= normal_tolerance:
                choices.append((error, normal_error, index))
        if not choices:
            raise RuntimeError("FBX roundtrip changed face topology, winding, per-corner UVs or checked normals")
        error, normal_error, index = min(choices)
        max_uv = max(max_uv, error)
        max_normal = max(max_normal, normal_error)
        faces[key].pop(index)
    if any(faces.values()):
        raise RuntimeError("FBX roundtrip omitted source faces")
    return {"ok": True, "bone_count": len(a), "reference_matrix_max_abs_error": matrix_error,
            "source_vertices": len(source["positions"]), "target_vertices": len(target["positions"]),
            "triangles": len(source["triangles"]), "uv_channels": source["uv_count"],
            "bidirectional_position_weight_sets_verified": True,
            "face_topology_winding_and_corner_uvs_verified": True,
            "max_position_error_cm": max_position, "max_bone_weight_error": max_weight,
            "max_uv_error": max_uv, "position_tolerance_cm": position_tolerance,
            "weight_tolerance": weight_tolerance, "uv_tolerance": uv_tolerance,
            "corner_normals_checked": check_normals,
            "max_normal_component_error": max_normal if check_normals else None,
            "normal_tolerance": normal_tolerance if check_normals else None}


def _import_fbx_native(source, filename, root, name):
    """Use the verified explicit legacy importer; save only the newly created mesh."""
    destination = root.rstrip("/")+"/"+name
    options = unreal.FbxImportUI()
    for prop, value in {"import_as_skeletal": True, "import_mesh": True,
                        "mesh_type_to_import": unreal.FBXImportType.FBXIT_SKELETAL_MESH,
                        "automated_import_should_detect_type": False,
                        "import_animations": False, "import_materials": False,
                        "import_textures": False, "create_physics_asset": False,
                        "skeleton": source.skeleton}.items():
        options.set_editor_property(prop, value)
    mesh_options = options.get_editor_property("skeletal_mesh_import_data")
    for prop, value in {"use_t0_as_ref_pose": False, "update_skeleton_reference_pose": False,
                        "convert_scene": True, "convert_scene_unit": True,
                        "force_front_x_axis": False, "import_uniform_scale": 1.,
                        "import_mesh_lods": False, "import_morph_targets": False,
                        "normal_import_method": unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS_AND_TANGENTS,
                        "preserve_smoothing_groups": True}.items():
        mesh_options.set_editor_property(prop, value)
    task = unreal.AssetImportTask()
    task.filename, task.destination_path, task.destination_name = str(filename), root.rstrip("/"), name
    task.factory, task.options = unreal.FbxFactory(), options  # Explicit factory bypasses Interchange.
    task.automated, task.replace_existing, task.save = True, False, False
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    imported = _load(destination, unreal.SkeletalMesh)
    # Save explicitly before reading the result; compare source LOD0 of both saved assets.
    if not unreal.EditorAssetLibrary.save_loaded_asset(imported, only_if_is_dirty=False):
        raise RuntimeError("Could not save the imported skeletal mesh")
    return imported


def source_geometry_part_count(mesh):
    """Read native source metadata through a constructor-created borrowed adapter."""
    _editor_only()
    api = _NativeTrainingAPI()
    engine = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir()))
    api.dlls["engine_runtime"] = ctypes.PyDLL(str(engine/"Binaries/Win64/UnrealEditor-Engine.dll"))
    api.dlls["skeletal_description"] = ctypes.PyDLL(str(engine/"Binaries/Win64/UnrealEditor-SkeletalMeshDescription.dll"))

    class Shared(ctypes.Structure):
        # Complete FSkeletalMeshAttributesShared definition: two borrowed
        # element pointers and a borrowed const FMeshDescription reference.
        # Its public constructor only looks up existing element containers.
        _fields_ = [("bone_elements", ctypes.c_void_p), ("part_elements", ctypes.c_void_p),
                    ("mesh_reference", ctypes.c_void_p)]

    if (ctypes.sizeof(Shared), ctypes.alignment(Shared)) != (24, 8):
        raise RuntimeError("Installed borrowed skeletal attribute adapter ABI mismatch")
    get_description = api._function("engine_runtime", "?GetMeshDescription@USkeletalMesh@@QEBAPEAUFMeshDescription@@H@Z",
                                   ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int32])
    construct = api._function("skeletal_description", "??0FSkeletalMeshAttributesShared@@QEAA@AEBUFMeshDescription@@@Z",
                             None, [ctypes.POINTER(Shared), ctypes.c_void_p])
    count_parts = api._function("skeletal_description", "?GetNumSourceGeometryParts@FSkeletalMeshAttributesShared@@QEBAHXZ",
                               ctypes.c_int32, [ctypes.c_void_p])
    description = get_description(api.pointer(mesh), 0)
    if not description:
        raise RuntimeError("The skeletal mesh has no native LOD0 MeshDescription")
    attributes = Shared()
    construct(ctypes.byref(attributes), description)
    count = count_parts(ctypes.byref(attributes))
    if not 0 <= count <= 1024:
        raise RuntimeError("Unexpected native source geometry part count")
    # This native class has no owned allocation or nontrivial destructor.
    return int(count)


def import_skin_fbx_v2(fbx_path, source_skin_path=ROOT+"/SK_RightSkinV1", root=ROOT,
                       name="SK_RightSkinImportedV2", restoration_report=None):
    """Import exact restored source control-point sharing into a new native V2 asset."""
    _editor_only()
    source = _load(source_skin_path, unreal.SkeletalMesh)
    if not re.fullmatch(r"SK_RightSkinImportedV2[A-Za-z0-9_]*", name):
        raise ValueError("Use a new V2 destination; source and ImportedV1 are preserved")
    destination = root.rstrip("/")+"/"+name
    if unreal.EditorAssetLibrary.does_asset_exist(destination):
        raise RuntimeError("The V2 destination already exists and will not be overwritten")
    filename = Path(fbx_path).resolve()
    workspace = Path(__file__).resolve().parents[3]
    if not filename.is_relative_to(workspace) or filename.suffix.lower() != ".fbx" or not filename.is_file():
        raise ValueError("Use the validated restored FBX inside this workspace")
    if source.get_outermost() in unreal.EditorLoadingAndSavingUtils.get_dirty_content_packages():
        raise RuntimeError("The source mesh must be saved before strict native conversion")
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))

    def asset_file(asset):
        return (content/asset.get_path_name().split(".")[0][len("/Game/"):]).with_suffix(".uasset")

    protected = {"source_skin": source, "source_skeleton": source.skeleton,
                 "imported_v1": _load(root+"/SK_RightSkinImportedV1", unreal.SkeletalMesh)}
    before_hashes = {key: _sha256_file(asset_file(value)) for key,value in protected.items()}
    before = _snapshot(source, include_normals=True)
    expected_points = len(before["positions"])
    if expected_points != 11141:
        raise RuntimeError("Expected the original11141-point right-arm source geometry")
    imported = _import_fbx_native(source, filename, root, name)
    report = {"source_asset": source.get_path_name(), "derived_asset": imported.get_path_name(),
        "engine": unreal.SystemLibrary.get_engine_version(), "fbx": str(filename),
        "fbx_sha256": _sha256_file(filename), "source_uasset_sha256": before_hashes["source_skin"],
        "conversion": "Exact source control-point sharing restored in native FBX ASCII -> native legacy FbxFactory",
        "manual_position_weight_or_corner_attribute_changes": False, "synthetic_vertex_map": False,
        "requires_new_surface_bindings_and_geometry_cache": True}
    if restoration_report:
        path = Path(restoration_report).resolve()
        if not path.is_relative_to(workspace) or not path.is_file():
            raise ValueError("The restoration report must be an existing workspace file")
        report["restoration_report"] = {"path": str(path), "sha256": _sha256_file(path)}
    try:
        report["geometry_verification"] = _verify_roundtrip(before, _snapshot(imported, include_normals=True))
        report["verification"] = dict(report["geometry_verification"])
        report["original_skeleton_reference_preserved"] = imported.skeleton == source.skeleton
        if imported.skeleton != source.skeleton:
            raise RuntimeError("Native V2 import did not preserve the original87-bone Skeleton reference")
        part_count = source_geometry_part_count(imported)
        report["native_source_geometry_parts"] = part_count
        mapping = inspect_mesh(imported, root, "MLD_RightSkinMappingAuditV2")
        vertex_map = mapping["mesh_to_import_vertex_map"]
        report["native_imported_point_count"] = mapping["cached_native_base_vertices"]
        report["native_vertex_map"] = vertex_map
        if (part_count != 1 or mapping["cached_native_base_vertices"] != expected_points or
                not vertex_map["nonnegative"] or vertex_map["max"] >= expected_points or vertex_map["min"] != 0):
            raise RuntimeError("Native V2 source parts/imported points/map differ: "+json.dumps({
                "parts": part_count, "base_vertices": mapping["cached_native_base_vertices"],
                "expected": expected_points, "map": vertex_map}))
    except Exception:
        report.setdefault("verification", {}).update(ok=False, error=traceback.format_exc())
    report["protected_package_hashes_unchanged"] = {
        key: _sha256_file(asset_file(value)) == before_hashes[key] for key,value in protected.items()}
    if not all(report["protected_package_hashes_unchanged"].values()):
        report.setdefault("verification", {}).update(ok=False,
            protected_package_error="A protected source/V1 package changed during V2 import")
    directory = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()))/"TutorialRight/ML/FBX"
    directory.mkdir(parents=True, exist_ok=True)
    provenance = directory/(name+".provenance.json")
    provenance.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key,value in {"MyoSourceAsset": source.get_path_name(), "MyoNativeConversion": report["conversion"],
                      "MyoProvenance": str(provenance), "MyoFBXSHA256": report["fbx_sha256"],
                      "MyoSourceUAssetSHA256": before_hashes["source_skin"],
                      "MyoRoundtripVerified": str(report["verification"]["ok"])}.items():
        unreal.EditorAssetLibrary.set_metadata_tag(imported, key, value)
    unreal.EditorAssetLibrary.save_loaded_asset(imported, only_if_is_dirty=False)
    report["provenance"] = str(provenance)
    if not report["verification"]["ok"]:
        raise RuntimeError("Native V2 import verification failed; see "+str(provenance))
    return report


def verify_skin_fbx_v2(fbx_path=None, root=ROOT, name="SK_RightSkinImportedV2"):
    """Reverify the existing owned failed V2 import; update provenance, not geometry."""
    _editor_only()
    if root != ROOT or name != "SK_RightSkinImportedV2":
        raise ValueError("Repair verification only for the existing tutorial V2 import")
    imported = _load(root+"/"+name, unreal.SkeletalMesh)
    if unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoRoundtripVerified") != "False":
        raise RuntimeError("This action only reverifies the owned import marked as failed")
    workspace = Path(__file__).resolve().parents[3]
    provenance = Path(unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoProvenance")).resolve()
    if not provenance.is_relative_to(workspace) or not provenance.is_file():
        raise RuntimeError("The existing V2 import needs its original workspace provenance")
    previous = json.loads(provenance.read_text(encoding="utf-8"))
    source = _load(root+"/SK_RightSkinV1", unreal.SkeletalMesh)
    filename = Path(fbx_path or previous["fbx"]).resolve()
    if (not filename.is_relative_to(workspace) or not filename.is_file() or
            _sha256_file(filename) != previous["fbx_sha256"] or
            previous["derived_asset"] != imported.get_path_name() or
            previous["source_asset"] != source.get_path_name() or
            unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoSourceAsset") != source.get_path_name() or
            unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoFBXSHA256") != previous["fbx_sha256"]):
        raise RuntimeError("Existing V2 source/FBX/asset provenance does not match; nothing was changed")
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))

    def asset_file(asset):
        return (content/asset.get_path_name().split(".", 1)[0][len("/Game/"):]).with_suffix(".uasset")

    protected = {"source_skin": source, "source_skeleton": source.skeleton,
                 "imported_v1": _load(root+"/SK_RightSkinImportedV1", unreal.SkeletalMesh)}
    hashes = {key: _sha256_file(asset_file(value)) for key,value in protected.items()}
    if (hashes["source_skin"] != previous["source_uasset_sha256"] or
            hashes["source_skin"] != unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoSourceUAssetSHA256")):
        raise RuntimeError("The saved source skin changed after the original V2 import")
    if previous.get("restoration_report"):
        record = previous["restoration_report"]
        if _sha256_file(record["path"]) != record["sha256"]:
            raise RuntimeError("The source-sharing restoration report changed")
    report = {key:value for key,value in previous.items() if key not in ("verification", "geometry_verification")}
    report["previous_verification"] = previous.get("verification")
    report.update(reverification_only=True, geometry_reimported=False,
        cached_count_fix="UMLDeformerModel::UpdateNumBaseMeshVertices reads LOD0.MaxImportVertex on the owned audit model")
    try:
        before, after = _snapshot(source, include_normals=True), _snapshot(imported, include_normals=True)
        report["geometry_verification"] = _verify_roundtrip(before, after)
        report["verification"] = dict(report["geometry_verification"])
        expected = len(before["positions"])
        report["original_skeleton_reference_preserved"] = imported.skeleton == source.skeleton
        if expected != 11141 or imported.skeleton != source.skeleton:
            raise RuntimeError("Existing V2 import does not preserve the complete original right-arm source")
        report["native_source_geometry_parts"] = source_geometry_part_count(imported)
        mapping = inspect_mesh(imported, root, "MLD_RightSkinMappingAuditV2")
        report["native_imported_point_count"] = mapping["cached_native_base_vertices"]
        report["native_vertex_map"] = values = mapping["mesh_to_import_vertex_map"]
        if (report["native_source_geometry_parts"] != 1 or report["native_imported_point_count"] != expected or
                not values["nonnegative"] or values["min"] != 0 or values["max"] != expected-1 or
                values["unique_imported_vertices"] != expected):
            raise RuntimeError("Actual V2 source parts/imported vertex coverage are still inconsistent")
    except Exception:
        report.setdefault("verification", {}).update(ok=False, error=traceback.format_exc())
    report["protected_package_hashes_unchanged"] = {
        key: _sha256_file(asset_file(value)) == hashes[key] for key,value in protected.items()}
    if not all(report["protected_package_hashes_unchanged"].values()):
        report.setdefault("verification", {}).update(ok=False, protected_package_error="A source/V1 package changed")
    provenance.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["verification"]["ok"]:
        raise RuntimeError("Existing V2 verification is still failing; see "+str(provenance))
    unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoRoundtripVerified", "True")
    if not unreal.EditorAssetLibrary.save_loaded_asset(imported, only_if_is_dirty=False):
        raise RuntimeError("Could not persist the repaired verification tag")
    report["provenance"] = str(provenance)
    return report


def import_skin_fbx(skin_mesh_path, root=ROOT, name="SK_RightSkinImportedV1"):
    """Optional genuine import, only after the native ML editor confirms missing source parts.

    Creates a new asset and verifies saved data. The original and cropped meshes
    are never overwritten. Callers must regenerate native surface bindings and
    the Geometry Cache for this new mesh before preparing its ML model.
    """
    _editor_only()
    source = _load(skin_mesh_path, unreal.SkeletalMesh)
    if source.get_outermost() in unreal.EditorLoadingAndSavingUtils.get_dirty_content_packages():
        raise RuntimeError("Save the source mesh before the optional FBX conversion")
    if not root.startswith("/Game/") or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("Use a generated /Game destination and simple asset name")
    destination = root.rstrip("/") + "/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(destination):
        raise RuntimeError("FBX roundtrip destination already exists; it will not be overwritten")
    package = source.get_path_name().split(".")[0]
    if not package.startswith("/Game/"):
        raise ValueError("This conversion only accepts a saved source asset inside /Game")
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    source_file = (content/package[len("/Game/"):]).with_suffix(".uasset")
    source_sha256 = hashlib.sha256(source_file.read_bytes()).hexdigest()
    before = _snapshot(source)
    saved = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()))
    directory = saved / "TutorialRight" / "ML" / "FBX"
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory / (name + ".fbx")
    export_options = unreal.FbxExportOption()
    for prop, value in {"level_of_detail": False, "collision": False,
                        "export_morph_targets": False, "force_front_x_axis": False,
                        "vertex_color": True}.items():
        export_options.set_editor_property(prop, value)
    export = unreal.AssetExportTask()
    export.object, export.filename = source, str(filename)
    export.exporter, export.options = unreal.SkeletalMeshExporterFBX(), export_options
    export.automated, export.prompt, export.replace_identical = True, False, True
    if not unreal.Exporter.run_asset_export_task(export) or not filename.is_file():
        raise RuntimeError("Native skeletal FBX export failed: " + str(list(export.errors)))
    imported = _import_fbx_native(source, filename, root, name)
    report = {"source_asset": source.get_path_name(), "derived_asset": imported.get_path_name(),
              "engine": unreal.SystemLibrary.get_engine_version(), "fbx": str(filename),
              "source_uasset_sha256": source_sha256,
              "fbx_sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
              "conversion": "Native SkeletalMeshExporterFBX -> native legacy FbxFactory, LOD0 only",
              "source_geometry_edit": False, "synthetic_vertex_map": False,
              "requires_new_surface_bindings_and_geometry_cache": True}
    try:
        report["verification"] = _verify_roundtrip(before, _snapshot(imported))
        if hashlib.sha256(source_file.read_bytes()).hexdigest() != source_sha256:
            raise RuntimeError("Original saved source package changed during native import")
    except Exception as error:
        report["verification"] = {"ok": False, "error": str(error)}
    provenance = directory / (name + ".provenance.json")
    provenance.write_text(json.dumps(report, indent=2), encoding="utf-8")
    unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoSourceAsset", source.get_path_name())
    unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoNativeConversion", report["conversion"])
    unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoProvenance", str(provenance))
    unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoFBXSHA256", report["fbx_sha256"])
    unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoSourceUAssetSHA256", source_sha256)
    unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoRoundtripVerified",
                                              str(report["verification"]["ok"]))
    unreal.EditorAssetLibrary.save_loaded_asset(imported, only_if_is_dirty=False)
    report["provenance"] = str(provenance)
    if not report["verification"]["ok"]:
        raise RuntimeError("Native FBX roundtrip verification failed; see " + str(provenance))
    return report


def bind_imported_skin(root=ROOT, skin_mesh_path=None, original_coupled_path=None,
                       name="CoupledImportedSkinMLV1"):
    """Add only the imported skin binding to a frozen, already simulated collection."""
    _editor_only()
    from emil_flesh import Graph

    skin = _load(skin_mesh_path or root+"/SK_RightSkinImportedV1", unreal.SkeletalMesh)
    original = _load(original_coupled_path or root+"/Flesh_CoupledLayersV1", unreal.FleshAsset)
    muscles = _load(root+"/Flesh_MusclesFibersClosed", unreal.FleshAsset)
    fat = _load(root+"/Flesh_FatVolumeV1", unreal.FleshAsset)
    graph = Graph(root, name)
    frozen = graph.node("FGetFleshAssetDataflowNode", "FrozenCoupledCollection",
                        FleshAsset=original.get_path_name())
    # This lightweight parallel append obtains the existing fat geometry GUIDs
    # without re-evaluating the dense Fat render binding or changing its FEM.
    muscle_source = graph.node("FGetFleshAssetDataflowNode", "FrozenMuscleGeometry",
                               FleshAsset=muscles.get_path_name())
    fat_source = graph.node("FGetFleshAssetDataflowNode", "FrozenFatGeometry",
                            FleshAsset=fat.get_path_name())
    append = graph.node("FAppendTetrahedralCollectionDataflowNode_v2", "FatGeometryGuids",
                        bMergeTransform="True")
    graph.wire(muscle_source, append, output="Output")
    graph.wire(fat_source, append, output="Output", input="CollectionToAppend")
    binding = graph.node("FGenerateSurfaceBindings", "ImportedSkinSurfaceBindings",
                         SkeletalMeshIn=skin.get_path_name())
    graph.wire(frozen, binding, output="Output")
    graph.wire(append, binding, "CollectionToAppendGeometryGroupGuids", "GeometryGroupGuidsIn")
    asset = graph.save(name, binding)
    asset.set_editor_property("skeletal_mesh", unreal.load_asset(root+"/SK_RightBones"))
    asset.set_editor_property("target_deformation_skeleton", None)
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Could not save native imported-skin surface bindings")
    return {"flesh": asset.get_path_name(), "dataflow": graph.graph.get_path_name(),
            "skin_mesh": skin.get_path_name(), "frozen_coupled_collection": original.get_path_name(),
            "binding_geometry": "original appended fat GUIDs only", "fem_recomputed": False,
            "next_step": "Export a new native Geometry Cache from the existing recorded USD"}


def _original_skin_cache_users(cache, original_skin):
    users = []
    for path in unreal.EditorAssetLibrary.find_package_referencers_for_asset(cache.get_path_name(), False):
        candidate = unreal.load_asset(path)
        if isinstance(candidate, unreal.MLDeformerAsset):
            model = _model(candidate)
            if model.get_editor_property("skeletal_mesh") == original_skin:
                users.append(candidate.get_path_name())
    return users


def export_imported_skin_cache(root=ROOT, usd_path=None, world=None):
    """Export/persist the imported skin track, restoring the tutorial actor afterward.

    Requires the prepared tutorial actor and an existing native Flesh USD
    recording. Surface interpolation is repeated; FEM is not recomputed.
    """
    editor_world = _editor_only()
    if not root.startswith("/Game/"):
        raise ValueError("Use the generated tutorial /Game root")
    from emil_tutorial import actors, meshes, DATA
    from emil_tutorial_cache import generate_geometry_cache

    world = world or editor_world
    try:
        arm = actors(world)
    except StopIteration as error:
        raise RuntimeError("Load the prepared right-arm tutorial level before exporting its skin cache") from error
    body = arm.get_editor_property("flesh_component")
    skin = meshes(arm)["Skin"]
    imported = _load(root+"/SK_RightSkinImportedV1", unreal.SkeletalMesh)
    flesh = _load(root+"/Flesh_CoupledImportedSkinMLV1", unreal.FleshAsset)
    if usd_path is None:
        metadata = json.loads((DATA/"cache.json").read_text(encoding="utf-8"))
        if metadata.get("stage") not in ("fat", "skin"):
            raise RuntimeError("Record the coupled fat/skin stage before exporting its skin surface")
        usd_path = metadata["usd_path"]
    usd = Path(usd_path)
    if not usd.is_file():
        # Recorded paths can come from another checkout; preserve the native
        # adapter basename while resolving this project's /Game content mount.
        content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
        usd = content/root[len("/Game/"):] / "Cache" / "USD" / usd.name
    if not usd.is_file():
        raise FileNotFoundError("Record the native coupled Flesh clip first: "+str(usd))
    old_skin, old_flesh = skin.get_skinned_asset(), body.get_rest_collection()
    path = root.rstrip("/")+"/"+arm.get_name()+"_uasset"
    previous = unreal.load_asset(path)
    preserved = None
    if previous:
        original = _load(root+"/SK_RightSkinV1", unreal.SkeletalMesh)
        users = _original_skin_cache_users(previous, original)
        if users:
            base = root.rstrip("/")+"/Cache/GC_RightSkinGeometryScript"
            preserved = base
            attempt = 2
            while unreal.EditorAssetLibrary.does_asset_exist(preserved):
                preserved = base+"_"+str(attempt)
                attempt += 1
            if not unreal.EditorAssetLibrary.rename_asset(previous.get_path_name(), preserved):
                raise RuntimeError("Cannot preserve the original-skin Geometry Cache")
    try:
        skin.set_skeletal_mesh_asset(imported)
        body.set_rest_collection(flesh)
        result = generate_geometry_cache(world, arm, root, str(usd), 30, 90)
        for item in result["geometry_caches"]:
            asset = _load(item["asset"], unreal.GeometryCache)
            if len(item["tracks"]) != 1 or abs(item["tracks"][0]["duration_s"]-89./30.) > 1e-4:
                raise RuntimeError("Expected one native skin track containing frames0..89 at30FPS")
            unreal.EditorAssetLibrary.set_metadata_tag(asset, "MyoSourceSkinMesh", imported.get_path_name())
            unreal.EditorAssetLibrary.set_metadata_tag(asset, "MyoFleshAsset", flesh.get_path_name())
            unreal.EditorAssetLibrary.set_metadata_tag(asset, "MyoSourceUSD", str(usd))
            unreal.EditorAssetLibrary.set_metadata_tag(asset, "MyoSourceUSDSHA256",
                                                       hashlib.sha256(usd.read_bytes()).hexdigest())
            if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
                raise RuntimeError("Cannot persist imported-skin Geometry Cache metadata")
    finally:
        skin.set_skeletal_mesh_asset(old_skin)
        body.set_rest_collection(old_flesh)
    result.update(skin_mesh=imported.get_path_name(), flesh=flesh.get_path_name(),
                  actor_assets_restored=True, fem_recomputed=False,
                  preserved_original_skin_cache=preserved)
    (DATA/"geometry-cache-imported.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _reuse_imported_skin(source, imported):
    source_path = source.get_path_name()
    if unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoSourceAsset") != source_path:
        raise RuntimeError("Existing imported skin has different or missing source provenance")
    package = source_path.split(".")[0]
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    current_hash = hashlib.sha256((content/package[len("/Game/"):]).with_suffix(".uasset").read_bytes()).hexdigest()
    recorded_hash = unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoSourceUAssetSHA256")
    verified = unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoRoundtripVerified") == "True"
    if not recorded_hash or not verified:
        # Migrate the already verified first import to portable per-asset tags.
        sidecar = Path(unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoProvenance"))
        if not sidecar.is_file():
            raise RuntimeError("Existing skin needs its native roundtrip verification provenance")
        report = json.loads(sidecar.read_text(encoding="utf-8"))
        recorded_hash = report.get("source_uasset_sha256")
        verified = report.get("verification", {}).get("ok", False)
    if not verified or current_hash != recorded_hash:
        raise RuntimeError("The cropped skin source changed; use a new imported-skin revision")
    # Existing trained skins are shared read-only by the pose/curve models.
    # Only the first provenance migration needs to persist metadata.
    if (unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoSourceUAssetSHA256") != current_hash or
            unreal.EditorAssetLibrary.get_metadata_tag(imported, "MyoRoundtripVerified") != "True"):
        unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoSourceUAssetSHA256", current_hash)
        unreal.EditorAssetLibrary.set_metadata_tag(imported, "MyoRoundtripVerified", "True")
        unreal.EditorAssetLibrary.save_loaded_asset(imported, only_if_is_dirty=False)
    return {"source_asset": source_path, "derived_asset": imported.get_path_name(),
            "source_uasset_sha256": current_hash, "verified_import_reused": True}


def _v2_protected_files(include_pose_v2=False):
    """Fingerprint existing source/V1 artifacts before the separate V2 export."""
    import emil_tutorial_curve_cache as curves
    from emil_tutorial import CLIP, LEVEL, DATA
    protected = curves._golden_fingerprints()
    paths = [ROOT+"/SK_RightSkinV1", ROOT+"/SK_RightSkinImportedV1",
             ROOT+"/Flesh_CoupledLayersV1", ROOT+"/ML/"+ASSET_NAME, CLIP]
    paths.append(_load(ROOT+"/SK_RightSkinV1", unreal.SkeletalMesh).skeleton.get_path_name())
    if include_pose_v2:
        paths += [ROOT+"/SK_RightSkinImportedV2", ROOT+"/ML/MLD_RightSkinPoseV2"]
    files = [curves._asset_file(path) for path in paths]
    files += [curves.CONTENT/(path[len("/Game/"):]+".umap") for path in (LEVEL, curves.LEVEL)]
    files += [DATA/name for name in ("curve-cache-prepare.json", "curve-cache.json")]
    for path in files:
        if path.is_file():
            protected[str(path.resolve())] = {"sha256": _sha256_file(path), "size_bytes": path.stat().st_size}
    return protected


def _v2_dataset_world(level, source_level):
    """Save As a new private map once, then explicitly load its actual package."""
    _editor_only()
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    filename = content/(level[len("/Game/"):]+".umap")
    if not filename.is_file() and not unreal.EditorAssetLibrary.does_asset_exist(level):
        world = unreal.EditorLoadingAndSavingUtils.load_map(source_level)
        if world is None:
            raise RuntimeError("Load the prepared source scene before copying the V2 dataset map")
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
            raise RuntimeError("Cannot create the separate V2 dataset map")
        world = None  # SaveMap writes a package; it does not activate that world.
    if unreal.EditorLoadingAndSavingUtils.load_map(level) is None:
        raise RuntimeError("Cannot load the separate V2 dataset map")
    world = _editor_only()
    if world.get_path_name().split(".", 1)[0] != level:
        raise RuntimeError("Native Geometry Cache export requires the actual private V2 map")
    return world


def _v2_skin_binding(source_path, name):
    """Reuse only a frozen binding whose source collection and skin agree."""
    import emil_tutorial_curve_cache as curves
    skin = _load(ROOT+"/SK_RightSkinImportedV2", unreal.SkeletalMesh)
    source = _load(source_path, unreal.FleshAsset)
    tags = {"MyoSourceSkinMesh": skin.get_path_name(), "MyoSourceFlesh": source.get_path_name(),
            "MyoSourceFleshSHA256": _sha256_file(curves._asset_file(source.get_path_name())),
            "MyoSourceFBXSHA256": unreal.EditorAssetLibrary.get_metadata_tag(skin, "MyoFBXSHA256")}
    path = ROOT+"/Flesh_"+name
    asset = unreal.load_asset(path)
    if asset is None:
        result = bind_imported_skin(ROOT, skin.get_path_name(), source.get_path_name(), name)
        asset = _load(result["flesh"], unreal.FleshAsset)
        for key,value in tags.items():
            unreal.EditorAssetLibrary.set_metadata_tag(asset, key, value)
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
        result["source_flesh_sha256"] = tags["MyoSourceFleshSHA256"]
        return result
    if any(unreal.EditorAssetLibrary.get_metadata_tag(asset, key) != value for key,value in tags.items()):
        raise RuntimeError("Existing V2 binding has different source provenance; use an explicit new revision")
    return {"flesh": asset.get_path_name(), "skin_mesh": skin.get_path_name(),
            "frozen_coupled_collection": source.get_path_name(), "reused": True,
            "source_flesh_sha256": tags["MyoSourceFleshSHA256"], "fem_recomputed": False}


def _v2_curve_metadata(skin):
    """Copy existing native carrier metadata onto new SkinV2 before pose training."""
    from emil_tutorial_curves import CARRIER, CURVE, _metadata_class, _metadata_names
    if skin.get_path_name().split(".", 1)[0] != ROOT+"/SK_RightSkinImportedV2":
        raise RuntimeError("Curve metadata authoring is restricted to the new V2 skin")
    names = _metadata_names(skin)
    if names == [CURVE]:
        return {"curves": names, "reused": True, "source_skeleton_modified": False}
    if names:
        raise RuntimeError("V2 skin has unexpected native curve metadata")
    pose = unreal.EditorAssetLibrary.find_asset_data(ROOT+"/ML/MLD_RightSkinPoseV2")
    if pose.is_valid() and pose.get_tag_value(unreal.Name("MLDeformer.IsTrained")) == "True":
        raise RuntimeError("Do not change a trained V2 skin; curve metadata must precede pose training")
    carrier = _load(CARRIER, unreal.SkeletalMesh)
    if _metadata_names(carrier) != [CURVE]:
        raise RuntimeError("Prepare the verified native BicepsActivation carrier first")
    cls = _metadata_class()
    source = next(value for value in carrier.get_editor_property("asset_user_data") if value.get_class() == cls)
    metadata = unreal.SystemLibrary.duplicate_object(source, skin, unreal.Name("TutorialBicepsCurveMetadata"))
    if metadata is None:
        raise RuntimeError("Cannot copy native curve metadata into V2 skin")
    other = [value for value in skin.get_editor_property("asset_user_data") if value.get_class() != cls]
    skin.set_editor_property("asset_user_data", other+[metadata])
    if _metadata_names(skin) != [CURVE]:
        raise RuntimeError("V2 native curve metadata verification failed")
    if not unreal.EditorAssetLibrary.save_loaded_asset(skin, only_if_is_dirty=False):
        raise RuntimeError("Cannot persist generated V2 curve metadata")
    return {"curves": [CURVE], "source_carrier": carrier.get_path_name(),
            "native_subobject_duplication": True, "source_skeleton_modified": False}


def _export_v2_skin_cache(world, skin, flesh, usd_path, frames):
    """Export only this skin in the active private map and restore actor assets."""
    from emil_tutorial import actors, meshes
    from emil_tutorial_cache import generate_geometry_cache
    level = world.get_path_name().split(".", 1)[0]
    if level not in (ROOT+"/SkinV2/L_RightSkinV2Dataset", ROOT+"/SkinV2Curves/L_RightSkinV2CurvesDataset"):
        raise RuntimeError("V2 export is restricted to its two separate dataset maps")
    usd = Path(usd_path).resolve()
    if not usd.is_file() or not usd.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Use an existing native training USD inside this workspace")
    arm = actors(world)
    component = meshes(arm, include_empty=True)["Skin"]
    body = arm.get_editor_property("flesh_component")
    directory = level.rsplit("/", 1)[0]
    expected = directory+"/"+arm.get_name()+"_uasset"
    tags = {"MyoSourceSkinMesh": skin.get_path_name(), "MyoFleshAsset": flesh.get_path_name(),
            "MyoSourceUSD": str(usd), "MyoSourceUSDSHA256": _sha256_file(usd),
            "MyoNativeFrameCount": str(frames),
            "MyoSourceFBXSHA256": unreal.EditorAssetLibrary.get_metadata_tag(skin, "MyoFBXSHA256")}
    existing = unreal.load_asset(expected)
    if existing is not None:
        if not isinstance(existing, unreal.GeometryCache) or any(
                unreal.EditorAssetLibrary.get_metadata_tag(existing, key) != value for key,value in tags.items()):
            raise RuntimeError("Existing private V2 cache has different or incomplete provenance; it will not be overwritten")
        result = {"geometry_caches": [{"asset": existing.get_path_name(), "reused_package": True,
            "start_frame": int(existing.get_editor_property("start_frame")),
            "end_frame": int(existing.get_editor_property("end_frame")),
            "tracks": [{"name": track.get_name(), "duration_s": float(track.get_editor_property("duration"))}
                       for track in existing.get_editor_property("tracks")]}], "reused_verified_cache": True}
    else:
        old_skin, old_flesh = component.get_skinned_asset(), body.get_rest_collection()
        try:
            component.set_skeletal_mesh_asset(skin)
            body.set_rest_collection(flesh)
            # The native helper temporarily clears every other skeletal asset,
            # including Bones/Muscles/Fat, and restores them in its own finally.
            result = generate_geometry_cache(world, arm, directory, str(usd), 30, frames)
        finally:
            component.set_skeletal_mesh_asset(old_skin)
            body.set_rest_collection(old_flesh)
    if len(result["geometry_caches"]) != 1:
        raise RuntimeError("Expected exactly one native private V2 skin cache")
    item = result["geometry_caches"][0]
    if (item["asset"].split(".", 1)[0] != expected or
            (item["start_frame"], item["end_frame"]) != (0, frames-1) or len(item["tracks"]) != 1 or
            abs(item["tracks"][0]["duration_s"]-(frames-1)/30.) > 1e-5):
        raise RuntimeError("Native V2 skin cache does not match the exact requested inclusive frame range/clock")
    cache = _load(item["asset"], unreal.GeometryCache)
    if existing is None:
        for key,value in tags.items():
            unreal.EditorAssetLibrary.set_metadata_tag(cache, key, value)
        if not unreal.EditorAssetLibrary.save_loaded_asset(cache, only_if_is_dirty=False):
            raise RuntimeError("Cannot persist V2 native Geometry Cache provenance")
    result.update(level=level, skin_mesh=skin.get_path_name(), flesh=flesh.get_path_name(),
        usd_path=str(usd), usd_sha256=tags["MyoSourceUSDSHA256"],
        frame_range=[0, frames-1], frame_rate=30, actor_assets_restored=True, fem_recomputed=False)
    return result


def prepare_pose_v2(usd_path=None, training_device=None):
    """Prepare native11141-point skin pose ML from91 original-cache states."""
    _editor_only()
    _isolated_ml_desktop()
    import emil_tutorial_curve_cache as curves
    from emil_tutorial import actors, meshes, LEVEL, DATA, CLIP
    protected = _v2_protected_files()
    source = _load(ROOT+"/SK_RightSkinV1", unreal.SkeletalMesh)
    skin = _load(ROOT+"/SK_RightSkinImportedV2", unreal.SkeletalMesh)
    provenance = _reuse_imported_skin(source, skin)
    curve_metadata = _v2_curve_metadata(skin)
    if source_geometry_part_count(skin) != 1:
        raise RuntimeError("Expected the actual single native V2 source part")
    binding = _v2_skin_binding(ROOT+"/Flesh_CoupledLayersV1", "CoupledImportedSkinV2")
    if usd_path is None:
        metadata = json.loads((DATA/"cache.json").read_text(encoding="utf-8"))
        usd_path = metadata["usd_path"]
        if _sha256_file(usd_path) != metadata["sha256"]:
            raise RuntimeError("The original native pose USD changed after recording")
    level = ROOT+"/SkinV2/L_RightSkinV2Dataset"
    world = _v2_dataset_world(level, LEVEL)
    arm = actors(world)
    meshes(arm, include_empty=True)["Skin"].set_skeletal_mesh_asset(skin)
    flesh = _load(binding["flesh"], unreal.FleshAsset)
    arm.get_editor_property("flesh_component").set_rest_collection(flesh)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
        raise RuntimeError("Cannot persist the separate V2 skin/binding scene")
    cache = _export_v2_skin_cache(world, skin, flesh, usd_path, 91)
    model = prepare(skin, CLIP, cache["geometry_caches"][0]["asset"], ROOT,
                    "MLD_RightSkinPoseV2", frame_end=90)
    if training_device:
        model["rendering"] = prepare_rendering(model["asset"], ROOT, training_device)
    curves._assert_golden(protected)
    result = {"import": provenance, "curve_runtime_metadata": curve_metadata,
        "binding": binding, "geometry_cache": cache, "model": model,
        "protected_files": protected, "protected_files_unchanged": True,
        "native_editor_opened": False, "training_started": False}
    (DATA/"ml-pose-v2-prepare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def prepare_curves_v2(training_device=None):
    """Export the already selected11 native states with V2 skin, then prepare102 inputs."""
    _editor_only()
    _isolated_ml_desktop()
    import emil_tutorial_curve_cache as curves
    from emil_tutorial import DATA
    protected = _v2_protected_files(include_pose_v2=True)
    manifest = json.loads(curves.MANIFEST.read_text(encoding="utf-8"))
    selected = manifest["training_usd"]
    if _sha256_file(selected["usd_path"]) != selected["sha256"]:
        raise RuntimeError("Selected native11-state curve USD changed")
    skin = _load(ROOT+"/SK_RightSkinImportedV2", unreal.SkeletalMesh)
    _reuse_imported_skin(_load(ROOT+"/SK_RightSkinV1", unreal.SkeletalMesh), skin)
    binding = _v2_skin_binding(manifest["prepared"]["flesh"], "CoupledCurvesImportedSkinV2")
    world = _v2_dataset_world(ROOT+"/SkinV2Curves/L_RightSkinV2CurvesDataset", curves.LEVEL)
    cache = _export_v2_skin_cache(world, skin, _load(binding["flesh"], unreal.FleshAsset), selected["usd_path"], 11)
    model = prepare_curve_training(manifest["prepared"]["animation"], cache["geometry_caches"][0]["asset"],
        root=ROOT, name="MLD_RightSkinCurvesV1", pose_asset_path=ROOT+"/ML/MLD_RightSkinPoseV2")
    if model["expected_native_samples"] != 102:
        raise RuntimeError("V2 curve model must use91 pose states plus11 native curve states")
    if training_device:
        asset = _load(model["asset"], unreal.MLDeformerAsset)
        _model(asset).set_editor_property("training_device", training_device)
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    curves._assert_golden(protected)
    result = {"binding": binding, "geometry_cache": cache, "model": model,
        "protected_files": protected, "protected_files_unchanged": True,
        "curve_record_preparation_unchanged": True, "training_started": False}
    (DATA/"ml-curves-v2-prepare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def prepare_pipeline(root=ROOT, training_device=None):
    """Prepare reproducible native ML assets from the recorded tutorial scene; never open/train UI."""
    world = _editor_only()
    from emil_tutorial import actors, CLIP

    source = _load(root+"/SK_RightSkinV1", unreal.SkeletalMesh)
    imported = unreal.load_asset(root+"/SK_RightSkinImportedV1")
    if imported:
        provenance = _reuse_imported_skin(source, imported)
    else:
        provenance = import_skin_fbx(source, root)
        imported = _load(provenance["derived_asset"], unreal.SkeletalMesh)
    binding = unreal.load_asset(root+"/Flesh_CoupledImportedSkinMLV1")
    binding_report = ({"flesh": binding.get_path_name(), "reused": True} if binding
                      else bind_imported_skin(root))
    try:
        actors(world)
    except StopIteration:
        level = root.rstrip("/")+"/L_EmilTutorialRight"
        if not unreal.EditorAssetLibrary.does_asset_exist(level):
            raise RuntimeError("Prepare and record the tutorial skin stage before ML asset preparation")
        world = unreal.EditorLoadingAndSavingUtils.load_map(level)
    cache = export_imported_skin_cache(root, world=world)
    if len(cache["geometry_caches"]) != 1:
        raise RuntimeError("Expected exactly one imported-skin Geometry Cache asset")
    model = prepare(imported, CLIP, cache["geometry_caches"][0]["asset"], root,
                    "MLD_RightSkinImportedV1")
    # The cropped render mesh retains the full87-bone source skeleton. Use its
    # actual nonzero skin influences and ancestors for the default ML inputs.
    selected = relevant_skin_bones(imported, model["asset"])
    model = set_bones_native(model["asset"], selected["input_bones"])
    model["bone_selection"] = selected
    if training_device:
        model["rendering"] = prepare_rendering(model["asset"], root, training_device)
    return {"import": provenance, "binding": binding_report, "geometry_cache": cache,
            "model": model, "native_editor_opened": False, "training_started": False}


if "REQUEST" in globals():
    action = REQUEST.get("action", "inspect")
    if action == "inspect_mesh":
        RESULT = inspect_mesh(REQUEST["skin_mesh"], REQUEST.get("root", ROOT),
                              REQUEST.get("name", "MLD_RightSkinMappingAudit"))
    elif action == "prepare":
        RESULT = prepare(REQUEST["skin_mesh"], REQUEST["animation"],
                         REQUEST["geometry_cache"], REQUEST.get("root", ROOT),
                         REQUEST.get("name", ASSET_NAME), REQUEST.get("bone_names"),
                         REQUEST.get("num_iterations", 20000),
                         REQUEST.get("frame_start", 0), REQUEST.get("frame_end"))
    elif action == "import_skin_fbx":
        RESULT = import_skin_fbx(REQUEST["skin_mesh"], REQUEST.get("root", ROOT),
                                 REQUEST.get("name", "SK_RightSkinImportedV1"))
    elif action == "import_skin_fbx_v2":
        RESULT = import_skin_fbx_v2(REQUEST["fbx"], REQUEST.get("skin_mesh", ROOT+"/SK_RightSkinV1"),
            REQUEST.get("root", ROOT), REQUEST.get("name", "SK_RightSkinImportedV2"),
            REQUEST.get("restoration_report"))
    elif action == "verify_skin_fbx_v2":
        RESULT = verify_skin_fbx_v2(REQUEST.get("fbx"), REQUEST.get("root", ROOT),
                                    REQUEST.get("name", "SK_RightSkinImportedV2"))
    elif action == "bind_imported_skin":
        RESULT = bind_imported_skin(REQUEST.get("root", ROOT), REQUEST.get("skin_mesh"),
                                    REQUEST.get("original_coupled"),
                                    REQUEST.get("name", "CoupledImportedSkinMLV1"))
    elif action == "prepare_rendering":
        RESULT = prepare_rendering(REQUEST["asset"], REQUEST.get("root", ROOT),
                                    REQUEST.get("training_device"))
    elif action == "export_imported_skin_cache":
        RESULT = export_imported_skin_cache(REQUEST.get("root", ROOT), REQUEST.get("usd_path"))
    elif action == "prepare_pipeline":
        RESULT = prepare_pipeline(REQUEST.get("root", ROOT), REQUEST.get("training_device"))
    elif action == "prepare_pose_v2":
        RESULT = prepare_pose_v2(REQUEST.get("usd_path"), REQUEST.get("training_device"))
    elif action == "prepare_curves_v2":
        RESULT = prepare_curves_v2(REQUEST.get("training_device"))
    elif action == "set_bones_native":
        RESULT = set_bones_native(REQUEST["asset"], REQUEST.get("bone_names"), REQUEST.get("curve_names"))
    elif action == "prepare_curves":
        RESULT = prepare_curve_training(REQUEST["curve_animation"], REQUEST["curve_geometry_cache"],
            REQUEST.get("curve_name", "BicepsActivation"), REQUEST.get("root", ROOT),
            REQUEST.get("name", "MLD_RightSkinCurvesV1"), REQUEST.get("pose_asset"))
    elif action == "relevant_skin_bones":
        RESULT = relevant_skin_bones(REQUEST.get("skin_mesh", ROOT+"/SK_RightSkinImportedV1"),
                                      REQUEST.get("asset", ROOT+"/ML/MLD_RightSkinImportedV1"))
    elif action == "prepare_native_training":
        RESULT = prepare_native_training(REQUEST["asset"], REQUEST.get("empty_world", False),
                                         REQUEST.get("bone_names"), REQUEST.get("curve_names"))
    elif action == "train_native":
        RESULT = train_native(REQUEST["asset"], REQUEST.get("bone_names"), REQUEST.get("resume_checkpoint"))
    elif action == "validate_float_transfer":
        RESULT = validate_float_transfer(REQUEST.get("root", ROOT))
    elif action == "trim_native_allocator":
        RESULT = trim_native_allocator()
    elif action == "close_native_editors":
        RESULT = close_native_editors()
    else:
        RESULT = inspect(REQUEST["asset"])
