"""Independent right-arm source layers for the staged native rig process."""

import json
from pathlib import Path

import unreal

from emil_process_source_audit import source_file
from prepare_emil import copy_dynamic


def fat_source():
    """Preserve full source detail, apart from the recorded shoulder crop."""
    from emil_process_muscles import store
    from emil_tutorial_layers import _cut, _planes, _topology, _crop_report
    project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    folder = project/'myo-rig-process/layers'
    folder.mkdir(parents=True, exist_ok=True)
    source = '/Game/ExampleContent/5_5_ChaosFlesh/Characters/Emil/Meshes/SM_EmilFat'
    target = '/Game/MyoArmRigProcess/Layers/SM_RightFatFullSource'
    before = source_file(source)
    checkpoint = folder/'fat-source.json'
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text(encoding='utf-8'))
        if record['source_file'] != before or record['derived_file'] != source_file(target):
            raise RuntimeError('A frozen full-detail fat source changed')
        return record
    mesh = copy_dynamic(unreal.load_asset(source))
    original = _topology(mesh, require_closed=True)
    planes = _planes()
    _cut(mesh, planes)
    mesh.compact_mesh()
    topology = _topology(mesh, require_closed=True)
    crop = _crop_report(mesh, planes)
    if unreal.EditorAssetLibrary.does_asset_exist(target):
        raise RuntimeError('An unfinished layer exists; inspect it before reusing the name')
    asset, outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
        mesh, target, unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
    if asset is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError('Cannot preserve the full-detail cropped fat source')
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    if source_file(source) != before:
        raise RuntimeError('The original fat source changed')
    record = dict(source=source, source_file=before, derived=target, derived_file=source_file(target),
        original_topology=original, topology=topology, crop=crop, crop_planes=planes,
        simplification=False, solver_accepted=False, production_cache_allowed=False,
        scope='Original detailed right-arm fat surface with documented shoulder cuts/caps only; no tissue solver or skin stage')
    checkpoint.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record
