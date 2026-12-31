"""Prepare verified native imports and independent Global models for InteractiveV1.

All UE actions are explicit function calls. Importing this module does not load
Unreal, launch a process, train a model, or change source anatomy/skeletons.
"""

import hashlib
import json
import math
from pathlib import Path
import struct
import sys


PROJECT = Path(__file__).resolve().parents[3]
CONTENT = PROJECT/"integrations/unreal/MyoD1/Content"
BASE = "/Game/Generated/EmilTutorialRight"
ROOT = BASE+"/InteractiveV1"
DATA = PROJECT/"data/epic/emil/tutorial-right/interactive"
FBX_DIRECTORY = PROJECT/".cache/unreal/interactive-fbx"
ANIMATION = ROOT+"/A_InteractiveTrainingV1"
CURVES = ("BicepsActivation","BrachialisActivation","TricepsActivation")
BONES = ("ulna_r",)
SOURCES = {"Muscles":BASE+"/SK_RightMusclesClosed", "Fat":BASE+"/SK_RightFatV1",
           "Skin":BASE+"/SK_RightSkinImportedV2"}
REVISION = 1


def _role(value):
    if value not in SOURCES:
        raise ValueError("Choose Muscles, Fat or Skin")
    return value


def mesh_path(role):
    return ROOT+"/SK_Right"+_role(role)+"ImportedV1"


def model_path(role):
    return ROOT+"/ML/MLD_"+_role(role)+"V1"


def _asset_file(value):
    path = value.get_path_name() if hasattr(value,"get_path_name") else str(value)
    package = path.split(".",1)[0]
    if not package.startswith("/Game/"):
        raise ValueError("Expected a saved /Game asset")
    filename = (CONTENT/package[len("/Game/"):]).with_suffix(".uasset").resolve()
    if not filename.is_relative_to(CONTENT.resolve()):
        raise ValueError("Asset path escapes project Content")
    return filename


def _fingerprint(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    return {"path":str(path),"sha256":digest,"size_bytes":path.stat().st_size}


def _write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(path)


def _editor():
    import unreal
    import emil_tutorial_ml as ml
    ml._editor_only()
    return unreal,ml


def _protected(ml):
    """Protect original render meshes, their skeleton and existing trained models."""
    paths = set(SOURCES.values())|{BASE+"/SK_RightSkinV1",BASE+"/SK_RightBones"}
    for name in ("MLD_RightSkinPoseV2","MLD_RightSkinCurvesV1","MLD_RightSkinCurvesV2"):
        value = BASE+"/ML/"+name
        if _asset_file(value).is_file(): paths.add(value)
    result = {str(_asset_file(path)):_fingerprint(_asset_file(path)) for path in sorted(paths)}
    import unreal
    source = ml._load(BASE+"/SK_RightBones",unreal.SkeletalMesh)
    filename = _asset_file(source.skeleton)
    result[str(filename)] = _fingerprint(filename)
    return result


def _assert_protected(before):
    for filename,record in before.items():
        if _fingerprint(filename)!=record:
            raise RuntimeError("A protected anatomy/skeleton/model package changed: "+filename)


def _curve_metadata(mesh):
    """Replace metadata only on a new owned mesh; the shared Skeleton stays read-only."""
    import unreal
    from emil_tutorial_curves import _metadata_class,_metadata_names
    if mesh.get_path_name().split(".",1)[0] not in {mesh_path(role) for role in SOURCES}:
        raise ValueError("Only a new InteractiveV1 mesh may receive its three curve identifiers")
    if set(_metadata_names(mesh))==set(CURVES): return
    host = unreal.new_object(unreal.Skeleton)
    for name in CURVES:
        if not host.add_curve_meta_data(unreal.Name(name),False):
            raise RuntimeError("Could not construct native curve metadata: "+name)
    cls = _metadata_class()
    source = next(value for value in host.get_editor_property("asset_user_data") if value.get_class()==cls)
    value = unreal.SystemLibrary.duplicate_object(source,mesh,unreal.Name("InteractiveMLCurves"))
    others = [item for item in mesh.get_editor_property("asset_user_data") if item.get_class()!=cls]
    mesh.set_editor_property("asset_user_data",others+[value])
    if set(_metadata_names(mesh))!=set(CURVES):
        raise RuntimeError("The owned imported mesh did not accept its native three-curve metadata")


def _copy_skin_source_tags(source,target):
    """UMetaData belongs to a package and is not inherited by duplicate_asset."""
    import unreal
    tags={name:unreal.EditorAssetLibrary.get_metadata_tag(source,name) for name in (
        "MyoSourceAsset","MyoSourceUAssetSHA256","MyoRoundtripVerified","MyoProvenance",
        "MyoNativeConversion","MyoFBXSHA256")}
    if (target.get_path_name().split(".",1)[0]!=mesh_path("Skin")
            or source.get_path_name().split(".",1)[0]!=SOURCES["Skin"]
            or tags["MyoSourceAsset"].split(".",1)[0]!=BASE+"/SK_RightSkinV1"
            or tags["MyoRoundtripVerified"]!="True" or not all(tags.values())
            or tags["MyoSourceUAssetSHA256"]!=_fingerprint(_asset_file(tags["MyoSourceAsset"]))["sha256"]):
        raise RuntimeError("Only the exact verified original SkinV2 provenance may be copied to its owned clone")
    for name,value in tags.items():
        unreal.EditorAssetLibrary.set_metadata_tag(target,name,value)
    return tags


def export_source(role):
    """Export one native ASCII FBX; never replace a different prior export."""
    role = _role(role)
    if role=="Skin":
        raise ValueError("Skin reuses a duplicate of verified native V2; no new FBX roundtrip is needed")
    unreal,ml = _editor()
    before = _protected(ml)
    try:
        source = ml._load(SOURCES[role],unreal.SkeletalMesh)
        source_record = _fingerprint(_asset_file(source))
        filename = FBX_DIRECTORY/(role.lower()+"-source.fbx")
        sidecar = filename.with_suffix(".fbx.provenance.json")
        if filename.exists() or sidecar.exists():
            if not filename.is_file() or not sidecar.is_file():
                raise RuntimeError("A partial native FBX export exists; use an explicit new revision")
            previous = json.loads(sidecar.read_text(encoding="utf-8"))
            if (previous.get("revision")!=REVISION or previous.get("source")!=source_record
                    or previous.get("fbx")!=_fingerprint(filename) or previous.get("role")!=role):
                raise RuntimeError("Existing native FBX export provenance differs")
            return dict(previous,reused_verified_export=True)
        FBX_DIRECTORY.mkdir(parents=True,exist_ok=True)
        options = unreal.FbxExportOption()
        for name,value in {"ascii":True,"level_of_detail":False,"collision":False,
                           "export_morph_targets":False,"force_front_x_axis":False,
                           "vertex_color":True}.items():
            options.set_editor_property(name,value)
        task = unreal.AssetExportTask()
        task.object,task.filename = source,str(filename)
        task.exporter,task.options = unreal.SkeletalMeshExporterFBX(),options
        task.automated,task.prompt,task.replace_identical = True,False,False
        if not unreal.Exporter.run_asset_export_task(task) or not filename.is_file():
            raise RuntimeError("Native ASCII FBX export failed: "+str(list(task.errors)))
        with filename.open("rb") as stream:
            if stream.read(24).startswith(b"Kaydara FBX Binary"):
                raise RuntimeError("The native exporter returned binary FBX instead of ASCII")
        result = {"revision":REVISION,"role":role,"source_asset":source.get_path_name(),
            "source":source_record,"fbx":_fingerprint(filename),"ascii":True,
            "engine":unreal.SystemLibrary.get_engine_version(),"source_geometry_changed":False}
        _write(sidecar,result)
        return result
    finally:
        _assert_protected(before)


def restore_source(role):
    """Pure file action: restore only exact coordinate/full-weight sharing."""
    role = _role(role)
    if role=="Skin": raise ValueError("Skin is copied from the verified native V2 import")
    source = FBX_DIRECTORY/(role.lower()+"-source.fbx")
    export = json.loads(source.with_suffix(".fbx.provenance.json").read_text(encoding="utf-8"))
    if export.get("role")!=role or export.get("fbx")!=_fingerprint(source):
        raise RuntimeError("The native ASCII source differs from its export manifest")
    destination = FBX_DIRECTORY/(role.lower()+"-shared.fbx")
    sidecar = destination.with_suffix(".fbx.provenance.json")
    if destination.exists() or sidecar.exists():
        if not destination.is_file() or not sidecar.is_file():
            raise RuntimeError("A partial shared FBX exists; use an explicit new revision")
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
        if (previous.get("source_sha256")!=export["fbx"]["sha256"]
                or previous.get("output_sha256")!=_fingerprint(destination)["sha256"]
                or previous.get("source_unchanged") is not True
                or previous.get("coordinates_unchanged") is not True
                or previous.get("exact_skin_weights_unchanged") is not True):
            raise RuntimeError("Existing shared FBX provenance differs")
        return dict(previous,reused_verified_sharing=True)
    sys.path.insert(0,str(PROJECT/"scripts"))
    from restore_emil_skin_sharing import restore_sharing
    return restore_sharing(source,destination,expected_points=None)


def prepare_fat_normal_proof():
    """Read exact built FBX corners on the host; no UE or source mesh writes.

    Epic's FBX exporter reads built SoftSkinVertex normals rather than raw
    MeshDescription normals. The importer then calls FVector3f::Normalize.
    Keep this expected attribute conversion separate from the geometry proof.
    """
    sharing = restore_source("Fat")
    source = Path(sharing["output"])
    before = _fingerprint(source)
    filename = FBX_DIRECTORY/"fat-native-normal-proof.bin"
    sidecar = filename.with_suffix(".bin.json")
    if filename.exists() or sidecar.exists():
        if not filename.is_file() or not sidecar.is_file():
            raise RuntimeError("A partial native normal proof exists")
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if record.get("revision")!=1 or record.get("fbx")!=before or record.get("binary")!=_fingerprint(filename):
            raise RuntimeError("Existing native normal proof provenance differs")
        return record
    sys.path.insert(0,str(PROJECT/"scripts"))
    from restore_emil_skin_sharing import parse_nodes,topology,child,array,scalar
    def f32(value): return struct.unpack("<f",struct.pack("<f",value))[0]
    try:
        text = source.read_text(encoding="utf-8")
        mesh,vertices,encoded,decoded,polygons = topology(text,parse_nodes(text))
        if any(end-start!=3 for start,end in polygons):
            raise RuntimeError("The native expected normals require triangles")
        layer = child(mesh,"LayerElementNormal")
        mapping = scalar(text,layer,"MappingInformationType")[0]
        if scalar(text,layer,"ReferenceInformationType")[0]!="Direct" or mapping not in ("ByVertice","ByPolygonVertex"):
            raise RuntimeError("Unsupported native normal mapping")
        normals = array(text,child(layer,"Normals"))[0]
        expected = len(vertices) if mapping=="ByVertice" else len(decoded)*3
        if len(normals)!=expected: raise RuntimeError("Native normal count disagrees with its mapping")
        minimum,maximum,unchanged_small = math.inf,0.,0
        with filename.open("xb") as stream:
            stream.write(b"MYOFBXN1"+struct.pack("<Q",len(polygons)))
            for corner,index in enumerate(decoded):
                offset = (index if mapping=="ByVertice" else corner)*3
                normal = [f32(float(normals[offset])),f32(-float(normals[offset+1])),f32(float(normals[offset+2]))]
                squared = f32(f32(f32(normal[0]*normal[0])+f32(normal[1]*normal[1]))+f32(normal[2]*normal[2]))
                length = math.sqrt(squared)
                minimum,maximum = min(minimum,length),max(maximum,length)
                # TVector<float>::Normalize leaves a too-small vector unchanged.
                if squared>1e-8:
                    scale = f32(1./length)
                    normal = [f32(value*scale) for value in normal]
                else: unchanged_small += 1
                position = (float(vertices[index*3]),-float(vertices[index*3+1]),float(vertices[index*3+2]))
                stream.write(struct.pack("<6f",*position,*normal))
        result = {"revision":1,"fbx":before,"binary":_fingerprint(filename),
            "triangles":len(polygons),"corners":len(decoded),"stride_floats_per_corner":6,
            "normalization":"FVector3f::Normalize: divide by length only when SquareSum > UE_SMALL_NUMBER (1e-8)",
            "normalization_source":"Engine/Source/Runtime/Core/Public/Math/Vector.h:1765",
            "export_source":"FbxSkeletalMeshExport.cpp:112-166; built LODModel.GetNonClothVertices().TangentZ",
            "import_source":"FbxSkeletalMeshImport.cpp:3729-3732; ConvertDir and FVector3f::Normalize",
            "coordinate_conversion":"Native FBX ConvertToFbxPos/ConvertDir: (x,-y,z)",
            "exported_normal_length_min":minimum,"exported_normal_length_max":maximum,
            "unchanged_small_normals":unchanged_small,"geometry_changed":False}
        _write(sidecar,result)
        return result
    finally:
        if _fingerprint(source)!=before: raise RuntimeError("Native FBX changed while preparing its normal proof")


def _verify_fat_roundtrip(source,target,ml):
    """Verify all geometry first, then every corner against native FBX normals."""
    from array import array
    proof_path = FBX_DIRECTORY/"fat-native-normal-proof.bin.json"
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    if (proof.get("revision")!=1 or proof.get("fbx")!=_fingerprint(FBX_DIRECTORY/"fat-shared.fbx")
            or proof.get("binary")!=_fingerprint(FBX_DIRECTORY/"fat-native-normal-proof.bin")):
        raise RuntimeError("The native FBX normal expectation changed")
    raw_normals = source["normals"]
    nonunit,min_raw = 0,math.inf
    for triangle in raw_normals:
        for normal in triangle:
            length = math.sqrt(sum(value*value for value in normal))
            min_raw = min(min_raw,length)
            nonunit += abs(length-1.)>1e-4
    geometry = dict(source)
    geometry.pop("normals")
    comparison = dict(target)
    comparison.pop("normals")
    verified = ml._verify_roundtrip(geometry,comparison)
    def rotate(points,normals):
        offset = min(range(3),key=lambda start:points[start:]+points[:start])
        return tuple(points[offset:]+points[:offset]),normals[offset:]+normals[:offset]
    with Path(proof["binary"]["path"]).open("rb") as stream:
        if stream.read(8)!=b"MYOFBXN1" or struct.unpack("<Q",stream.read(8))[0]!=len(target["triangles"]):
            raise RuntimeError("Native FBX normal expectation header differs")
        values = array("f")
        values.fromfile(stream,len(target["triangles"])*18)
        if stream.read(1): raise RuntimeError("Unexpected native normal proof tail")
    if sys.byteorder!="little": values.byteswap()
    faces = {}
    for start in range(0,len(values),18):
        positions=[tuple(values[start+offset:start+offset+3]) for offset in (0,6,12)]
        normals=[tuple(values[start+offset:start+offset+3]) for offset in (3,9,15)]
        key,normals = rotate(positions,normals)
        faces.setdefault(key,[]).append(normals)
    maximum = 0.
    for triangle,normals in zip(target["triangles"],target["normals"]):
        key,actual = rotate([target["positions"][index] for index in triangle],normals)
        choices=[]
        for index,expected in enumerate(faces.get(key,())):
            error=max(abs(x-y) for first,second in zip(expected,actual) for x,y in zip(first,second))
            if error<=1e-5: choices.append((error,index))
        if not choices:
            raise RuntimeError("Derived Fat corner normals do not equal the official native FBX conversion")
        error,index=min(choices)
        maximum=max(maximum,error)
        faces[key].pop(index)
    if any(faces.values()): raise RuntimeError("The Fat normal proof did not cover all native FBX corners")
    verified["native_fbx_corner_normals"]={"ok":True,"corners":proof["corners"],
        "max_component_error":maximum,"tolerance":1e-5,"proof":_fingerprint(proof_path),
        "raw_source_nonunit_corners_1e4":nonunit,"raw_source_normal_length_min":min_raw,
        "built_exported_normals_used":True,"raw_normals_equal_is_not_claimed":True,
        "normalization":proof["normalization"],"source_mesh_changed":False}
    return verified


def _verify_mapping(mesh,role,expected_points,ml):
    parts = ml.source_geometry_part_count(mesh)
    import unreal
    previous = unreal.load_asset(ROOT+"/ML/MLD_ImportMap"+role+"V1")
    if previous is not None:
        if role!="Fat" or ml._model(previous).get_editor_property("skeletal_mesh")!=mesh:
            raise RuntimeError("Only the exact prior owned Fat mesh mapping audit may be reused")
        audit = ml.inspect(previous)
    else:
        audit = ml.inspect_mesh(mesh,ROOT,"MLD_ImportMap"+role+"V1")
    mapping = audit["mesh_to_import_vertex_map"]
    if (parts!=1 or audit["cached_native_base_vertices"]!=expected_points
            or mapping["nonnegative"] is not True or mapping["min"]!=0
            or mapping["max"]>=expected_points or mapping["unique_imported_vertices"]!=expected_points):
        raise RuntimeError("Native source parts/imported point count/vertex map do not match the actual import")
    return {"native_source_geometry_parts":parts,"native_imported_point_count":expected_points,
            "native_vertex_map":mapping,"native_mapping_audit":audit["asset"]}


def _geometry_record(mesh,ml):
    """Hash the complete native source snapshot without a giant JSON string."""
    value = ml._snapshot(mesh,include_normals=True)
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True,separators=(",",":"),allow_nan=False).iterencode(value):
        digest.update(part.encode("utf-8"))
    return {"sha256":digest.hexdigest(),"representation":"native LOD0 source snapshot, sorted compact JSON",
        "vertices":len(value["positions"]),"triangles":len(value["triangles"]),"bones":len(value["reference"]),
        "fields":["reference","positions","weights","triangles","uvs","uv_count","normals"]}


def _verify_import_or_render_revision(role,mesh,previous):
    current = _fingerprint(_asset_file(mesh))
    if current==previous.get("derived"):
        return
    path = DATA/("ml-"+role.lower()+"-render-prepare.json")
    if not path.is_file():
        raise RuntimeError("The imported mesh changed without a verified owned render-preparation journal")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("role")!=role or record.get("revision")!=REVISION
            or record.get("original_import")!=previous.get("derived")
            or record.get("before")!=previous.get("derived")
            or record.get("after")!=current or record.get("geometry_before")!=record.get("geometry_after")
            or record.get("geometry_before",{}).get("bones")!=87 or record.get("verified") is not True):
        raise RuntimeError("The imported mesh does not match its verified render-settings revision")


def repair_skin_provenance():
    """Repair only the original verified clone's missing package metadata."""
    unreal,ml=_editor()
    protected=_protected(ml)
    path=DATA/"ml-skin-import.json"
    previous=json.loads(path.read_text(encoding="utf-8"))
    source=ml._load(SOURCES["Skin"],unreal.SkeletalMesh)
    target=ml._load(mesh_path("Skin"),unreal.SkeletalMesh)
    before=_fingerprint(_asset_file(target))
    if (previous.get("role")!="Skin" or previous.get("verified") is not True
            or previous.get("source")!=_fingerprint(_asset_file(source)) or previous.get("derived")!=before
            or unreal.EditorAssetLibrary.get_metadata_tag(target,"MyoSourceAsset")
            or (DATA/"ml-skin-render-prepare.json").exists()):
        raise RuntimeError("Repair only the unchanged owned pre-render Skin clone with missing source tags")
    try:
        verified=ml._verify_roundtrip(ml._snapshot(source,include_normals=True),ml._snapshot(target,include_normals=True))
        geometry_before=_geometry_record(target,ml)
        tags=_copy_skin_source_tags(source,target)
        if ml._interactive_imported_role(target)!="Skin" or target.skeleton!=source.skeleton:
            raise RuntimeError("The repaired clone did not retain its verified identity")
        if not unreal.EditorAssetLibrary.save_loaded_asset(target,only_if_is_dirty=False):
            raise RuntimeError("Cannot save the owned Skin package provenance")
        geometry_after=_geometry_record(target,ml)
        if geometry_after!=geometry_before:
            raise RuntimeError("Copying Skin package metadata changed source geometry")
        current=_fingerprint(_asset_file(target))
        record={"kind":"Copy exact verified V2 package metadata onto its owned clone",
            "before":before,"after":current,"copied_tags":tags,
            "geometry_before":geometry_before,"geometry_after":geometry_after,"verification":verified,
            "original_source_packages_unchanged":True}
        previous.update(derived=current,metadata_repair=record)
        _assert_protected(protected)
        _write(path,previous)
        return record
    finally:
        _assert_protected(protected)


def import_role(role,*,resume_owned_failed=False):
    """Import only a new owned role, or duplicate the already verified skin V2."""
    role = _role(role)
    unreal,ml = _editor()
    protected = _protected(ml)
    provenance = DATA/("ml-"+role.lower()+"-import.json")
    destination = mesh_path(role)
    source = ml._load(SOURCES[role],unreal.SkeletalMesh)
    audit_path = ROOT+"/ML/MLD_ImportMap"+role+"V1"
    existing = unreal.load_asset(destination)
    resume_fat = existing is not None and role=="Fat" and resume_owned_failed and not provenance.exists()
    if resume_owned_failed and not resume_fat:
        raise RuntimeError("Only the explicitly owned failed Fat import may be resumed")
    if existing is not None and not resume_fat:
        if not provenance.is_file():
            raise RuntimeError("Unverified owned mesh exists without its import provenance")
        previous = json.loads(provenance.read_text(encoding="utf-8"))
        if (previous.get("role")!=role or previous.get("source")!=_fingerprint(_asset_file(source))
                or previous.get("verified") is not True or ml._interactive_imported_role(existing)!=role):
            raise RuntimeError("Existing interactive import differs from its verified source")
        _verify_import_or_render_revision(role,existing,previous)
        standard_source = ml._load(unreal.EditorAssetLibrary.get_metadata_tag(existing,"MyoSourceAsset"),unreal.SkeletalMesh)
        ml._reuse_imported_skin(standard_source,existing)
        _assert_protected(protected)
        return dict(previous,reused_verified_import=True)
    if not resume_fat and (unreal.EditorAssetLibrary.does_asset_exist(destination) or unreal.EditorAssetLibrary.does_asset_exist(audit_path)):
        raise RuntimeError("New role/audit package must be unused before native import")
    result = {"revision":REVISION,"role":role,"source_asset":source.get_path_name(),
        "source":_fingerprint(_asset_file(source)),"derived_asset":destination,"verified":False}
    try:
        before = ml._snapshot(source,include_normals=True)
        if role=="Skin":
            if unreal.EditorAssetLibrary.get_metadata_tag(source,"MyoRoundtripVerified")!="True":
                raise RuntimeError("The original native SkinV2 import has not been verified")
            imported = unreal.EditorAssetLibrary.duplicate_asset(source.get_path_name(),destination)
            if imported is None: raise RuntimeError("Could not duplicate the verified native SkinV2")
            _copy_skin_source_tags(source,imported)
            expected_points = 11141
            result["conversion"] = "Duplicate verified native skin V2; retain actual import/source-part metadata"
        else:
            sharing = restore_source(role)
            filename = Path(sharing["output"]).resolve()
            if not filename.is_relative_to(FBX_DIRECTORY.resolve()):
                raise ValueError("Restored FBX must remain in the owned workspace directory")
            expected_points = int(sharing["shared_control_points"])
            if resume_fat:
                imported = existing
                import_data = imported.get_editor_property("asset_import_data")
                if [Path(value).resolve() for value in import_data.extract_filenames()]!=[filename]:
                    raise RuntimeError("The owned failed Fat import does not name the exact verified shared FBX")
                result["resumed_owned_failed_native_import"] = _fingerprint(_asset_file(imported))
                _write(DATA/"ml-fat-import-pending.json",dict(result,status="verifying_owned_native_import"))
            else:
                imported = ml._import_fbx_native(source,filename,ROOT,destination.rsplit("/",1)[-1])
            result.update(conversion="Native ASCII FBX with exact position/full-weight control-point sharing",
                fbx=_fingerprint(filename),sharing_report=_fingerprint(filename.with_suffix(".fbx.provenance.json")))
        after = ml._snapshot(imported,include_normals=True)
        verification = (_verify_fat_roundtrip(before,after,ml) if role=="Fat" else ml._verify_roundtrip(before,after))
        if imported.skeleton!=source.skeleton:
            raise RuntimeError("The role import did not retain its original complete Skeleton")
        canonical = ml._load(BASE+"/SK_RightBones",unreal.SkeletalMesh)
        if imported.skeleton!=canonical.skeleton or len(ml._reference(imported))!=87:
            raise RuntimeError("Interactive roles must share the source87-bone Skeleton")
        result.update(_verify_mapping(imported,role,expected_points,ml))
        _curve_metadata(imported)
        if role!="Skin":
            for name,value in {"MyoSourceAsset":source.get_path_name(),
                "MyoSourceUAssetSHA256":result["source"]["sha256"],
                "MyoRoundtripVerified":"True","MyoProvenance":str(provenance)}.items():
                unreal.EditorAssetLibrary.set_metadata_tag(imported,name,value)
        for name,value in {"MyoInteractiveRole":role,"MyoInteractiveSourceParts":"1",
            "MyoInteractivePointCount":str(expected_points),"MyoInteractiveImportProvenance":str(provenance)}.items():
            unreal.EditorAssetLibrary.set_metadata_tag(imported,name,value)
        if not unreal.EditorAssetLibrary.save_loaded_asset(imported,only_if_is_dirty=False):
            raise RuntimeError("Could not save the verified owned role and its curve metadata")
        result.update(verified=True,verification=verification,derived=_fingerprint(_asset_file(imported)),
            source_skeleton=source.skeleton.get_path_name(),curve_order=list(CURVES),geometry_edited=False,
            source_packages_unchanged=True)
        _assert_protected(protected)
        _write(provenance,result)
        if resume_fat:
            _write(DATA/"ml-fat-import-pending.json",{"revision":REVISION,"role":"Fat",
                "status":"verified","import_provenance":_fingerprint(provenance),
                "original_owned_import":result["resumed_owned_failed_native_import"],
                "verified_derived":result["derived"]})
        return result
    finally:
        _assert_protected(protected)


def _verify_interrupted_fat(asset,mesh,animation,cache,ml):
    """Resume only the exact untrained owned package interrupted by its guard."""
    import unreal
    journal=DATA/"ml-fat-interrupted-prepare.json"
    record=json.loads(journal.read_text(encoding="utf-8"))
    if (record.get("role")!="Fat" or record.get("stop_reason")!="job_commit_reserve"
            or asset.get_path_name().split(".",1)[0]!=model_path("Fat")
            or record.get("partial_model")!=_fingerprint(_asset_file(asset))
            or record.get("mesh")!=_fingerprint(_asset_file(mesh))
            or record.get("animation")!=_fingerprint(_asset_file(animation))
            or record.get("geometry_cache")!=_fingerprint(_asset_file(cache))):
        raise RuntimeError("The interrupted Fat preparation no longer matches its exact guard journal")
    inspected=ml.inspect(asset)
    if (inspected["skin_mesh"]!=mesh.get_path_name() or inspected["input_bones"]!=list(BONES)
            or inspected["input_curves"] or inspected["native_network_present"]
            or inspected["num_iterations"]!=20000 or len(inspected["training_inputs"])!=1):
        raise RuntimeError("The interrupted Fat model differs from the saved pre-render preparation")
    entry=inspected["training_inputs"][0]
    if (entry["animation"]!=animation.get_path_name() or entry["geometry_cache"]!=cache.get_path_name()
            or not entry["enabled"] or not entry["use_custom_range"]
            or [entry["start_frame"],entry["end_frame"]]!=[0,54]
            or unreal.EditorAssetLibrary.find_asset_data(asset.get_path_name()).get_tag_value(unreal.Name("MLDeformer.IsTrained"))=="True"):
        raise RuntimeError("The interrupted Fat model contains different or already trained inputs")
    return {"journal":_fingerprint(journal),"native_untrained_partial_verified":True}


def set_fat_batch16():
    """Official training parameter only; keep the prepared geometry and network."""
    unreal,ml=_editor()
    if getattr(ml._native_training_context(),"active_training",None):
        raise RuntimeError("Wait until training ends before changing its batch size")
    asset=ml._load(model_path("Fat"),unreal.MLDeformerAsset)
    model=ml._model(asset)
    path=DATA/"ml-fat-prepare.json"
    previous=json.loads(path.read_text(encoding="utf-8"))
    imported=json.loads((DATA/"ml-fat-import.json").read_text(encoding="utf-8"))
    mesh=model.get_editor_property("skeletal_mesh")
    _verify_import_or_render_revision("Fat",mesh,imported)
    inspected=ml.inspect(asset)
    if (model.get_editor_property("mode")!=unreal.NeuralMorphMode.GLOBAL
            or model.get_editor_property("global_num_morph_targets")!=32
            or model.get_editor_property("global_num_hidden_layers")!=2
            or model.get_editor_property("global_num_neurons_per_layer")!=128
            or model.get_editor_property("num_iterations")!=20000
            or inspected["input_bones"]!=list(BONES) or inspected["input_curves"]!=list(CURVES)
            or inspected["native_network_present"]
            or unreal.EditorAssetLibrary.find_asset_data(asset.get_path_name()).get_tag_value(unreal.Name("MLDeformer.IsTrained"))=="True"
            or any(_fingerprint(record["path"])!=record for record in previous["sources"].values())):
        raise RuntimeError("Change batch size only on the exact saved untrained Global Fat contract")
    current=int(model.get_editor_property("batch_size"))
    journal=DATA/"ml-fat-batch16.json"
    if current==16:
        record=json.loads(journal.read_text(encoding="utf-8"))
        if record.get("after")!=_fingerprint(_asset_file(asset)):
            raise RuntimeError("The saved batch16 Fat model differs from its revision journal")
        return dict(record,reused_verified_batch16=True)
    if current!=128:
        raise RuntimeError("Expected the documented original native batch size128")
    protected=_protected(ml)
    for role in ("Muscles","Skin"):
        filename=_asset_file(model_path(role))
        protected[str(filename)]=_fingerprint(filename)
    before=_fingerprint(_asset_file(asset))
    try:
        model.set_editor_property("batch_size",16)
        if not unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False):
            raise RuntimeError("Cannot save the owned Fat batch16 parameter")
        after=_fingerprint(_asset_file(asset))
        record={"revision":REVISION,"role":"Fat","batch_size_before":128,"batch_size_after":16,
            "reason":"The first Adam step at batch128 exceeded the unchanged job commit reserve",
            "before":before,"after":after,"optimizer_rerun_from_checkpoint":False,
            "hidden_layers":2,"neurons_per_hidden_layer":128,"global_morph_targets":32,
            "num_iterations":20000,"training_sources_unchanged":True,"geometry_or_render_changed":False}
        previous.update(batch_size=16,batch_size_override=record,model=ml.inspect(asset))
        _write(path,previous)
        _write(journal,record)
        return record
    finally:
        _assert_protected(protected)


def prepare_role(role,geometry_cache_path,frame_end=None,*,num_iterations=20000,training_device=None,
                 recover_interrupted=False):
    """Configure one new Global32 model; the native toolkit performs training later."""
    role = _role(role)
    unreal,ml = _editor()
    if num_iterations<20000:
        raise ValueError("Use at least20000 native optimizer iterations")
    prefix = ROOT+"/Datasets/"+role+"/"
    if not str(geometry_cache_path).split(".",1)[0].startswith(prefix):
        raise ValueError("Each role needs its own native Geometry Cache under InteractiveV1/Datasets/<role>")
    imported = import_role(role)
    mesh = ml._load(mesh_path(role),unreal.SkeletalMesh)
    animation = ml._load(ANIMATION,unreal.AnimSequence)
    cache = ml._load(geometry_cache_path,unreal.GeometryCache)
    first,last = int(cache.get_editor_property("start_frame")),int(cache.get_editor_property("end_frame"))
    if first!=0 or frame_end is not None and int(frame_end)!=last or last<1:
        raise RuntimeError("Use the actual complete native role cache range0..N-1")
    protected = _protected(ml)
    before_inputs = {"animation":_fingerprint(_asset_file(animation)),"geometry_cache":_fingerprint(_asset_file(cache))}
    result_path = DATA/("ml-"+role.lower()+"-prepare.json")
    try:
        asset = unreal.load_asset(model_path(role))
        recovered=None
        if recover_interrupted:
            if role!="Fat" or asset is None or result_path.exists():
                raise RuntimeError("Explicit preparation recovery is restricted to the owned interrupted Fat model")
            recovered=_verify_interrupted_fat(asset,mesh,animation,cache,ml)
        if asset is not None and recovered is None:
            if not result_path.is_file():
                raise RuntimeError("An owned ML asset already exists without its preparation manifest")
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if (previous.get("sources")!=before_inputs or previous.get("input_bones")!=list(BONES)
                    or previous.get("input_curves")!=list(CURVES)
                    or previous.get("global_morph_targets")!=32 or previous.get("num_iterations")!=num_iterations):
                raise RuntimeError("Existing role model needs an explicit new dataset/model revision")
            model = ml._model(asset)
            inspected = ml.inspect(asset)
            if (model.get_editor_property("mode")!=unreal.NeuralMorphMode.GLOBAL
                    or model.get_editor_property("skeletal_mesh")!=mesh
                    or model.get_editor_property("global_num_morph_targets")!=32
                    or model.get_editor_property("global_num_hidden_layers")!=2
                    or model.get_editor_property("global_num_neurons_per_layer")!=128
                    or role=="Fat" and (model.get_editor_property("batch_size")!=16 or previous.get("batch_size")!=16)
                    or model.get_editor_property("num_iterations")!=num_iterations
                    or inspected["input_bones"]!=list(BONES) or inspected["input_curves"]!=list(CURVES)
                    or len(inspected["training_inputs"])!=1):
                raise RuntimeError("Existing role model no longer matches its Global32 import")
            entry = inspected["training_inputs"][0]
            if (entry["animation"]!=animation.get_path_name() or entry["geometry_cache"]!=cache.get_path_name()
                    or entry["start_frame"]!=first or entry["end_frame"]!=last or not entry["enabled"]
                    or not entry["use_custom_range"]
                    or training_device is not None and inspected["training_device"]!=training_device):
                raise RuntimeError("Existing Global model no longer uses its complete native role dataset")
            return dict(previous,reused_verified_model=True,model=inspected)
        geometry_before = _geometry_record(mesh,ml)
        mesh_before = _fingerprint(_asset_file(mesh))
        ml.prepare(mesh,animation,cache,ROOT,"MLD_"+role+"V1",bone_names=list(BONES),
                   num_iterations=num_iterations,frame_start=0,frame_end=last)
        asset = ml._load(model_path(role),unreal.MLDeformerAsset)
        model = ml._model(asset)
        for name,value in {"mode":unreal.NeuralMorphMode.GLOBAL,"global_num_morph_targets":32,
                           "global_num_hidden_layers":2,"global_num_neurons_per_layer":128,
                           "enable_bone_masks":False}.items():
            model.set_editor_property(name,value)
        if role=="Fat": model.set_editor_property("batch_size",16)
        bones = ml.set_bones_native(asset,list(BONES),list(CURVES))
        rendering = ml.prepare_rendering(asset,ROOT,training_device=training_device)
        geometry_after = _geometry_record(mesh,ml)
        from emil_tutorial_curves import _metadata_names
        if (geometry_before!=geometry_after or mesh.skeleton.get_path_name()!=imported["source_skeleton"]
                or set(_metadata_names(mesh))!=set(CURVES)):
            raise RuntimeError("Owned render preparation changed native geometry, skin weights, Skeleton or curve metadata")
        _write(DATA/("ml-"+role.lower()+"-render-prepare.json"),{"revision":REVISION,"role":role,
            "verified":True,"original_import":imported["derived"],"before":mesh_before,
            "after":_fingerprint(_asset_file(mesh)),"geometry_before":geometry_before,"geometry_after":geometry_after,
            "allowed_changes":["own material references","default mesh deformer"],"source_packages_changed":False})
        if (bones["input_bones"]!=list(BONES) or bones["input_curves"]!=list(CURVES)
                or bones["mesh_to_import_vertex_map"]["nonnegative"] is not True):
            raise RuntimeError("Native model did not retain its exact bone/curve input order")
        reference = ml._reference(mesh)
        signature = hashlib.sha256(json.dumps(reference,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        result = {"revision":REVISION,"role":role,"asset":asset.get_path_name(),
            "mesh":mesh.get_path_name(),"import_provenance":str(DATA/("ml-"+role.lower()+"-import.json")),
            "sources":before_inputs,"source_skeleton":mesh.skeleton.get_path_name(),
            "source_bone_count":len(reference),"reference_rig_sha256":signature,
            "input_bones":list(BONES),"input_curves":list(CURVES),
            "input_order":"ulna_r rotation columns0/1 (6 floats), then BicepsActivation, BrachialisActivation, TricepsActivation",
            "network_input_floats":9,"mode":"Global","global_morph_targets":32,
            "global_hidden_layers":2,"global_neurons_per_layer":128,
            "native_local_masks":False,"num_iterations":num_iterations,
            "batch_size":int(model.get_editor_property("batch_size")),
            "native_frame_range":[first,last],"native_samples":last-first+1,
            "model":ml.inspect(asset),"rendering":rendering,"import":imported,
            "trained":False,"optimizer_started":False,"physics_feedback":False}
        if recovered: result["recovered_interrupted_prepare"]=recovered
        _write(result_path,result)
        return result
    finally:
        _assert_protected(protected)
        if {"animation":_fingerprint(_asset_file(animation)),"geometry_cache":_fingerprint(_asset_file(cache))}!=before_inputs:
            raise RuntimeError("A native training animation or Geometry Cache changed during preparation")


def dispatch(request):
    action,role = request["action"],request["role"]
    if action=="export": return export_source(role)
    if action=="restore": return restore_source(role)
    if action=="import": return import_role(role)
    if action=="repair_skin_provenance":
        if role!="Skin": raise ValueError("Only the owned Skin clone can receive its exact source metadata")
        return repair_skin_provenance()
    if action=="fat_batch16":
        if role!="Fat": raise ValueError("Only the owned untrained Fat model receives the explicit batch override")
        return set_fat_batch16()
    if action=="finish_fat_import":
        if role!="Fat": raise ValueError("Only the owned Fat import can be resumed")
        return import_role(role,resume_owned_failed=True)
    if action=="prepare":
        return prepare_role(role,request["geometry_cache"],request.get("frame_end"),
            num_iterations=request.get("num_iterations",20000),training_device=request.get("training_device"),
            recover_interrupted=request.get("recover_interrupted",False))
    raise ValueError("Choose export, restore, import or prepare")
