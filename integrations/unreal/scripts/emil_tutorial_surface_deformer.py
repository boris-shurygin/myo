"""Private GPU embedding correction using existing native Optimus bindings.

No installed shader remapping or engine edits. The stock position kernel
already receives Parents and Offset; correct its result in this owned asset.
Require the inspected upstream formula so a future fixed engine fails closed.
"""

import ctypes
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import unreal

from emil_tutorial_aligned import DATA, ROOT, write
from emil_tutorial_interactive_assets import editor_only, file_record
from emil_tutorial_ml import _NativeTrainingAPI


def refs(value):
    return re.findall(r"'([^']+)'", value)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def flesh_uid(api, asset):
    result = set()
    for path in refs(api.property_text(asset,"ComputeGraphs")):
        graph = unreal.find_object(None,path)
        if graph and graph.get_class().get_name().endswith("ComputeGraph"):
            for index, interface_path in enumerate(refs(api.property_text(graph,"DataInterfaces"))):
                interface = unreal.find_object(None,interface_path)
                if interface.get_class().get_name()=="DIFleshDeformer":
                    # UE5.8 ComputeGraph.cpp GetUniqueDataInterfaceName:
                    # DI%d_%s, with DIFleshDeformer::GetClassName=FleshDeformer.
                    result.add(f"DI{index}_FleshDeformer")
    if len(result)!=1:
        raise RuntimeError("The compiled private graph has no unique native Flesh interface")
    return result.pop()


POSITION_HLSL = """// MYO_SURFACE_OFFSET_FIX_V2: full parent-triangle frame.
    // Read* wrappers map mesh-section indices. Tet helpers use native
    // condensed GPU parent indices and the verified data-interface UID.
    int4 OffsetParents = ReadParents(Index);
    float4 BaryWeights = ReadWeights(Index);
    float3 RestOffset = ReadOffset(Index);
    float3 A = ReadTetVertex_NATIVE_UID(OffsetParents.x);
    float3 B = ReadTetVertex_NATIVE_UID(OffsetParents.y);
    float3 C = ReadTetVertex_NATIVE_UID(OffsetParents.z);
    float3 D = ReadTetVertex_NATIVE_UID(OffsetParents.w);
    SimPosition = A*BaryWeights.x + B*BaryWeights.y + C*BaryWeights.z + D*BaryWeights.w;
    if (OffsetParents.w < 0 && any(RestOffset != 0))
    {
        float3 A0 = ReadRestTetVertex_NATIVE_UID(OffsetParents.x);
        float3 B0 = ReadRestTetVertex_NATIVE_UID(OffsetParents.y);
        float3 C0 = ReadRestTetVertex_NATIVE_UID(OffsetParents.z);
        float3 X0 = SafeNormalize(B0-A0);
        float3 Z0 = SafeNormalize(cross(B0-A0,C0-A0));
        float3 Y0 = cross(Z0,X0);
        float3 X1 = SafeNormalize(B-A);
        float3 Z1 = SafeNormalize(cross(B-A,C-A));
        float3 Y1 = cross(Z1,X1);
        float3 LocalOffset = float3(dot(RestOffset,X0),dot(RestOffset,Y0),dot(RestOffset,Z0));
        SimPosition -= LocalOffset.x*X1 + LocalOffset.y*Y1 + LocalOffset.z*Z1;
    }
"""


def prepare():
    editor_only()
    api = _NativeTrainingAPI()
    engine = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir()))
    shader = engine/"Plugins/Experimental/ChaosFlesh/Shaders/Private/DIFleshDeformer.ush"
    stock = engine/"Plugins/Experimental/ChaosFlesh/Content/Deformers/DG_FleshDeformer.uasset"
    original = {"shader_sha256":digest(shader), "deformer_sha256":digest(stock)}
    native = shader.read_text(encoding="utf-8-sig")
    if (native.count("Pos += GetRotatedOffsetVector(VertexIndex, Parents);") != 1
            or native.count("if(Offset[0] != 0 && Offset[1] != 0 && Offset[2] != 0)") != 1):
        raise RuntimeError("The inspected upstream offset implementation changed; review before applying the correction")
    root, directory = ROOT+"/RendererV5", DATA/"renderer-v5"
    path = root+"/DG_FleshSurfaceV5"
    asset = unreal.load_asset(path)
    if asset is None:
        asset = unreal.EditorAssetLibrary.duplicate_asset("/ChaosFlesh/Deformers/DG_FleshDeformer", path)
    if asset is None:
        raise RuntimeError("Cannot duplicate the private surface deformer")
    api.dlls["optimus"] = ctypes.PyDLL(str(engine/"Plugins/Animation/DeformerGraph/Binaries/Win64/UnrealEditor-OptimusCore.dll"))
    compile_graph = api._function("optimus","?Compile@UOptimusDeformer@@QEAA_NXZ",ctypes.c_bool,[ctypes.c_void_p])
    if not compile_graph(api.pointer(asset)):
        raise RuntimeError("Cannot inspect the compiled private graph interfaces")
    uid = flesh_uid(api,asset)
    position, normal, bound_guards, linked = 0, 0, 0, []
    for graph_path in refs(api.property_text(asset,"Graphs")):
        graph = unreal.find_object(None,graph_path)
        for node_path in refs(api.property_text(graph,"Nodes")):
            node = unreal.find_object(None,node_path)
            if node.get_class().get_name() != "OptimusNode_CustomComputeKernel":
                continue
            source = api.property_text(node,"ShaderSource.ShaderText")
            if "SimPosition = ReadEmbeddedPos(Index);" in source or "MYO_SURFACE_OFFSET_FIX_V2" in source:
                position += 1
                input_links = {}
                for link_path in refs(api.property_text(graph,"Links")):
                    link = unreal.find_object(None,link_path)
                    target = refs(api.property_text(link,"NodeInputPin"))
                    origin = refs(api.property_text(link,"NodeOutputPin"))
                    if len(target)==len(origin)==1:
                        input_links[target[0]] = origin[0]
                prefix = node_path+".Primary Group."
                embedded = input_links.get(prefix+"EmbeddedPos")
                if embedded is None or not embedded.endswith(".EmbeddedPos"):
                    raise RuntimeError("The position kernel has no unique native Flesh position input")
                interface = embedded.rsplit(".",1)[0]
                for name in ("Parents","Weights","Offset"):
                    target, origin = prefix+name, interface+"."+name
                    if target in input_links and input_links[target] != origin:
                        raise RuntimeError("The position/offset inputs use different Flesh data interfaces")
                    if target not in input_links:
                        pins = [unreal.find_object(None,p) for p in (origin,target)]
                        if any(p is None for p in pins) or not graph.call_method("AddLink",tuple(pins)):
                            raise RuntimeError("Cannot connect the existing native input "+name)
                        linked.append(name)
                start = source.index("// MYO_SURFACE_OFFSET_FIX_V2") if "MYO_SURFACE_OFFSET_FIX_V2" in source else source.index("SimPosition = ReadEmbeddedPos(Index);")
                end = source.index("    float4x4 SimToRender",start)
                source = source[:start]+POSITION_HLSL.replace("NATIVE_UID",uid)+source[end:]
            old = "float BlendFactor = saturate(dot(VertexColor, BlendMask));"
            if old in source:
                normal += 1
                source = source.replace(old,"float BlendFactor = 1.0; // MYO_GEOMETRIC_NORMALS_V1")
            elif "MYO_GEOMETRIC_NORMALS_V1" in source:
                normal += 1
            old_guard = "if (Index > ReadNumThreads().x) return;"
            if old_guard in source:
                bound_guards += source.count(old_guard)
                source = source.replace(old_guard,"if (Index >= ReadNumThreads().x) return;")
            if not api.import_property(node,"ShaderSource.ShaderText",source):
                raise RuntimeError("Cannot write the owned surface shader")
            if api.property_text(node,"ShaderSource.ShaderText") != source:
                raise RuntimeError("The owned shader FString did not round-trip")
    if position != 1 or normal != 1:
        raise RuntimeError("The expected native position/normal kernels were not found exactly once")
    if not compile_graph(api.pointer(asset)):
        raise RuntimeError("The private surface graph did not compile")
    if flesh_uid(api,asset)!=uid:
        raise RuntimeError("The native Flesh interface UID changed during graph compilation")
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False):
        raise RuntimeError("Cannot save the private surface graph")
    if original != {"shader_sha256":digest(shader),"deformer_sha256":digest(stock)}:
        raise RuntimeError("The installed Flesh renderer changed")
    return write(directory,"deformer.json", {
        "asset":asset.get_path_name(),"record":file_record(asset),"upstream":original,
        "added_existing_input_links":linked,"position_kernels":position,"normal_kernels":normal,
        "bounds_guards_corrected":bound_guards,"graph_compiled":True,
        "native_flesh_interface_uid":uid,"offset_frame":"Complete triangle frame, including in-plane rotation",
        "native_shader_status":"Pending: require all SM5 kernel successes and native render controls",
        "engine_modified":False,"shader_directory_remapping":False,"native_particles_modified":False,
        "render_embedding_corrected":True,"geometry_accepted":False,"ml_training_allowed":False})


def prepare_muscles():
    """Apply generated own-volume binding exceptions in a private GPU graph.

    The fixed, single-section source mesh is checked by hash and topology.
    These are renderer constants generated from all source components, not
    anatomy edits or per-pose corrections. The physical collection is unchanged.
    """
    editor_only()
    directory=DATA/"renderer-v5/muscles-own-volume-v2"
    info=json.loads((directory/"repair.json").read_text())
    mesh=unreal.load_asset(info["source_mesh"])
    mesh_record=file_record(mesh)
    if mesh_record["sha256"]!=info["source_mesh_sha256"]:
        raise RuntimeError("The source mesh changed; regenerate own-tissue render bindings")
    subsystem=unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    if subsystem.get_lod_count(mesh)!=1 or subsystem.get_num_sections(mesh,0)!=1:
        raise RuntimeError("The generated Index constants require the verified single-section LOD0")
    with np.load(info["bindings_npz"]) as archive:
        parents,weights,offsets,selected=[archive[k] for k in ("gpu_parents","weights","offsets","selected")]
    if len(parents)!=info["render_vertices"] or int(selected.sum())!=info["changed_render_rows"]:
        raise RuntimeError("The generated render binding table changed")
    def vector(kind,value):
        return kind+"("+",".join(str(int(v)) if kind=="int4" else format(float(v),".9g") for v in value)+")"
    lines=["    // MYO_MUSCLE_MEMBERSHIP_V2: native sparse GPU parents.","    switch (Index)","    {"]
    for row in np.flatnonzero(selected):
        lines += [f"    case {row}u:","        OffsetParents = "+vector("int4",parents[row])+";",
                  "        BaryWeights = "+vector("float4",weights[row])+";",
                  "        RestOffset = "+vector("float3",offsets[row])+"; break;"]
    lines += ["    default: break;","    }"]
    shader=POSITION_HLSL.replace("    float3 RestOffset = ReadOffset(Index);",
        "    float3 RestOffset = ReadOffset(Index);\n"+"\n".join(lines))
    root=ROOT+"/RendererV5";path=root+"/DG_MuscleSurfaceV5"
    asset=unreal.load_asset(path)
    if asset is None:
        asset=unreal.EditorAssetLibrary.duplicate_asset(root+"/DG_FleshSurfaceV5",path)
    api=_NativeTrainingAPI()
    engine=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir()))
    condensation=engine/"Plugins/Experimental/ChaosFlesh/Source/ChaosFleshEngine/Private/ChaosFlesh/ChaosFleshDeformerBufferManager.cpp"
    if digest(condensation)!="95c7321c16ff7554c5363402387f321a3c041d115d09b0363e477eea87e943d9":
        raise RuntimeError("Revalidate native GPU condensation after an engine change")
    api.dlls["optimus"]=ctypes.PyDLL(str(engine/"Plugins/Animation/DeformerGraph/Binaries/Win64/UnrealEditor-OptimusCore.dll"))
    compile_graph=api._function("optimus","?Compile@UOptimusDeformer@@QEAA_NXZ",ctypes.c_bool,[ctypes.c_void_p])
    if not compile_graph(api.pointer(asset)):raise RuntimeError("Cannot compile the owned muscle graph")
    uid=flesh_uid(api,asset);changed=0
    for graph_path in refs(api.property_text(asset,"Graphs")):
        graph=unreal.find_object(None,graph_path)
        for node_path in refs(api.property_text(graph,"Nodes")):
            node=unreal.find_object(None,node_path)
            if node.get_class().get_name()!="OptimusNode_CustomComputeKernel":continue
            source=api.property_text(node,"ShaderSource.ShaderText")
            if "MYO_SURFACE_OFFSET_FIX_V2" not in source:continue
            start=source.index("// MYO_SURFACE_OFFSET_FIX_V2");end=source.index("    float4x4 SimToRender",start)
            source=source[:start]+shader.replace("NATIVE_UID",uid)+source[end:]
            if not api.import_property(node,"ShaderSource.ShaderText",source) or api.property_text(node,"ShaderSource.ShaderText")!=source:
                raise RuntimeError("The owned muscle shader did not round-trip")
            changed+=1
    if changed!=1 or not compile_graph(api.pointer(asset)) or flesh_uid(api,asset)!=uid:
        raise RuntimeError("The generated muscle graph failed structural compilation")
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    return write(directory,"deformer.json",{"asset":asset.get_path_name(),"record":file_record(asset),
        "source_mesh_record":mesh_record,"source_sections":1,"source_lods":1,
        "changed_render_rows":int(selected.sum()),"native_flesh_interface_uid":uid,
        "gpu_particle_indexing":"Sorted nonnegative original parent IDs; native condensation verified",
        "native_condensation_source_sha256":digest(condensation),
        "physics_modified":False,"engine_modified":False,"shader_directory_remapping":False,
        "graph_compiled":True,"native_sm5_and_render_pending":True})


if "REQUEST" in globals():
    RESULT = prepare_muscles() if REQUEST.get("action")=="muscles" else prepare()
