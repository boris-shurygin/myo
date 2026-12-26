"""Explicit passive biceps end attachments on unchanged native Emil geometry."""

import json
from pathlib import Path
import sys

import numpy as np
import unreal

from emil_flesh import Graph
from emil_tutorial_aligned import DATA, ROOT, BASE, write
from emil_tutorial_interactive_assets import editor_only, file_record

sys.path.insert(0,str(DATA.parents[4]))
from scripts.analyze_emil_inversions import NativeCollection
from scripts.emil_attachment_plan import hard_pin_sweep, same_bone_weights


def bone_driver(root, source, name, bone_index):
    """A hidden weight carrier, not replacement anatomical bone geometry.

    The native v2 binding reads its weights at explicitly selected tissue
    points. Rest positions retain their bone-local offset. All 87 bones remain.
    """
    path = root+"/SK_AttachmentWeightSurface_"+name
    asset = unreal.load_asset(path)
    if asset is None:
        seed = unreal.DynamicMesh()
        _,outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(source,seed,
            unreal.GeometryScriptCopyMeshFromAssetOptions(),unreal.GeometryScriptMeshReadLOD())
        if outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot copy the verified Emil reference bones")
        # Retain the source bone surface for a bounded native spatial search;
        # change only this private carrier's weights, never the displayed bones.
        mesh = seed
        unreal.GeometryScript_BoneWeights.mesh_create_bone_weights(mesh)
        unreal.GeometryScript_BoneWeights.set_all_vertex_bone_weights(mesh,[unreal.GeometryScriptBoneWeight(bone_index=bone_index,weight=1.)])
        asset,outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            mesh,source.skeleton,path,unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                enable_recompute_normals=True,enable_recompute_tangents=True,use_mesh_bone_proportions=True))
        if asset is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create a private bone weight carrier")
    from emil_bench import reference
    actual,expected = reference(asset),reference(source)
    if (len(actual)!=87 or any(a["name"]!=b["name"] or a["parent"]!=b["parent"] for a,b in zip(actual,expected))
            or any(not np.allclose(a[k],b[k],rtol=0,atol=1e-5) for a,b in zip(actual,expected)
                   for k in ("local_position_cm","global_position_cm","local_rotation_xyzw","global_rotation_xyzw","local_scale"))):
        raise RuntimeError("A private attachment carrier changed the Emil reference skeleton")
    unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False)
    return asset


def prepare(root,directory):
    editor_only()
    if (directory/"coupled.json").exists():
        info=json.loads((directory/"coupled.json").read_text())
        if file_record(unreal.load_asset(info["flesh"]))!=info["flesh_record"]:
            raise RuntimeError("The painted attachment checkpoint changed")
        return info
    source=json.loads((DATA/"attachments-v5/source-guided-free-049/coupled.json").read_text())
    asset=unreal.load_asset(source["flesh"]);before=file_record(asset)
    if before!=source["flesh_record"]:
        raise RuntimeError("The verified free-transition collection changed")
    fibers=unreal.load_asset(BASE+"/Flesh_MusclesFibersClosed");fiber_record=file_record(fibers)
    old,paint=NativeCollection(before["path"]),NativeCollection(fiber_record["path"])
    rest=old.read("Vertices","Vertex",1,3)
    muscle_rest=paint.read("Vertices","Vertex",1,3)
    cells=old.read("Tetrahedral","Tetrahedron",33,4,"<i4")
    muscle_cells=paint.read("Tetrahedral","Tetrahedron",33,4,"<i4")
    if not np.array_equal(rest[:len(muscle_rest)],muscle_rest) or not np.array_equal(cells[:len(muscle_cells)],muscle_cells):
        raise RuntimeError("The saved source paint does not belong to these native muscle volumes")
    origin,insertion=[np.flatnonzero(paint.read("Vertices",name,9).ravel()>.5) for name in ("Origin","Insertion")]
    geometry=source["native_audit"]["geometries"]
    ends=np.cumsum([g["VertexCount"] for g in geometry]);starts=np.r_[0,ends[:-1]]
    groups=np.searchsorted(ends,np.r_[origin,insertion],side="right")
    if len(origin)!=173 or len(insertion)!=125 or set(groups)!={24} or np.intersect1d(origin,insertion).size:
        raise RuntimeError("The inspected biceps source paint changed")
    fixed=old.read("Vertices","KinematicWeight",9).ravel()==1
    original_info=json.loads((DATA/"attachments-v5/vector-frontier/coupled.json").read_text())
    original=NativeCollection(original_info["source_record"]["path"])
    original_fixed=original.read("Vertices","KinematicWeight",9).ravel()==1
    restored=np.concatenate([np.flatnonzero(original_fixed[lo:hi])+lo for lo,hi in zip(starts[:-1],ends[:-1])
                             if original_fixed[lo:hi].any() and not fixed[lo:hi].any()])
    if len(restored)!=9:
        raise RuntimeError("The two inspected regions with lost direct bone attachment changed")
    biceps=np.arange(starts[24],ends[24])
    expected=fixed.copy();expected[biceps]=False;expected[np.r_[origin,insertion,restored]]=True
    delta=np.zeros(len(rest));delta[biceps]=-fixed[biceps].astype(float)
    bones=unreal.load_asset(ROOT+"/PassiveBound/SK_RightBones")
    protected=[(a,file_record(a)) for a in (asset,fibers,bones,bones.skeleton)]
    rig=json.loads((DATA/"passive-bound/rig.json").read_text())
    names=[b["name"] for b in rig["reference"]]
    # Emil's 87-bone rig has no independent scapula/radius transform. Its
    # clavicle group drives the shoulder girdle and ulna drives both forearm
    # bones in this fixed-wrist bench. Never bind the tendon to hand_r instead.
    drivers={name:bone_driver(root,bones,name,names.index(name)) for name in ("clavicle_r","ulna_r","humerus_r")}
    graph=Graph(root,"PaintedDirectAttachments")
    node=graph.node("FGetFleshAssetDataflowNode","UnchangedDetailedRig",FleshAsset=source["flesh"])
    release=graph.node("FDataflowCollectionAddScalarVertexPropertyNode","FreeBicepsBelly",Name="KinematicWeight",
        TargetGroup='(Name="Vertices")',OverrideType="AddDifference",VertexWeights="("+",".join(map(str,delta.tolist()))+")")
    graph.wire(node,release,"Output");last=release
    for label,indices,bone in (("BicepsOrigin",origin,"clavicle_r"),("BicepsInsertion",insertion,"ulna_r"),
                               ("RetainedSmallOrigins",restored,"humerus_r")):
        values=np.zeros(len(rest));values[indices]=1
        attribute=graph.node("FDataflowCollectionAddScalarVertexPropertyNode","Paint"+label,Name="Myo"+label,
            TargetGroup='(Name="Vertices")',OverrideType="ReplaceAll",VertexWeights="("+",".join(map(str,values.tolist()))+")")
        graph.wire(last,attribute)
        choose=graph.node("FCollectionVertexSelectionCustomDataflowNode",label+"Selection",
            VertexIndicies=" ".join(map(str,indices.tolist())))
        graph.wire(attribute,choose)
        bind=graph.node("FSetFleshBonePositionTargetBindingDataflowNode_v2",label+"ToBone",
            SkeletalMeshIn=drivers[bone].get_path_name(),SearchRadius=12.,
            SkeletalBindingMode="Dataflow_SkeletalBinding_Kinematic")
        graph.wire(attribute,bind)
        graph.wire(choose,bind,"VertexSelection","VertexSelection")
        last=bind
    result=graph.save("PaintedDirectAttachments",last)
    result.set_editor_property("skeletal_mesh",asset.get_editor_property("skeletal_mesh"))
    result.set_editor_property("target_deformation_skeleton",None)
    unreal.EditorAssetLibrary.save_loaded_asset(result,only_if_is_dirty=False)
    current=NativeCollection(file_record(result)["path"])
    if not np.array_equal(current.read("Vertices","KinematicWeight",9).ravel()==1,expected):
        raise RuntimeError("Native painted attachments did not preserve the intended hard mask")
    bb=current.read("Vertices","BoneIndices",37,dtype="<i4",nested=True)
    ww=current.read("Vertices","BoneWeights",38,nested=True)
    for indices,bone in ((origin,"clavicle_r"),(insertion,"ulna_r"),(restored,"humerus_r")):
        if any(not same_bone_weights([names.index(bone)],[1.],bb[i],ww[i]) for i in indices):
            raise RuntimeError("Native painted attachment has an unexpected bone/weight pair: "+bone)
    previous_bones=old.read("Vertices","BoneIndices",37,dtype="<i4",nested=True)
    previous_weights=old.read("Vertices","BoneWeights",38,nested=True)
    changed=set(np.r_[origin,insertion,restored].tolist())
    if any(not same_bone_weights(a,b,c,d) for i,(a,b,c,d) in enumerate(zip(previous_bones,previous_weights,bb,ww)) if i not in changed):
        raise RuntimeError("A bone weight outside the explicit attachment footprint changed")
    checks=[("Vertices","Vertex",1,3,"<f4",False),("Tetrahedral","Tetrahedron",33,4,"<i4",False)]
    checks += [("Vertices",n,9,1,"<f4",False) for n in ("Mass","Stiffness","Incompressibility","Inflation")]
    checks += [("PositionTargets",n,t,1,d,nested) for n,t,d,nested in
        (("Stiffness",9,"<f4",False),("IsZeroRestLength",6,"u1",False),("IsAnisotropic",6,"u1",False),
         ("SourceIndex",37,"<i4",True),("TargetIndex",37,"<i4",True),("SourceWeights",38,"<f4",True),("TargetWeights",38,"<f4",True))]
    for args in checks:
        a,b=[reader.read(*args) for reader in (old,current)]
        same=len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:raise RuntimeError("Changing painted attachments modified "+args[0]+"."+args[1])
    for a,record in protected:
        if file_record(a)!=record:raise RuntimeError("A source asset changed while preparing attachments")
    from emil_tutorial_diagnostics import audit
    topology=audit(result.get_path_name(),root,"PaintedAttachments",details=True)
    preflight=hard_pin_sweep(current,rig);write(directory,"hard-pin-preflight.json",preflight)
    if not preflight["passed"]:raise RuntimeError("The painted attachment regions prescribe inverted cells")
    return write(directory,"coupled.json",dict(source,flesh=result.get_path_name(),flesh_record=file_record(result),
        native_audit=topology,source_flesh=source["flesh"],source_record=before,source_paint_record=fiber_record,
        biceps_origin_indices=origin.tolist(),biceps_insertion_indices=insertion.tolist(),restored_humeral_indices=restored.tolist(),
        biceps_attachment_bones={"origin":"clavicle_r","insertion":"ulna_r"},
        attachment_rig_scope="Emil shoulder/forearm rigid groups; no separate scapula/radius transforms in this 87-bone bench",
        retained_hard_source_pins=int(expected.sum()),bone_weight_drivers={n:a.get_path_name() for n,a in drivers.items()},
        physical_change="Explicit source-painted biceps ends, free biceps belly, restore nine original humeral pins",
        source_paint_scope="Our editable source-surface brush stamps; anatomical footprint still requires rendered review",
        geometry_accepted=False,production_cache_allowed=False,ml_training_allowed=False))


def prepare_active(root,directory):
    """Native biceps fiber/curve control, gated by the passive volume audit."""
    editor_only()
    passive=DATA/"attachments-v5/painted-attachments-049"
    trace=json.loads((passive/"inversion-onset.json").read_text())
    report=json.loads((passive/"dataset/report.json").read_text())
    if not report.get("finished") or not report.get("ok") or trace["maximum_inverted_all"]!=0:
        raise RuntimeError("Positive passive native geometry over the whole recorded path is required")
    if (directory/"coupled.json").exists():
        info=json.loads((directory/"coupled.json").read_text())
        if file_record(unreal.load_asset(info["flesh"]))!=info["flesh_record"]:
            raise RuntimeError("The active painted checkpoint changed")
        return info
    source=json.loads((passive/"coupled.json").read_text())
    original=unreal.load_asset(source["flesh"]);before=file_record(original)
    if before!=source["flesh_record"]:raise RuntimeError("The passive painted rest collection changed")
    graph=Graph(root,"PaintedBicepsActive")
    node=graph.node("FGetFleshAssetDataflowNode","VerifiedPaintedPassiveRig",FleshAsset=source["flesh"])
    selections={}
    for label in ("Origin","Insertion"):
        select=graph.node("FGeometryCollectionVertexScalarToVertexIndicesNode",label+"Indices",
            AttributeKey='(Attribute="MyoBiceps'+label+'",Group="Vertices")',SelectionThreshold=.5)
        graph.wire(node,select,"Output");selections[label]=select
    field=graph.node("FComputeFiberFieldNode","NativeBicepsFiberField",MaxIterations=500)
    graph.wire(node,field,"Output")
    active=graph.node("FComputeMuscleActivationDataNode_v2","NativeBicepsActivationData")
    graph.wire(field,active)
    for label,select in selections.items():
        graph.wire(select,field,"VertexIndices",label+"Indices")
        graph.wire(select,active,"VertexIndices",label+"IndicesIn")
    params=graph.node("FSetMuscleActivationParameterNode","NativeDefaultMuscleParameters")
    graph.wire(active,params)
    muscle=source["native_audit"]["geometries"][24]["name"]
    curves=graph.node("FReadSkeletalMeshCurvesDataflowNode","BicepsCurve",
        SkeletalMesh=ROOT+"/PassiveBound/SK_RightBones",
        CurveMuscleNameArray='((CurveName="BicepsActivation",MuscleName="'+muscle+'"))')
    graph.wire(params,curves)
    result=graph.save("PaintedBicepsActive",curves)
    result.set_editor_property("skeletal_mesh",original.get_editor_property("skeletal_mesh"))
    result.set_editor_property("target_deformation_skeleton",None)
    unreal.EditorAssetLibrary.save_loaded_asset(result,only_if_is_dirty=False)
    old,current=NativeCollection(before["path"]),NativeCollection(file_record(result)["path"])
    checks=[("Vertices","Vertex",1,3,"<f4",False),("Tetrahedral","Tetrahedron",33,4,"<i4",False)]
    checks += [("Vertices",n,9,1,"<f4",False) for n in ("Mass","KinematicWeight","Stiffness","Incompressibility","Inflation")]
    checks += [("Vertices",n,t,1,d,True) for n,t,d in (("BoneIndices",37,"<i4"),("BoneWeights",38,"<f4"))]
    checks += [("PositionTargets",n,t,1,d,nested) for n,t,d,nested in
        (("Stiffness",9,"<f4",False),("IsZeroRestLength",6,"u1",False),("IsAnisotropic",6,"u1",False),
         ("SourceIndex",37,"<i4",True),("TargetIndex",37,"<i4",True),("SourceWeights",38,"<f4",True),("TargetWeights",38,"<f4",True))]
    for args in checks:
        a,b=[reader.read(*args) for reader in (old,current)]
        same=len(a)==len(b) and all(np.array_equal(x,y) for x,y in zip(a,b)) if args[-1] else np.array_equal(a,b)
        if not same:raise RuntimeError("Creating native activation changed "+args[0]+"."+args[1])
    ratio=current.read("MuscleActivation","FiberLengthRatioAtMaxActivation",9).ravel()
    if len(ratio)!=1 or not np.allclose(ratio,.5,rtol=0,atol=1e-7):
        raise RuntimeError("Expected one native biceps with the source default maximum activation fiber ratio")
    from emil_tutorial_diagnostics import audit
    topology=audit(result.get_path_name(),root,"PaintedBicepsActive",details=True)
    if topology["counts"]["MuscleActivation"]!=1:raise RuntimeError("The biceps curve control has the wrong muscle count")
    if file_record(original)!=before:raise RuntimeError("Creating native activation changed its passive source")
    write(directory,"hard-pin-preflight.json",json.loads((passive/"hard-pin-preflight.json").read_text()))
    return write(directory,"coupled.json",dict(source,flesh=result.get_path_name(),flesh_record=file_record(result),
        native_audit=topology,source_flesh=source["flesh"],source_record=before,
        native_active_muscle=muscle,native_activation_curve="BicepsActivation",native_max_activation_fiber_ratio=float(ratio[0]),
        activation_scope="Biceps only; triceps and brachialis remain passive in this native diagnostic",
        geometry_accepted=False,production_cache_allowed=False,ml_training_allowed=False))
