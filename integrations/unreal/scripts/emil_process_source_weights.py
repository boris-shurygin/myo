"""Export original muscle skinning, separately from our bone attachment map."""

import json
from pathlib import Path
import numpy as np
import unreal

from prepare_emil import copy_dynamic
from emil_process_source_audit import source_file


def export():
    from emil_process_muscles import source,TARGET,store
    info=source();before=source_file(TARGET)
    raw=copy_dynamic(unreal.load_asset(TARGET))
    _,bone_info=unreal.GeometryScript_BoneWeights.get_all_bones_info(raw)
    from emil_process_source_audit import reference
    rig=reference(unreal.load_asset(TARGET));names=[r['name'] for r in rig]
    remap={r.index:names.index(str(r.name)) for r in bone_info}
    _,parts=raw.split_mesh_by_components(unreal.DynamicMeshPool())
    if len(parts)!=len(info['components']):raise RuntimeError('Source muscle grouping changed')
    points=[];faces=[];indices=[];weights=[];offsets=[0];vertex_geometry=[];face_geometry=[]
    for group,(part,row) in enumerate(zip(parts,info['components'])):
        part.compact_mesh()
        _,positions,gaps=part.get_all_vertex_positions(False)
        _,triangles,triangle_gaps=part.get_all_triangle_indices(False)
        if gaps or triangle_gaps or part.get_vertex_count()!=row['vertices'] or part.get_triangle_count()!=row['triangles']:
            raise RuntimeError('The source component order/topology changed')
        cloud=[p.to_tuple() for p in positions.convert_vector_list_to_array()]
        if not np.allclose(np.min(cloud,axis=0),row['min_cm'],atol=1e-4) or not np.allclose(np.max(cloud,axis=0),row['max_cm'],atol=1e-4):
            raise RuntimeError('The source component bounds changed')
        start=len(points);points.extend(cloud)
        faces.extend([[start+i for i in t.to_tuple()] for t in triangles.convert_triangle_list_to_array()])
        vertex_geometry.extend([group]*len(cloud));face_geometry.extend([group]*part.get_triangle_count())
        for vertex in range(len(cloud)):
            _,values,valid=unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(part,vertex)
            if not valid or abs(sum(v.weight for v in values)-1.)>1e-4:raise RuntimeError('Invalid original source muscle skinning')
            indices.extend(remap[v.bone_index] for v in values);weights.extend(v.weight for v in values);offsets.append(len(indices))
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    path=project/'myo-rig-process/muscles/source-skin-weights.npz'
    np.savez_compressed(path,points=np.array(points,dtype=np.float32),faces=np.array(faces,dtype=np.int32),
        indices=np.array(indices,dtype=np.int32),weights=np.array(weights,dtype=np.float32),offsets=np.array(offsets),
        vertex_geometry=np.array(vertex_geometry),face_geometry=np.array(face_geometry))
    if source_file(TARGET)!=before:raise RuntimeError('Exporting source weights modified the source')
    return store('source-skin-weights',{'source':TARGET,'source_file':before,'archive':str(path),
        'vertices':len(points),'faces':len(faces),'bones':names,'reference':rig,'source_unchanged':True,
        'scope':'Original artist skin weights, not the derived automatic Flesh bone attachments or anatomical attachment ground truth'})


def export_bones():
    from emil_process_muscles import store
    from emil_process_right_bones import TARGET as BONES
    before=source_file(BONES);raw=copy_dynamic(unreal.load_asset(BONES))
    _,info=unreal.GeometryScript_BoneWeights.get_all_bones_info(raw)
    names={b.index:str(b.name) for b in info}
    _,parts=raw.split_mesh_by_components(unreal.DynamicMeshPool())
    points=[];faces=[];geometry=[];rows=[]
    for group,part in enumerate(parts):
        part.compact_mesh();_,positions,gaps=part.get_all_vertex_positions(False)
        _,triangles,triangle_gaps=part.get_all_triangle_indices(False)
        if gaps or triangle_gaps:raise RuntimeError('Unexpected source bone index gaps')
        cloud=[p.to_tuple() for p in positions.convert_vector_list_to_array()];start=len(points)
        points.extend(cloud);faces.extend([[start+i for i in t.to_tuple()] for t in triangles.convert_triangle_list_to_array()])
        geometry.extend([group]*part.get_triangle_count());bones=set()
        for i in range(len(cloud)):
            _,values,valid=unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(part,i)
            if not valid:raise RuntimeError('A source bone lost its weights')
            bones.update(names[v.bone_index] for v in values if v.weight>0)
        rows.append({'geometry':group,'bones':sorted(bones),'vertices':len(cloud),'triangles':part.get_triangle_count()})
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    path=project/'myo-rig-process/muscles/bone-reference-surfaces.npz'
    np.savez_compressed(path,points=np.array(points),faces=np.array(faces),face_geometry=np.array(geometry))
    if source_file(BONES)!=before:raise RuntimeError('The source bone surfaces changed during export')
    return store('bone-reference-surfaces',{'source':BONES,'source_file':before,'archive':str(path),
        'parts':rows,'source_unchanged':True,'scope':'Original reference bone surfaces; no convex approximation, tissue solving or anatomy edits'})


def export_hinge_motion():
    """Audit the actual source ulna rotation, without changing the stand axis."""
    from emil_process_muscles import store
    from emil_process_right_bones import TARGET as BONES
    from emil_process_source_audit import reference
    from emil_bench_rig import build_tracks, multiply, inverse, rotate
    clip_path='/Game/ExampleContent/5_5_ChaosFlesh/Characters/Emil/Animation/ANIM_Emil_liftWeights'
    before=source_file(clip_path)
    clip=unreal.load_asset(clip_path);bones=unreal.load_asset(BONES)
    ref=reference(bones);_,mapping=build_tracks(ref,[0.])
    humerus=next(b for b in ref if b['name']=='humerus_r')
    axis=np.array(mapping['hinge_axis_world']);duration=clip.sequence_length
    options=unreal.AnimPoseEvaluationOptions(optional_skeletal_mesh=bones,
        evaluate_curves=False,evaluation_type=unreal.AnimDataEvalType.RAW,
        incorporate_root_motion_into_pose=False)
    rows=[];axes=[];angles=[]
    for time in np.linspace(0.,duration,101):
        pose=unreal.AnimPoseExtensions.get_anim_pose_at_time(clip,float(time),options)
        transform=pose.get_bone_pose('ulna_r',unreal.AnimPoseSpaces.LOCAL)
        row=dict(time_s=float(time),rotation_xyzw=transform.rotation.to_tuple(),
            translation_cm=transform.translation.to_tuple())
        if rows:
            delta=np.array(multiply(row['rotation_xyzw'],inverse(rows[-1]['rotation_xyzw'])))
            if delta[3]<0:delta=-delta
            magnitude=np.linalg.norm(delta[:3]);angle=2*np.arctan2(magnitude,delta[3])
            if angle>np.radians(.01):
                world=np.array(rotate(humerus['global_rotation_xyzw'],delta[:3]/magnitude))
                if world@axis<0:world=-world
                axes.append(world);angles.append(float(angle))
        rows.append(row)
    axes=np.array(axes);angles=np.array(angles)
    if not len(axes):raise RuntimeError('Source animation has no observable elbow rotation')
    _,_,vectors=np.linalg.svd(axes*np.sqrt(angles)[:,None],full_matrices=False)
    fitted=vectors[0]
    if fitted@axis<0:fitted=-fitted
    deviations=np.degrees(np.arccos(np.clip(axes@axis,-1,1)))
    if source_file(clip_path)!=before:raise RuntimeError('Read-only hinge audit changed the source clip')
    return store('source-hinge-motion',dict(source=clip_path,source_file=before,duration_s=duration,
        samples=rows,incremental_axes_world=axes.tolist(),incremental_angles_rad=angles.tolist(),
        stand_axis_world=axis.tolist(),source_fitted_axis_world=fitted.tolist(),
        fitted_axis_difference_deg=float(np.degrees(np.arccos(np.clip(fitted@axis,-1,1)))),
        incremental_axis_difference_quantiles_deg=np.quantile(deviations,[0,.5,.95,1]).tolist(),
        local_translation_range_cm=np.ptp(np.array([r['translation_cm'] for r in rows]),axis=0).tolist(),
        scope='Original local ulna rotations expressed in the reference humerus frame; source may include forearm twist. This does not change or validate an anatomical hinge.'))
