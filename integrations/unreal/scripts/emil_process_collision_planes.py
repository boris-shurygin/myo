"""Read exact saved convex inputs and call the installed public Chaos hull builder.

Triangle fans exported for visualization can be non-convex/non-planar. They
are not halfspace equations for a convex collision volume. These planes are
BEFORE FConvex's later face merging, not a readback of its live solver object.
"""

import ctypes as ct
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import unreal

from emil_process_source_audit import source_file
from emil_tutorial_ml import _NativeTrainingAPI


HEADERS={
    'Source/Runtime/Experimental/Chaos/Public/Chaos/CollisionConvexMesh.h':
        '25aaa815c337c841da4609665717b3c38d09f99f5c482588d2ebe738f111c2a4',
    'Source/Runtime/Experimental/ChaosCore/Public/Chaos/CorePlane.h':
        '16f77d9bb62dfbf06f19b72308a1143675616848c511a566cc75e84f41c7e801',
    'Source/Runtime/Experimental/Chaos/Public/Chaos/Convex.h':
        '7cb477838b76276a73af0af036837db0382a3ac076afb6937de8de8b171addb0'}


class Array(ct.Structure):
    _fields_=[('data',ct.c_void_p),('num',ct.c_int32),('capacity',ct.c_int32)]


def export(variant='merged'):
    from emil_process_colliders import build
    from emil_process_muscles import store
    engine=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir()))
    for name,digest in HEADERS.items():
        if hashlib.sha256((engine/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Revalidate public Chaos builder ABI: '+name)
    if ct.sizeof(Array)!=16:raise RuntimeError('Unexpected public TArray ABI')
    api=_NativeTrainingAPI()
    api.dlls['chaos']=ct.PyDLL(str(engine/'Binaries/Win64/UnrealEditor-Chaos.dll'))
    function=api._function('chaos',
        '?Build@FConvexBuilder@Chaos@@SAXAEBV?$TArray@V?$TVector@M$02@Chaos@@V?$TSizedDefaultAllocator@$0CA@@@@@AEAV?$TArray@V?$TCorePlane@M$02@Chaos@@V?$TSizedDefaultAllocator@$0CA@@@@@AEAV?$TArray@V?$TArray@HV?$TSizedDefaultAllocator@$0CA@@@@@V?$TSizedDefaultAllocator@$0CA@@@@@AEAV3@AEAV?$TAABB@M$02@2@W4EBuildMethod@12@@Z',
        None,[ct.POINTER(Array)]*4+[ct.c_void_p,ct.c_int32])
    free=api._function('core','?Free@FMemory@@SAXPEAX@Z',None,[ct.c_void_p])
    source=build(variant)
    all_points=[];all_planes=[];point_shape=[];plane_shape=[];rows=[]
    pattern=re.compile(r'\(X=([^,()]+),Y=([^,()]+),Z=([^,()]+)\)')
    for part in source['parts']:
        asset=unreal.load_asset(part['asset'])
        for index in range(part['convex_shapes']):
            text=api.property_text(asset,f'BodySetup.AggGeom.ConvexElems[{index}].VertexData')
            points=np.ascontiguousarray([[float(x) for x in p] for p in pattern.findall(text)],dtype=np.float32)
            if points.ndim!=2 or points.shape[1]!=3 or not 4<=len(points)<=10000 or not np.isfinite(points).all():
                raise RuntimeError('Unexpected saved native hull input')
            incoming=Array(points.ctypes.data,len(points),len(points))
            planes,faces,vertices=Array(),Array(),Array()
            bounds=(ct.c_float*6)()
            try:
                function(ct.byref(incoming),ct.byref(planes),ct.byref(faces),ct.byref(vertices),ct.byref(bounds),0)
                for a,limit in ((planes,len(points)*4),(faces,len(points)*4),(vertices,len(points))):
                    if not a.data or not 4<=a.num<=a.capacity<=max(limit,64)*4:
                        raise RuntimeError('Unexpected native hull output sizes')
                # TCorePlane<float,3>: MX followed by MNormal, both FVector3f.
                values=np.ctypeslib.as_array((ct.c_float*(planes.num*6)).from_address(planes.data)).reshape(-1,6).copy()
                if (not np.isfinite(values).all() or
                    not np.allclose(np.linalg.norm(values[:,3:],axis=1),1.,atol=.0001,rtol=0)):
                    raise RuntimeError('Invalid native builder planes')
                # This is an audit, so retain an actual approximation error
                # rather than discarding the evidence or declaring it accepted.
                distance=(points@values[:,3:].T-np.einsum('ij,ij->i',values[:,:3],values[:,3:])).max(1)
                shape=len(rows)
                rows.append(dict(shape=shape,source_component=part['source_component'],bone=part['bone'],
                    asset=part['asset'],element=index,vertices=len(points),planes=len(values),
                    input_vertices_outside_001cm=int((distance>.01).sum()),
                    input_maximum_outside_cm=float(distance.max())))
                all_points.extend(points);point_shape.extend([shape]*len(points))
                all_planes.extend(values);plane_shape.extend([shape]*len(values))
            finally:
                if faces.data and 0<=faces.num<=40000:
                    for child in (Array*faces.num).from_address(faces.data):
                        if child.data:free(child.data)
                for a in (planes,faces,vertices):
                    if a.data:free(a.data)
        if source_file(part['asset'])!=part['file']:
            raise RuntimeError('Read-only hull export changed its source asset')
    project=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    key='bone-collision-planes-'+(variant or 'coarse')
    archive=project/'myo-rig-process/muscles'/(key+'.npz')
    np.savez_compressed(archive,points=np.array(all_points),point_shape=np.array(point_shape),
        planes=np.array(all_planes),plane_shape=np.array(plane_shape))
    return store(key,dict(source=source,archive=str(archive),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),shapes=rows,headers=HEADERS,
        scope='Actual saved VertexData and installed FConvexBuilder::Build(Default) planes BEFORE later FConvex face merging; '
              'not the triangulated display hull and not a live solver-geometry readback',
        fem_run=False,geometry_accepted=False))
