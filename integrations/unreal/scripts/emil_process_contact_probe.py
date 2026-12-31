"""One bounded native contact evaluation on saved particles; never run FEM."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import unreal

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(REPO/'.cache/unreal/python311'))
import numpy as np
from scripts.analyze_emil_inversions import NativeCollection
from scripts.analyze_emil_surface_bindings import volumes

OUTPUT=Path(os.environ['MYO_NATIVE_CHECK_OUTPUT'])


def run():
    source=Path(os.environ['MYO_NATIVE_CONTACT_SOURCE']).resolve()
    if not source.is_relative_to(REPO/'.cache/unreal'):
        raise RuntimeError('Probe only an owned diagnostic recording')
    report=json.loads((source/'native-solve.json').read_text(encoding='utf-8'))
    record=report['native_source']
    if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()!=record['sha256']:
        raise RuntimeError('The frozen source changed')
    native=NativeCollection(record['path'])
    rest=native.read('Vertices','Vertex',1,3)
    faces=native.read('Faces','Indices',2,3,'<i4')
    cells=native.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    archive=source/'native-particles.npz'
    if archive.exists():
        with np.load(archive) as data:
            if any(not np.array_equal(a,data[k]) for a,k in ((rest,'rest'),(faces,'faces'),(cells,'tet'))):
                raise RuntimeError('Recorded topology differs from the native source')
            points=data['positions'][-1].copy()
            sample=len(data['positions'])-1
    elif os.environ.get('MYO_NATIVE_CONTACT_ENTRY'):
        # The owned native entry supplies ALL current/predicted particles;
        # no published USD frame or FEM rerun is needed for this replay.
        points=rest.copy();sample=None
    else:raise RuntimeError('Expected a published snapshot or an exact native entry')
    minimum_j=float((volumes(points,cells)/volumes(rest,cells)).min())
    if not np.isfinite(points).all() or minimum_j<=0:
        raise RuntimeError('Expected finite positive-volume probe input')
    mass=native.read('Vertices','Mass',9).ravel()
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    if not np.isfinite(mass).all() or (mass<=0).any():raise RuntimeError('Invalid native mass')
    counts=[int(g['VertexCount']) for g in report['scene']['active']['native_audit']['geometries']]
    labels=np.repeat(np.arange(len(counts)),counts).tolist()
    law=os.environ.get('MYO_NATIVE_CONTACT_LAW','solid')
    if law not in ('solid','cloth'):raise ValueError('Choose solid or cloth diagnostic')
    info=dict(native_source=record,snapshot=str(source/'native-particles.npz'),raw_sample=sample,
        minimum_input_J=minimum_j,law=law,fem_run=False,geometry_accepted=False,
        scope='Isolated contact detection/projection on an unaccepted saved state; no equilibrium or ML acceptance')
    predicted=None
    entry=os.environ.get('MYO_NATIVE_CONTACT_ENTRY')
    if entry:
        entry=Path(entry).resolve()
        if law!='solid' or not entry.is_relative_to(source):raise RuntimeError('Expected an owned solid-contact entry')
        raw=entry.read_bytes()
        if raw[:8]!=b'MYOCNT39':raise RuntimeError('Unsupported native contact-entry format')
        call,count=np.frombuffer(raw,dtype='<i4',count=2,offset=8)
        if count!=len(rest) or len(raw)!=16+24*count:raise RuntimeError('Invalid captured contact-entry size')
        points,predicted=np.frombuffer(raw,dtype='<f4',offset=16).reshape(2,count,3).copy()
        if not np.isfinite(points).all() or not np.isfinite(predicted).all():raise RuntimeError('Nonfinite captured entry')
        info.update(contact_entry=str(entry),contact_entry_sha256=hashlib.sha256(raw).hexdigest(),
            snapshot=str(entry),raw_sample=None,
            native_init_call=int(call),minimum_input_J=float((volumes(points,cells)/volumes(rest,cells)).min()),
            minimum_predicted_J=float((volumes(predicted,cells)/volumes(rest,cells)).min()),
            maximum_X_P_difference_cm=float(np.linalg.norm(points-predicted,axis=1).max()))
    isolate=os.environ.get('MYO_NATIVE_CONTACT_ISOLATE')
    if isolate is not None:
        isolate=int(isolate)
        if not 0<=isolate<len(counts):raise ValueError('Invalid isolated physical geometry')
        group=np.asarray(labels)
        selected=np.flatnonzero(group==isolate)
        remap=np.full(len(rest),-1,dtype=int);remap[selected]=np.arange(len(selected))
        faces=remap[faces[(group[faces]==isolate).all(1)]]
        rest,points,mass,fixed=[a[selected] for a in (rest,points,mass,fixed)]
        if predicted is not None:predicted=predicted[selected]
        labels=[0]*len(selected)
        info.update(isolated_geometry=isolate,particle_ids=selected.tolist())
    (OUTPUT/'contact-probe-input.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    args=([unreal.Vector(*p.tolist()) for p in rest],[unreal.Vector(*p.tolist()) for p in points],
          faces.ravel().tolist(),np.where(fixed,0.,1./mass).tolist())
    api=unreal.EmilNativeChecks
    unreal.log('Myo saved contact probe begin: '+law)
    start=time.perf_counter()
    if predicted is not None:
        result=json.loads(api.volume_prediction_snapshot_fixture(args[0],args[1],
            [unreal.Vector(*p.tolist()) for p in predicted],args[2],args[3],labels))
    else:
        result=json.loads(api.volume_surface_snapshot_fixture(*args,labels,False,1) if law=='solid' else
                          api.surface_snapshot_fixture(*args,False,1,True))
    elapsed=time.perf_counter()-start
    unreal.log('Myo saved contact probe returned in '+str(elapsed))
    (OUTPUT/'contact-probe.json').write_text(json.dumps(dict(info,native_probe=result,elapsed_seconds=elapsed),indent=2),encoding='utf-8')
    floor_passes=os.environ.get('MYO_NATIVE_PROBE_VOLUME_PASSES')
    if floor_passes:
        passes=int(floor_passes)
        if isolate is not None or not 1<=passes<=64:raise ValueError('Floor replay needs the whole owned tissue range')
        prefix=Path(os.environ['MYO_NATIVE_CONTACT_TRACE'])
        raw=prefix.with_name(prefix.name+'-contact-1.bin').read_bytes()
        if raw[:8]!=b'MYOCNT39' or np.frombuffer(raw,dtype='<i4',count=2,offset=8).tolist()!=[1,len(rest)]:
            raise RuntimeError('Missing exact native contact output')
        after_contact=np.frombuffer(raw,dtype='<f4',offset=16).reshape(2,len(rest),3)[1]
        unreal.log('Myo saved floor probe begin: '+str(passes))
        start=time.perf_counter()
        floor=json.loads(api.minimum_volume_mesh_fixture(args[0],[unreal.Vector(*p.tolist()) for p in after_contact],
            cells.ravel().tolist(),args[3],passes))
        (OUTPUT/'floor-probe.json').write_text(json.dumps(dict(source=info,result=floor,
            elapsed_seconds=time.perf_counter()-start,fem_run=False,geometry_accepted=False),indent=2),encoding='utf-8')
    return dict(ok='error' not in result and result['fixed_point_error_cm']<1e-6,
                elapsed_seconds=elapsed,**info)


try:result=run()
except Exception:result=dict(ok=False,error=traceback.format_exc(),fem_run=False,geometry_accepted=False)
(OUTPUT/'native-checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
