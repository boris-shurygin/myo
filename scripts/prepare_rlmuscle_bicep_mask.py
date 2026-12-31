"""CPU-only end mask: total upper80/lower50mm, then20mm transition to m0."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def make_mask(rest,cells,original,up,upper=.08,lower=.05,ramp=.02,value=.89):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from analyze_rlmuscle_bicep_regions import components
    points=np.asarray(rest,float);up=np.asarray(up,float);up=up/np.linalg.norm(up)
    ends=components(cells,original[cells].mean(1)>=.5)
    if len(ends)!=3:raise RuntimeError('Expected two upper and one lower source end')
    distal=min(range(3),key=lambda i:(points[np.unique(cells[ends[i]])]@up).mean())
    proximal=[i for i in range(3) if i!=distal]
    tips=[]
    for i in proximal+[distal]:
        ids=np.unique(cells[ends[i]])
        projection=points[ids]@up
        tips.append(int(ids[np.argmin(projection) if i==distal else np.argmax(projection)]))
    edges=np.unique(np.sort(np.concatenate([cells[:,[a,b]] for a,b in
        ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))]),axis=1),axis=0)
    length=np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],
        np.r_[edges[:,1],edges[:,0]])),shape=(len(points),len(points))).tocsr()
    distance=dijkstra(graph,directed=False,indices=tips)
    if not np.isfinite(distance).all():raise RuntimeError('Disconnected rest mesh')
    # End-hook width/curvature must not consume the requested longitudinal length.
    # Mesh distances select the upper branch; lengths are fixed-axis projections.
    projection=points@up;upper_owner=distance[:2].argmin(0)
    du=np.maximum(0.,projection[np.asarray(tips[:2])[upper_owner]]-projection)
    dl=np.maximum(0.,projection-projection[tips[2]])
    t=np.clip(np.minimum((du-upper)/ramp,(dl-lower)/ramp),0,1)
    mask=(value*(1-3*t*t+2*t*t*t)).astype(np.float32)
    hard=original>.9;mask[hard]=original[hard]
    np.testing.assert_array_equal(mask>.9,hard)
    np.testing.assert_array_equal(mask[hard],original[hard])
    np.testing.assert_array_equal(mask[(t==1)&~hard],0.)
    np.testing.assert_allclose(mask[(t==0)&~hard],value,atol=1e-7,rtol=0)
    report=dict(upper_total_mm=upper*1000,lower_total_mm=lower*1000,transition_mm=ramp*1000,
        value=value,red_value=0.,total_lengths_not_extensions=True,
        distance_method='Axial projection in supplied coordinates along humerus axis; mesh distance assigns upper branch; not clinical tendon length',
        tip_vertex_ids=tips,hard_vertices=int(hard.sum()),
        blue_vertices=int(((t==0)&~hard).sum()),transition_vertices=int(((t>0)&(t<1)&~hard).sum()),
        red_vertices=int(((t==1)&~hard).sum()),all_red_tets=int((mask[cells]==0).all(1).sum()),
        hard_pins_outside_nominal_blue=int((hard&(du>upper)&(dl>lower)).sum()),
        geometry_changed=False,hard_membership_changed=False,anatomical_calibration=False)
    return mask,du,dl,t,report


def prepare(source,output,coordinate_pose='rest'):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/rlmuscle/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap
    from analyze_rlmuscle_bicep_regions import boundary,dimensions

    source=source.resolve();output=output.resolve()
    if output.exists():raise RuntimeError('Use a new mask dataset; preserve previous results')
    state=np.load(source/'a0.npz');plan=np.load(source/'mask-plan.npz')
    original=plan['original'];rest=state['rest'];cells=state['tets'];bones=state['bones']
    reg=np.load(ROOT/'.cache/rlmuscle/mujoco-arm-v3/registration.npz')
    h=bones[reg['humerus']];up=np.linalg.svd(h-h.mean(0),full_matrices=False)[2][0]
    if up@(h.mean(0)-reg['pivot'])<0:up=-up
    # Owner selected the rest-coordinate variant mask8050-02 by its image.
    coordinates=rest if coordinate_pose=='rest' else state['positions']
    mask,du,dl,t,report=make_mask(coordinates,cells,original,up)
    report['distance_method']=f'Axial projection in {coordinate_pose} coordinates along humerus axis; mesh distance assigns upper branch'
    np.testing.assert_array_equal(np.flatnonzero(mask>.9),np.sort(state['hard_ids']))
    # Keep the SAME old749-tet benchmark, separately from the larger new red region.
    common_core=(plan['distance_m'][cells]>=.09).all(1)
    output.mkdir(parents=True)
    values={k:state[k] for k in state.files};values['tendonmask']=mask
    np.savez(output/'a0.npz',**values)
    check=np.load(output/'a0.npz')
    for key in state.files:
        if key!='tendonmask':np.testing.assert_array_equal(check[key],state[key])
    np.savez(output/'mask-plan.npz',rest=rest,tets=cells,original=original,
        previous=state['tendonmask'],modified=mask,distance_upper_m=du,distance_lower_m=dl,
        blend_coordinate=t,tip_vertex_ids=report['tip_vertex_ids'],core_tets=common_core,
        active_core_tets=(mask[cells]==0).all(1))
    previous=json.loads((source/'result.json').read_text())
    report.update(source=str(source/'a0.npz'),source_sha256=hashlib.sha256((source/'a0.npz').read_bytes()).hexdigest(),
        source_original_mask_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
        common_benchmark_tets=int(common_core.sum()),
        seed_kind='Same saved passive geometry, only mask changed; no new FEM',
        mask_coordinate_pose=f'{coordinate_pose}; labels frozen on vertex IDs for future deformation',
        previous_red_core_vertices=int((plan['distance_m']>=.09).sum()))
    atomic_json(output/'mask-plan.json',report)
    atomic_json(output/'result.json',dict(ok=True,kind='prepared_mask_only',angle=previous['angle'],
        solver_rerun=False,UE_launched=False,geometry_accepted=False,mask=report))
    faces,owner=boundary(cells,rest);p=state['positions'].astype(float)
    _,raw,center=dimensions(p);axis=raw[0]
    if axis@up<0:axis=-axis
    normal=np.array(reg['axis'],float);normal/=np.linalg.norm(normal)
    axis-=normal*(axis@normal);axis/=np.linalg.norm(axis)
    basis=np.stack((np.cross(normal,axis),normal,axis),axis=1)
    xyz=(p-center)@basis*1000;tri=xyz[faces];order=np.argsort(tri[:,:,1].mean(1))
    hard=np.zeros(len(rest),bool);hard[state['hard_ids']]=True;fixed=hard[cells].all(1)
    cmap=LinearSegmentedColormap.from_list('mask',[(0,'#c94e48'),(.445,'#eea23a'),(.89,'#22af9e'),(1,'#22af9e')])
    fig,axes=plt.subplots(1,2,figsize=(10,10),facecolor='white')
    for ax,m,title in zip(axes,(state['tendonmask'],mask),('Прежняя разметка','Новая: верх 80 мм / низ 50 мм + переход 20 мм')):
        colors=cmap(m[cells].mean(1));colors[fixed]=[.27,.44,.75,1.]
        ax.add_collection(PolyCollection(tri[order][:,:,[0,2]],facecolors=colors[owner[order]],edgecolors='#333',linewidths=.12))
        ax.scatter(xyz[report['tip_vertex_ids'],0],xyz[report['tip_vertex_ids'],2],s=12,c='black',zorder=4)
        ax.set(xlim=(xyz[:,0].min()-8,xyz[:,0].max()+8),ylim=(xyz[:,2].min()-8,xyz[:,2].max()+8),aspect='equal')
        ax.set_xlabel('мм');ax.set_ylabel('мм');ax.set_title(title,fontsize=11);ax.grid(alpha=.15)
    fig.suptitle('Меняется только маска; геометрия и 171 жёсткое крепление прежние',fontsize=13)
    fig.text(.5,.045,'Голубой m=0,89; оранжевый переход к0; красный m=0; синий — полностью жёсткие элементы.',ha='center',fontsize=9)
    fig.text(.5,.022,f'Отсчёт длин: {coordinate_pose}, вдоль оси плеча от чёрных точек. Полные концевые зоны.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.95));fig.savefig(output/'mask-before-after.png',dpi=160);plt.close(fig)
    from rlmuscle_bone_display import render_mask
    render_mask(output,output/'review-bones')
    print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'.cache/rlmuscle/bicep90-mask89-01')
    parser.add_argument('--output',type=Path,default=ROOT/'.cache/rlmuscle/bicep90-mask8050-next')
    parser.add_argument('--coordinate-pose',choices=('rest','passive90'),default='rest')
    args=parser.parse_args();prepare(args.source,args.output,args.coordinate_pose)


if __name__=='__main__':main()
