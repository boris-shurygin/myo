"""Deliberately exaggerated m=.89 end extensions, no geometry/pin/material edits."""
import json
from pathlib import Path
import numpy as np

from rlmuscle_stream import atomic_json


def core_from_plan(root,cells):
    with np.load(Path(root)/'mask-plan.npz') as plan:
        core=plan['core_tets'] if 'core_tets' in plan else (plan['distance_m'][cells]>=.09).all(1)
        core=np.asarray(core,bool).copy()
    if core.shape!=(len(cells),):raise RuntimeError('Mask benchmark does not match tet topology')
    return core


def make_mask(rest,cells,original,extension=.08,ramp=.01,value=.89):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n=len(rest)
    edges=np.concatenate([cells[:,[a,b]] for a,b in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    length=np.linalg.norm(rest[edges[:,0]].astype(float)-rest[edges[:,1]],axis=1)
    seeds=np.flatnonzero(original>=.5)
    row=np.r_[edges[:,0],edges[:,1],np.full(len(seeds),n),seeds]
    col=np.r_[edges[:,1],edges[:,0],seeds,np.full(len(seeds),n)]
    weights=np.r_[length,length,np.zeros(2*len(seeds))]
    graph=coo_matrix((weights,(row,col)),shape=(n+1,n+1)).tocsr()
    distance=dijkstra(graph,directed=False,indices=n)[:n]
    if not np.isfinite(distance).all():raise RuntimeError('Disconnected mask graph')
    t=np.clip((distance-extension)/ramp,0.,1.);blend=1-3*t*t+2*t*t*t
    modified=(original*(1-blend)+value*blend).astype(np.float32)
    pins=original>.9;modified[pins]=original[pins]
    np.testing.assert_array_equal(modified>.9,pins)
    plateau=(distance<=extension)&~pins
    np.testing.assert_allclose(modified[plateau],value,atol=1e-7,rtol=0)
    np.testing.assert_array_equal(modified[distance>=extension+ramp],original[distance>=extension+ramp])
    return modified,dict(extension_mm=extension*1000,ramp_mm=ramp*1000,value=value,
        distance_method='Shortest rest-mesh-edge distance from original vertex mask>=.5, all three ends',
        geometry_extended=False,original_pins_retained=True,new_hard_pins=0,
        original_vertices=int(n),original_hard_vertices=int(pins.sum()),
        plateau_vertices=int(plateau.sum()),ramp_vertices=int(((distance>extension)&(distance<extension+ramp)).sum()),
        unchanged_core_vertices=int((distance>=extension+ramp).sum()),
        changed_vertices=int((modified!=original).sum()),distance_m=distance.tolist(),
        target_full_activation_in_plateau=1-.6*(1-value),
        anatomical_calibration=False)


def apply_mask(sim,mask):
    import warp as wp
    from muscle.engine import compute_cell_tendon_mask_kernel
    old_pins=sim.pin_active.numpy().copy();old_points=sim._pin_pts_np.copy()
    sim.v_tendonmask_np=mask.copy();sim.tendonmask_np=mask.copy()
    point_field=wp.array(mask,dtype=wp.float32,device=sim._device)
    wp.launch(compute_cell_tendon_mask_kernel,dim=sim.NT,
              inputs=[sim.tet_indices,point_field,sim.tendonmask],device=sim._device)
    wp.synchronize()
    np.testing.assert_allclose(sim.tendonmask.numpy(),mask[sim.tet_np].mean(1),atol=1e-6,rtol=0)
    np.testing.assert_array_equal(sim.pin_active.numpy(),old_pins)
    np.testing.assert_array_equal((mask[old_points]>.9).astype(np.int32),old_pins)


def review(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from analyze_rlmuscle_bicep_regions import boundary,dimensions
    root=args.input.resolve();output=args.output
    result=json.loads((root/'result.json').read_text());plan=json.loads((root/'mask-plan.json').read_text())
    names=['control-a0','control-a1','a0','a1'];states={n:np.load(root/(n+'.npz')) for n in names}
    a=states['a0'];rest=a['rest'];cells=a['tets'];hard=a['hard_ids']
    for s in states.values():
        for key in ('rest','tets','bones','hard_ids'):np.testing.assert_array_equal(s[key],a[key])
    np.testing.assert_array_equal(states['a0']['positions'],states['control-a0']['positions'])
    # Measure fixed subsets in BOTH controls; never redefine a region per state.
    pairs=lambda values:dict(zip(values[::2],values[1::2]))
    raw=pairs(json.loads((root/'right-arm-rest.geo').read_text()))
    attrs={pairs(e[0])['name']:pairs(e[1])['values'][5]
           for e in pairs(raw['attributes'])['pointattributes']}
    np.testing.assert_allclose(np.asarray(attrs['P']),rest,atol=1e-8,rtol=0)
    direction=np.asarray(attrs['materialW'])[cells].mean(1)
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    rm=rest[cells].astype(float)
    dm=np.transpose(rm[:,:3]-rm[:,3:4],(0,2,1));inverse=np.linalg.inv(dm)
    weight=abs(np.linalg.det(dm))
    mask_plan=np.load(root/'mask-plan.npz')
    subsets={'unchanged_central_core':(mask_plan['distance_m'][cells]>=.09).all(1),
             'pure_m089_plateau':np.isclose(a['tendonmask'][cells],.89,atol=1e-7,rtol=0).all(1)}
    measurements={}
    for name,s in states.items():
        p=s['positions'][cells].astype(float)
        deformation=np.transpose(p[:,:3]-p[:,3:4],(0,2,1))@inverse
        stretch=np.linalg.norm(np.einsum('tij,tj->ti',deformation,direction),axis=1)
        jacobian=np.linalg.det(deformation)
        measurements[name]={key:dict(tets=int(selected.sum()),
            fiber=float(np.average(stretch[selected],weights=weight[selected])),
            signed_volume=float(np.average(jacobian[selected],weights=weight[selected])))
            for key,selected in subsets.items()}
    for name,regions in measurements.items():
        for key,values in regions.items():
            base=measurements['a0'][key]
            values['fiber_relative_to_passive']=values['fiber']/base['fiber']
            values['volume_relative_to_passive']=values['signed_volume']/base['signed_volume']
    # Verify the source fiber field reproduces the solver's existing whole-belly metric.
    selected=states['control-a0']['tendonmask'][cells].mean(1)<.5
    np.testing.assert_allclose(np.average(stretch[selected],weights=weight[selected]),
        result['rows'][-1]['regions']['belly']['mean_fiber_stretch'],rtol=1e-6)
    _,raw_basis,center=dimensions(a['positions'].astype(float))
    up=raw_basis[0]
    if up[1]<0:up=-up
    reg=np.load(Path(__file__).resolve().parents[1]/'.cache/rlmuscle/mujoco-arm-v3/registration.npz')
    normal=np.array(reg['axis'],float);normal/=np.linalg.norm(normal)
    up-=normal*(up@normal);up/=np.linalg.norm(up)
    right=np.cross(normal,up);basis=np.stack((right,normal,up),axis=1)
    f,owner=boundary(cells,rest)
    ids=np.unique(f);cloud=np.concatenate([(s['positions']-center)@basis*1000 for s in states.values()])
    lo,hi=cloud.min(0)-8,cloud.max(0)+8
    # Exact per-tet map on the unchanged external boundary.
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('mask',[(0,'#c94e48'),(.5,'#eea23a'),(.89,'#22af9e'),(.9,'#22af9e'),(1,'#456fc0')])
    fig,axes=plt.subplots(1,2,figsize=(10,10),facecolor='white')
    for ax,n,title in zip(axes,['control-a0','a0'],['Исходная разметка','Добавленные зоны m=0,89']):
        s=states[n];xyz=(s['positions']-center)@basis*1000;tri=xyz[f];order=np.argsort(tri[:,:,1].mean(1))
        ax.add_collection(PolyCollection(tri[order][:,:,[0,2]],facecolors=cmap(s['tendonmask'][cells].mean(1))[owner[order]],
            edgecolors='#333',linewidths=.12))
        ax.set(xlim=(lo[0]-5,hi[0]+5),ylim=(lo[2],hi[2]),aspect='equal');ax.grid(alpha=.15)
        ax.set_title(title);ax.set_xlabel('мм');ax.set_ylabel('мм')
    fig.suptitle('Одинаковая пассивная геометрия | изменено только поле tendonmask',fontsize=14)
    fig.text(.5,.035,'Красный — активное брюшко; бирюзовый — m≈0,89; синий — исходные жёсткие концы.',ha='center',fontsize=10)
    fig.text(.5,.015,'80 мм от прежних областей m≥0,5 вглубь брюшка + 10 мм плавного перехода. Геометрия не удлинялась.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.95));fig.savefig(output/'mask-before-after.png',dpi=160);plt.close(fig)
    labels={'control-a0':'Исходная маска · a=0','control-a1':'Исходная маска · a=1',
            'a0':'Зоны 0,89 · a=0','a1':'Зоны 0,89 · a=1'}
    extent=(hi-lo)/1000;middle=(hi+lo)/2/1000
    for angle in (90,270):
        fig=plt.figure(figsize=(13,10),facecolor='#11151b')
        for i,n in enumerate(names):
            ax=fig.add_subplot(2,2,i+1,projection='3d',facecolor=fig.get_facecolor())
            xyz=(states[n]['positions']-center)@basis
            colors=cmap(states[n]['tendonmask'][cells].mean(1))[owner]
            ax.add_collection3d(Poly3DCollection(xyz[f],facecolors=colors,linewidth=0,shade=True,
                lightsource=LightSource(azdeg=30,altdeg=45)))
            ax.set(xlim=(middle[0]-extent[0]/2,middle[0]+extent[0]/2),
                   ylim=(middle[1]-extent[1]/2,middle[1]+extent[1]/2),zlim=(middle[2]-extent[2]/2,middle[2]+extent[2]/2))
            ax.set_box_aspect(extent.copy(),zoom=1.1);ax.set_proj_type('ortho');ax.view_init(elev=0,azim=angle)
            ax.set_axis_off();ax.set_title(labels[n],color='white')
        fig.text(.03,.96,f"Бицепс при 90° | {result['steps_per_activation']} шагов | одинаковый масштаб и ракурс",color='white',fontsize=14)
        fig.text(.03,.025,'171 исходное крепление, материал и геометрия сохранены. Сходимость не проверялась.',color='white',fontsize=11)
        fig.savefig(output/f'shape-{angle}.png',dpi=150);plt.close(fig)
    # Point overlays: no registration or scaling, both pairs share actual bones.
    fig,axes=plt.subplots(1,2,figsize=(10,9),facecolor='white')
    for ax,n,title in zip(axes,['control-a1','a1'],['Исходная маска','Зоны m=0,89']):
        for key,color,label in [('a0','#8993a0','Пассивная'),(n,'#c94e48','Активная')]:
            xyz=(states[key]['positions'][ids]-center)@basis*1000
            ax.scatter(xyz[:,0],xyz[:,2],s=5,alpha=.6,c=color,label=label)
        ax.set(xlim=(lo[0]-5,hi[0]+5),ylim=(lo[2],hi[2]),aspect='equal');ax.grid(alpha=.15)
        ax.set_title(title);ax.set_xlabel('мм');ax.set_ylabel('мм');ax.legend()
    fig.suptitle('Наложение точек: фактическая деформация при активации0→1')
    fig.tight_layout();fig.savefig(output/'activation-overlay.png',dpi=160);plt.close(fig)
    summary=dict(ok=True,common_passive_exact=True,geometry_pins_bones_identical=True,mask_plan=plan,
                 control=result['matched_original_mask_control'],trial=result['rows'][-1],no_UE=True,
                 fixed_subset_metrics=measurements,
                 subset_metric_note='Rest-volume-weighted native fiber stretch, not anatomical tendon path length; identical tet IDs in both controls',
                 solver_rerun=False,geometry_accepted=False)
    atomic_json(output/'comparison.json',summary)
    print(json.dumps(summary,indent=2))
