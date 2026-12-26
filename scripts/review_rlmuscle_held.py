"""Four native saved 120deg final states, same projection/scale, no mesh edits."""
import json
from pathlib import Path
import sys

import numpy as np

from rlmuscle_stream import atomic_json


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from muscle.util.geo_io import GeoFile
    from rlmuscle_mg_cache import boundary
    root=Path(__file__).resolve().parents[1]
    suite=args.input.resolve();output=args.output
    all_names=['held120-mg0-a0','held120-mg1-a0','held120-mg0-a1','held120-mg1-a1']
    names=[n for n in all_names if (suite/n/'result.json').exists() and (suite/n/'final-state.npz').exists()]
    if not names:raise RuntimeError('No saved final states available')
    results={name:json.loads((suite/name/'result.json').read_text()) for name in names}
    states={name:np.load(suite/name/'final-state.npz') for name in names}
    rest=states[names[0]]['rest'];tets=states[names[0]]['tets'];hard=states[names[0]]['hard_ids']
    for data in states.values():
        for key,expected in [('rest',rest),('tets',tets),('hard_ids',hard),('bones',states[names[0]]['bones'])]:
            np.testing.assert_array_equal(data[key],expected)
    configs={name:json.loads((suite/name/'effective-config.json').read_text()) for name in names}
    reference=configs[names[0]]
    for cfg in configs.values():
        for key in ('constraints','total_mass','fine_iterations','nsubsteps','delta_t','quasi_static'):
            if cfg[key]!=reference[key]:raise RuntimeError('Unmatched fine configuration: '+key)
    assert len({r['common_seed_sha256'] for r in results.values()})==1
    muscle=GeoFile(str(root/'.cache/unreal/rlmuscle-arm-final-01/right-arm-rest.geo'))
    bmask=muscle.prim_attr('muscle_id')==muscle.prim_attr_strings('muscle_id').index('R_bicepsBrachialis')
    bids,bfaces=boundary(tets[bmask],rest)
    ids,faces=boundary(tets,rest)
    bones=GeoFile(str(args.source/'data/humanV2/model/bone/bone_1.geo'))
    bg=bones.prim_attr('muscle_id');bn=bones.prim_attr_strings('muscle_id')
    keep=[i for i,n in enumerate(bn) if n.startswith('R_') and any(w in n for w in
        ('humerus','ulna','radius','scapula','clavicle','wrist','metacarpal','finger'))]
    boneparts=[]
    for group in keep:
        part=bones.tet_indices[bg==group].reshape(-1,3).copy()
        p=bones.positions[np.unique(part)].mean(0)
        t=bones.positions[part]-p
        if np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()<0:part=part[:,[0,2,1]]
        boneparts.append(part)
    bonefaces=np.concatenate(boneparts)
    pairs={}
    for level in ('a0','a1'):
        off,on='held120-mg0-'+level,'held120-mg1-'+level
        if off not in states or on not in states:continue
        diff=np.linalg.norm(states[off]['positions']-states[on]['positions'],axis=1)*1000
        both=results[off]['geometry_stabilized'] and results[on]['geometry_stabilized']
        uninterrupted=results[off]['start_step']==0 and results[on]['start_step']==0
        pairs[level]=dict(both_stabilized=both,both_uninterrupted=uninterrupted,MG_speedup_to_tolerance=
            results[off]['elapsed_total_s']/results[on]['elapsed_total_s'] if both and uninterrupted else None,
            final_geometry_rms_mm=float(np.sqrt(np.mean(diff**2))),final_geometry_max_mm=float(diff.max()),
            final_biceps_surface_rms_mm=float(np.sqrt(np.mean(diff[bids]**2))))
    activation_changes={}
    for mg in (0,1):
        if not all(f'held120-mg{mg}-a{a}' in states for a in (0,1)):continue
        p0=states[f'held120-mg{mg}-a0']['positions'];p1=states[f'held120-mg{mg}-a1']['positions']
        d=np.linalg.norm(p1[bids]-p0[bids],axis=1)*1000
        activation_changes[str(mg)]=dict(biceps_surface_rms_mm=float(np.sqrt(np.mean(d**2))),
            biceps_surface_max_mm=float(d.max()))
    atomic_json(output/'comparison.json',dict(ok=True,results=results,available_cases=names,
        missing_cases=[n for n in all_names if n not in names],MG_comparisons=pairs,
        activation_changes=activation_changes,force_equilibrium_verified=False,geometry_accepted=False,
        same_initial_seed=True,same_fine_topology=True,same_fine_material_and_mass=True,same_bones=True))
    # Camera is normal to the registered elbow plane; all four share it.
    reg=json.loads((root/'.cache/rlmuscle/mujoco-arm-v3/model.json').read_text())
    axis=np.asarray(reg['axis'],float);axis/=np.linalg.norm(axis)
    up=np.array([0.,1.,0.]);right=np.cross(axis,up);right/=np.linalg.norm(right)
    up=np.cross(right,axis);basis=np.stack((right,axis,up),axis=1)
    np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-12)
    assert abs(np.linalg.det(basis)-1)<1e-12
    for scope in ('arm','biceps'):
        used=ids if scope=='arm' else bids;tri=faces if scope=='arm' else bfaces
        cloud=np.concatenate([s['positions'][used] for s in states.values()])@basis
        if scope=='arm':cloud=np.concatenate((cloud,states[names[0]]['bones'][np.unique(bonefaces)]@basis))
        center=(cloud.max(0)+cloud.min(0))/2;extent=np.ptp(cloud,axis=0)+.025
        for angle in (90,270):
            rows=(len(names)+1)//2
            fig=plt.figure(figsize=(14,6 if rows==1 else 11),facecolor='#11151b')
            for i,name in enumerate(names):
                ax=fig.add_subplot(rows,2,i+1,projection='3d',facecolor=fig.get_facecolor())
                p=states[name]['positions'][used]@basis-center
                bp=states[name]['bones']@basis-center
                ax.add_collection3d(Poly3DCollection(p[tri],facecolors=np.tile([.65,.18,.14,1.],(len(tri),1)),
                    linewidth=0,shade=True,lightsource=LightSource(azdeg=30,altdeg=45)))
                ax.add_collection3d(Poly3DCollection(bp[bonefaces],facecolors=np.tile([.85,.81,.65,1.],(len(bonefaces),1)),
                    linewidth=0,shade=True,lightsource=LightSource(azdeg=30,altdeg=45)))
                ax.set(xlim=(-extent[0]/2,extent[0]/2),ylim=(-extent[1]/2,extent[1]/2),zlim=(-extent[2]/2,extent[2]/2))
                ax.set_box_aspect(extent.copy(),zoom=1.15);ax.set_proj_type('ortho');ax.view_init(elev=4,azim=angle)
                ax.set_axis_off();r=results[name]
                ax.set_title(f"MG {'ON' if r['multigrid'] else 'OFF'} | activation {r['activation']:.0f}\n"
                    f"{r['steps']} steps | {r['elapsed_total_s']:.1f}s | {r['stop_reason']}",color='white',fontsize=11)
            fig.text(.04,.96,'120 deg | Actual native particles | Same camera, scale and light',color='white',fontsize=14)
            fig.text(.04,.025,'Stopping criterion measures geometry stabilization, NOT verified force equilibrium.',color='white',fontsize=10)
            fig.savefig(output/f'{scope}-{angle}.png',dpi=130);plt.close(fig)
    point_overlays(output,states,results,bids,basis)


def point_overlays(output, states, results, surface_ids, basis):
    """Orthographic projections of corresponding BIC vertices, no registration fit."""
    import matplotlib.pyplot as plt
    projected={n:s['positions'][surface_ids].astype(float)@basis*1000 for n,s in states.items()}
    cloud=np.concatenate(list(projected.values()))
    center=(cloud.max(0)+cloud.min(0))/2
    projected={n:p-center for n,p in projected.items()}
    lo=cloud.min(0)-center-5;hi=cloud.max(0)-center+5
    views=[(0,2,'Front / back projection'),(1,2,'Side projection'),(0,1,'Axial projection')]
    colors=['#aeb6c1','#ff796e','#65bbef','#ffd166']
    # Each row has an independent legend; limits are shared across ALL cases.
    groups=[]
    for mg in (0,1):
        pair=[f'held120-mg{mg}-a{a}' for a in (0,1)]
        if all(n in states for n in pair):
            groups.append((f"MG {'ON' if mg else 'OFF'}",[(pair[0],'Passive a=0',colors[0]),
                                                         (pair[1],'Active a=1',colors[1])]))
    requests=[('overlay-activation',groups)]
    groups=[]
    for a in (0,1):
        pair=[f'held120-mg{mg}-a{a}' for mg in (0,1)]
        if all(n in states for n in pair):
            groups.append((f'Activation {a}',[(pair[0],'MG OFF',colors[0]),(pair[1],'MG ON',colors[2])]))
    requests.append(('overlay-mg',groups))
    all_points=[]
    for n,color in zip(('held120-mg0-a0','held120-mg0-a1','held120-mg1-a0','held120-mg1-a1'),colors):
        if n in states:
            r=results[n]
            all_points.append((n,f"MG {'ON' if r['multigrid'] else 'OFF'}, a={r['activation']:.0f}",color))
    requests.append(('overlay-all',[('All saved cases',all_points)]))
    for filename,rows in requests:
        if not rows:continue
        fig,axes=plt.subplots(len(rows),3,figsize=(15,5.2*len(rows)),squeeze=False,facecolor='#11151b')
        for i,(title,items) in enumerate(rows):
            for col,(x,y,view) in enumerate(views):
                ax=axes[i,col];ax.set_facecolor(fig.get_facecolor())
                for n,label,color in items:
                    p=projected[n]
                    ax.scatter(p[:,x],p[:,y],s=5,alpha=.58,color=color,edgecolors='none',label=label)
                ax.set(xlim=(lo[x],hi[x]),ylim=(lo[y],hi[y]),aspect='equal')
                ax.set_title(title+' | '+view,color='white',fontsize=11)
                ax.tick_params(colors='#aeb6c1',labelsize=8)
                ax.set_xlabel('mm',color='#aeb6c1');ax.set_ylabel('mm',color='#aeb6c1')
                for spine in ax.spines.values():spine.set_color('#39414b')
                ax.grid(alpha=.12,color='white')
                if col==0:
                    ax.legend(loc='upper left',bbox_to_anchor=(1.08,1.),borderaxespad=0,
                              facecolor='#11151b',labelcolor='white',edgecolor='#39414b',
                              fontsize=9,markerscale=2)
        steps=', '.join(str(s) for s in sorted({r['steps'] for r in results.values()}))
        fig.suptitle(f'Biceps | 120 deg | {steps} steps | Corresponding surface vertices',color='white',fontsize=15)
        stable=sum(r['geometry_stabilized'] for r in results.values())
        fig.text(.02,.012,'Shared bone frame and metric scale; no alignment, rescaling or shape correction. '
                 f'Stabilized: {stable}/{len(results)}.',
                 color='#c9d0d9',fontsize=10)
        fig.tight_layout(rect=(0,.035,1,.95));fig.savefig(output/(filename+'.png'),dpi=150);plt.close(fig)
    np.savez(output/'overlay-points.npz',surface_ids=surface_ids,basis=basis,center_mm=center,
             **{n:p for n,p in projected.items()})
    atomic_json(output/'overlay-metadata.json',dict(cases=list(states),surface_vertices=len(surface_ids),
        steps={n:r['steps'] for n,r in results.items()},units='mm',same_bone_frame=True,
        registration_fit=False,rescaling=False,shape_correction=False,
        geometry_stabilized={n:r['geometry_stabilized'] for n,r in results.items()}))


if __name__=='__main__':
    raise SystemExit('Run through the guarded held120-review study')
