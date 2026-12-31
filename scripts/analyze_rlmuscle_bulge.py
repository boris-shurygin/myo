"""CPU-only orientation/girth audit of saved biceps particles; no mesh edits."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parents[1]


def run(first,second,output,all_three=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    first,second,output=map(Path,(first,second,output));output.mkdir(parents=True,exist_ok=True)
    t=np.load(first/'topology.npz');other=np.load(second/'topology.npz')
    for key in ('rest','tets','tendonmask'):np.testing.assert_array_equal(t[key],other[key])
    rest=t['rest'];cells=t['tets'];belly=t['tendonmask']<.5
    q=np.load(first/'final-state.npz')['positions'].astype(float)
    d=np.load(second/'final-state.npz')['positions'].astype(float)
    qr=json.loads((first/'result.json').read_text());dr=json.loads((second/'result.json').read_text())
    _,_,vt=np.linalg.svd(rest-rest.mean(0),full_matrices=False);basis=vt[[1,2,0]].T
    if np.linalg.det(basis)<0:basis[:,0]*=-1
    qc=q[belly].mean(0);dc=d[belly].mean(0)
    u,_,vt=np.linalg.svd((d[belly]-dc).T@(q[belly]-qc));rotation=u@vt
    if np.linalg.det(rotation)<0:u[:,-1]*=-1;rotation=u@vt
    aligned=(d-dc)@rotation+qc
    np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-12)
    assert abs(np.linalg.det(rotation)-1)<1e-12
    def determinants(p):
        v=p[cells];return np.linalg.det(np.transpose(v[:,:3]-v[:,3:4],(0,2,1)))
    np.testing.assert_allclose(determinants(d),determinants(aligned),atol=1e-17,rtol=1e-8)
    rows=[]
    for label,p in [('QS',q),('Dynamic',d),('Dynamic rigid-aligned',aligned)]:
        centered=p[belly]-p[belly].mean(0)
        _,singular,axes=np.linalg.svd(centered,full_matrices=False)
        radial=centered-np.outer(centered@axes[0],axes[0]);radius=np.linalg.norm(radial,axis=1)*1000
        screen=p[belly]@basis
        rows.append(dict(label=label,front_width_p05_p95_mm=float(np.diff(np.percentile(screen[:,1],[5,95]))[0]*1000),
            front_width_full_mm=float(np.ptp(screen[:,1])*1000),mean_radius_own_axis_mm=float(radius.mean()),
            radius95_own_axis_mm=float(np.percentile(radius,95)),pca_std_mm=(singular/np.sqrt(len(centered))*1000).tolist()))
    report=dict(scope='Saved particles, rigid comparison only; no FEM run or corrective deformation',rows=rows,
        rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2,-1,1)))),
        aligned_belly_rms_mm=float(np.sqrt(np.mean(np.sum((aligned[belly]-q[belly])**2,axis=1)))*1000),
        native_fiber_stretch=[qr['final']['mean_fiber_stretch'],dr['final']['mean_fiber_stretch']],
        geometry_accepted=False,dynamic_stabilized=dr['geometry_stabilized'])
    (output/'result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez(output/'comparison-geometry.npz',quasi=q,dynamic=d,aligned=aligned,rotation=rotation,basis=basis,belly=belly)
    faces=np.concatenate([cells[:,order] for order in ((1,2,3),(0,3,2),(0,1,3),(0,2,1))])
    owners=np.tile(np.arange(len(cells)),4);opposite=np.concatenate([cells[:,i] for i in range(4)])
    _,inv,counts=np.unique(np.sort(faces,axis=1),axis=0,return_inverse=True,return_counts=True)
    keep=counts[inv]==1;faces,owners,opposite=faces[keep],owners[keep],opposite[keep]
    inward=np.einsum('ij,ij->i',np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),rest[opposite]-rest[faces[:,0]])>0
    faces[inward]=faces[inward][:,[0,2,1]]
    det0=determinants(rest.astype(float));snapshots=[q,d,aligned];center=rest.mean(0)
    render_labels=[row['label']+f"\nScreen belly width P05-P95: {row['front_width_p05_p95_mm']:.2f} mm" for row in rows]
    angles=(0,180);prefix='orientation'
    if all_three:
        passive=np.load(ROOT/'.cache/rlmuscle/author-bicep-complete-02/state-a0-step0400.npz')['positions'].astype(float)
        np.testing.assert_allclose(passive,rest,atol=1e-8,rtol=0)
        reference_center=passive[belly].mean(0);snapshots=[];transforms=[]
        for label,p in [('passive',passive),('quasistatic',q),('dynamic',d)]:
            pc=p[belly].mean(0)
            u,_,vt=np.linalg.svd((p[belly]-pc).T@(passive[belly]-reference_center));r=u@vt
            if np.linalg.det(r)<0:u[:,-1]*=-1;r=u@vt
            target=(p-pc)@r+reference_center
            np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
            assert abs(np.linalg.det(r)-1)<1e-12
            np.testing.assert_allclose(determinants(p),determinants(target),atol=1e-17,rtol=1e-8)
            snapshots.append(target)
            transforms.append(dict(label=label,rotation=r.tolist(),translation_m=(reference_center-pc@r).tolist(),scale=1.))
        np.savez(output/'three-aligned.npz',passive=snapshots[0],quasi=snapshots[1],dynamic=snapshots[2])
        (output/'three-render.json').write_text(json.dumps(dict(reference='actual passive step400',
            method='rigid alignment of same 775 belly vertices, no scaling or deformation',
            transforms=transforms,quasi_steps=qr['steps'],dynamic_steps=dr['steps'],dynamic_stabilized=dr['geometry_stabilized']),indent=2),encoding='utf-8')
        qsteps=f"{qr['steps']:,}".replace(',',' ');dsteps=f"{dr['steps']:,}".replace(',',' ')
        render_labels=['Пассивная\nактивация 0,0',f'Квазистатика\nактивация 1,0 · {qsteps} шагов',
                       f'Динамика\nактивация 1,0 · {dsteps} шагов']
        angles=(0,90);prefix='three'
    framed=np.concatenate([(p-center)@basis for p in snapshots]);lo,hi=framed.min(0),framed.max(0)
    middle=(lo+hi)/2;extent=(hi-lo)*1.15
    for angle in angles:
        fig=plt.figure(figsize=(14,7),facecolor='#11151b')
        for i,p in enumerate(snapshots):
            ax=fig.add_subplot(1,3,i+1,projection='3d',facecolor='#11151b')
            colors=np.tile(np.array([.65,.18,.16,1.]),(len(faces),1))
            colors[(determinants(p)/det0)[owners]<=0]=[1,.74,.1,1]
            xyz=(p-center)@basis
            ax.add_collection3d(Poly3DCollection(xyz[faces],facecolors=colors,linewidth=0,shade=True,
                lightsource=LightSource(azdeg=30,altdeg=45)))
            ax.set(xlim=(middle[0]-extent[0]/2,middle[0]+extent[0]/2),
                ylim=(middle[1]-extent[1]/2,middle[1]+extent[1]/2),zlim=(middle[2]-extent[2]/2,middle[2]+extent[2]/2))
            ax.set_box_aspect(extent.copy(),zoom=1.25 if all_three else 1.1);ax.set_proj_type('ortho');ax.view_init(elev=5,azim=angle);ax.set_axis_off()
            ax.set_title(render_labels[i],color='white',fontsize=12)
        title='Одна ориентация · ортографическая проекция · общий масштаб и свет' if all_three else 'Same saved final states, identical scale / camera / lighting'
        note='Совмещение: только поворот и перенос. Форма не менялась. Динамика продолжает двигаться.' if all_three else 'Right: rigid comparison transform ONLY; no shape correction. Dynamic state remains moving.'
        fig.text(.03,.94,title,color='white',fontsize=13)
        fig.text(.03,.035,note,color='white',fontsize=10)
        fig.savefig(output/f'{prefix}-{angle}.png',dpi=150 if all_three else 130,facecolor=fig.get_facecolor());plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',type=Path,default=ROOT/'.cache/rlmuscle/author-bicep-quasi-converge-01')
    parser.add_argument('--second',type=Path,default=ROOT/'.cache/rlmuscle/author-bicep-dynamic-converge-01')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--all-three',action='store_true',help='Align passive, QS and dynamic to the same passive orientation')
    args=parser.parse_args();run(args.first,args.second,args.output,args.all_three)
