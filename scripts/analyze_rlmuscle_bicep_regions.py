"""CPU geometry/mask/boundary audit with metric images; never run or edit FEM."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from rlmuscle_stream import atomic_json

COLORS=['#c94e48','#e9a43c','#22af9e','#456fc0']
LABELS=['Брюшко: m < 0,5','Переход: 0,5 ≤ m < 0,9',
        'm ≥ 0,9: есть свободные вершины','Все 4 вершины жёстко закреплены']
ORDERS=((1,2,3),(0,3,2),(0,1,3),(0,2,1))


def components(cells,selected):
    selected=np.flatnonzero(selected);parent={int(i):int(i) for i in selected};seen={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i in selected:
        for order in ORDERS:
            key=tuple(sorted(cells[i,list(order)]))
            if key in seen:parent[find(int(i))]=find(seen[key])
            else:seen[key]=int(i)
    groups={}
    for i in selected:groups.setdefault(find(int(i)),[]).append(int(i))
    return [np.array(ids) for ids in groups.values()]


def boundary(cells,rest):
    faces=np.concatenate([cells[:,order] for order in ORDERS]);owner=np.tile(np.arange(len(cells)),4)
    opposite=np.concatenate([cells[:,i] for i in range(4)])
    _,inv,counts=np.unique(np.sort(faces,axis=1),axis=0,return_inverse=True,return_counts=True)
    keep=counts[inv]==1;faces,owner,opposite=faces[keep],owner[keep],opposite[keep]
    inward=np.einsum('ij,ij->i',np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),
                     rest[opposite]-rest[faces[:,0]])>0
    faces[inward]=faces[inward][:,[0,2,1]]
    return faces,owner


def dimensions(points):
    center=points.mean(0);basis=np.linalg.svd(points-center,full_matrices=False)[2]
    if np.linalg.det(basis)<0:basis[2]*=-1
    dims=np.ptp((points-center)@basis.T,axis=0)*1000
    return dims,basis,center


def section(polys,classes,depth=0.):
    result=[];owners=[]
    for i,tet in enumerate(polys):
        d=tet[:,1]-depth
        if d.min()>0 or d.max()<0:continue
        points=[]
        points.extend(tet[np.abs(d)<1e-9])
        for a,b in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)):
            if d[a]*d[b]<0:
                t=-d[a]/(d[b]-d[a]);points.append(tet[a]+t*(tet[b]-tet[a]))
        if len(points)<3:continue
        q=np.unique(np.round(np.array(points)[:,[0,2]],9),axis=0)
        if len(q)<3:continue
        c=q.mean(0)
        order=np.argsort(np.arctan2(q[:,1]-c[1],q[:,0]-c[0]))
        result.append(q[order]);owners.append(classes[i])
    return result,np.array(owners,dtype=int)


def run(dataset,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    dataset=dataset.resolve();output=output.resolve()
    if output.exists():raise RuntimeError('Use a new report directory')
    output.mkdir(parents=True)
    source=dataset/'a0.npz';digest=hashlib.sha256(source.read_bytes()).hexdigest()
    s=np.load(source);p=s['positions'].astype(float);rest=s['rest'].astype(float);tets=s['tets']
    mask=s['tendonmask'][tets].mean(1);hard=np.zeros(len(p),bool);hard[s['hard_ids']]=True
    fixed=hard[tets].all(1)
    if np.any(fixed&(mask<.9)):raise RuntimeError('Unexpected fixed element outside high mask')
    classes=np.where(mask<.5,0,np.where(mask<.9,1,np.where(fixed,3,2)))
    assert np.bincount(classes,minlength=4).tolist()==[2648,859,51,380]
    reg=np.load(ROOT/'.cache/rlmuscle/mujoco-arm-v3/registration.npz')
    bones=s['bones'].astype(float);h=bones[reg['humerus']]
    up=np.linalg.svd(h-h.mean(0),full_matrices=False)[2][0]
    if up@(h.mean(0)-reg['pivot'])<0:up=-up
    normal=np.array(reg['axis'],float);normal/=np.linalg.norm(normal)
    up-=normal*(up@normal);up/=np.linalg.norm(up);right=np.cross(normal,up)
    basis=np.stack((right,normal,up),axis=1)
    np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-12)
    center=p.mean(0);xyz=(p-center)@basis*1000;bone_xyz=(bones-center)@basis*1000
    whole_dims,_,_=dimensions(p);belly_ids=np.flatnonzero(classes==0)
    belly_dims,_,_=dimensions(p[np.unique(tets[belly_ids])])
    ends=components(tets,mask>=.5)
    if len(ends)!=3:raise RuntimeError('Expected three end regions at threshold .5')
    distal=min(ends,key=lambda e:xyz[np.unique(tets[e]),2].mean())
    upper=sorted([e for e in ends if e is not distal],key=lambda e:xyz[np.unique(tets[e]),0].mean())
    ends=[('Верхний A',upper[0]),('Верхний B',upper[1]),('Нижний',distal)]
    report=dict(source=str(source),source_sha256=digest,pose='saved passive90deg',
        method='PCA bounding extents of exact connected tet subsets, mm; NOT traced anatomical tendon length',
        whole_pca_mm=whole_dims.tolist(),belly_pca_mm=belly_dims.tolist(),
        mask_thresholds=[.5,.9],classes=[dict(name=LABELS[k],tets=int((classes==k).sum())) for k in range(4)],
        ends=[],geometry_modified=False,solver_rerun=False,anatomy_validated=False)
    for name,cells in ends:
        ids=np.unique(tets[cells]);dims,axes,c=dimensions(p[ids])
        row=dict(name=name,tets=len(cells),pca_mm=dims.tolist(),regions={})
        for k in range(4):
            selected=cells[classes[cells]==k]
            if not len(selected):continue
            q=p[np.unique(tets[selected])];own,_,_=dimensions(q)
            row['regions'][str(k)]=dict(tets=len(selected),own_pca_mm=own.tolist(),
                span_on_end_axis_mm=float(np.ptp(q@axes[0])*1000))
        report['ends'].append(row)
    atomic_json(output/'measurements.json',report)
    faces,owner=boundary(tets,rest)
    legend=[Patch(facecolor=COLORS[k],label=LABELS[k]) for k in range(4)]
    def surface(ax,coords,faces,owner,region_classes,alpha=1):
        tri=coords[faces];order=np.argsort(tri[:,:,1].mean(1))
        ax.add_collection(PolyCollection(tri[order][:,:,[0,2]],facecolors=np.array(COLORS)[region_classes[owner[order]]],
            edgecolors='#272727',linewidths=.12,alpha=alpha))
    def style(ax):
        ax.set_aspect('equal');ax.set_xlabel('мм');ax.set_ylabel('мм вдоль плеча')
        ax.grid(alpha=.18);ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_color('#aaa')
    # Exact visible boundary and an exact planar section through the same volume.
    fig,axes=plt.subplots(1,2,figsize=(11,10),facecolor='white')
    for ax in axes:style(ax)
    # Only contextual bones close to the biceps, not a reconstruction of anatomy.
    bonefaces=reg['triangles'];keep=np.isin(reg['bone_groups'],[i for i,n in enumerate(reg['bone_names'])
        if n.startswith('R_') and any(w in n for w in ('humerus','ulna','radius','scapula','clavicle'))])
    bone_tri=bone_xyz[bonefaces[keep]]
    axes[0].add_collection(PolyCollection(bone_tri[:,:,[0,2]],facecolors='#b0b3b8',edgecolors='none',alpha=.06))
    surface(axes[0],xyz,faces,owner,classes)
    depth=float(np.median(xyz[:,1]));polys,cls=section(xyz[tets],classes,depth)
    axes[1].add_collection(PolyCollection(polys,facecolors=np.array(COLORS)[cls],edgecolors='#333',linewidths=.16))
    axes[0].set_title('Наружная поверхность\nКости — полупрозрачный ориентир')
    axes[1].set_title('Плоский разрез через середину брюшка\nПлоскость не проходит через все крепления')
    lo,hi=xyz.min(0),xyz.max(0)
    for ax in axes:ax.set(xlim=(lo[0]-35,hi[0]+45),ylim=(lo[2]-14,hi[2]+14))
    for name,cells in ends:
        c=xyz[np.unique(tets[cells])].mean(0)
        axes[0].annotate(name,(c[0],c[2]),xytext=(hi[0]+12,c[2]+(10 if name=='Верхний A' else -10)),
                         arrowprops=dict(arrowstyle='-',color='#333'),fontsize=10)
    bp=xyz[np.unique(tets[belly_ids])]
    x=lo[0]-16;z0,z1=bp[:,2].min(),bp[:,2].max()
    axes[0].annotate('',(x,z0),(x,z1),arrowprops=dict(arrowstyle='|-|',color='#8c2727'))
    axes[0].text(x-3,(z0+z1)/2,f'Брюшко по маске: {np.ptp(bp[:,2]):.1f} мм',rotation=90,
                 ha='right',va='center',color='#8c2727')
    fig.suptitle('Где разрешена деформация: исходные маска и крепления бицепса',fontsize=15,y=.99)
    fig.legend(handles=legend,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.025),fontsize=10)
    fig.text(.5,.015,'Деформация возможна во всех цветах, кроме синего; упругость материала здесь не закодирована цветом.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.95));fig.savefig(output/'regions-overview.png',dpi=180);plt.close(fig)
    # Each entire non-belly end is rotated rigidly into its OWN local PCA frame.
    fig,axes=plt.subplots(1,3,figsize=(15,8.5),facecolor='white')
    for ax,(name,cells),row in zip(axes,ends,report['ends']):
        ids=np.unique(tets[cells]);dims,axes_local,c=dimensions(p[ids])
        axis=axes_local[0]
        if axis@(c-center)<0:axis=-axis
        horizontal=axes_local[1];normal_local=np.cross(axis,horizontal)
        local=np.stack((horizontal,normal_local,axis),axis=1)
        q=(p-c)@local*1000;f,own=boundary(tets[cells],rest)
        surface(ax,q,f,own,classes[cells]);style(ax)
        ax.set_ylabel('мм вдоль оси участка')
        xmin,xmax=q[ids,0].min(),q[ids,0].max();zmin,zmax=q[ids,2].min(),q[ids,2].max()
        ax.set(xlim=(-40,50),ylim=(-55,55))
        ax.set_title(f'{name}\nВесь конец: {dims[0]:.1f} мм',fontsize=13)
        for k,dx in ((1,xmin-9),(3,xmax+9)):
            sub=cells[classes[cells]==k]
            if not len(sub):continue
            z=q[np.unique(tets[sub]),2];low,high=z.min(),z.max()
            ax.annotate('',(dx,low),(dx,high),arrowprops=dict(arrowstyle='|-|',color=COLORS[k]))
            short='Переход' if k==1 else 'Жёстко'
            ax.text(dx+(-3 if k==1 else 3),(low+high)/2,f'{short}: {high-low:.1f} мм',rotation=90,
                    ha='right' if k==1 else 'left',va='center',color=COLORS[k],fontsize=10)
    fig.suptitle('Крупно: два верхних конца и нижний конец | пассивная геометрия при 90°',fontsize=15)
    fig.legend(handles=legend,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.035),fontsize=10)
    fig.text(.5,.012,'Одинаковый масштаб. Размеры — размахи по локальной оси, не длины анатомических сухожилий; интервалы могут перекрываться.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.93));fig.savefig(output/'regions-ends.png',dpi=180);plt.close(fig)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:raise RuntimeError('Source state changed during read-only audit')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'.cache/rlmuscle/bicep90-stand-01')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.input,args.output)
