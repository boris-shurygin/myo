"""Shared source-right-arm bone context for CPU study images; no simulation."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]
BONE_OPACITY=.4


def tendon_mask_colormap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('mask',[(0,'#c94e48'),(.445,'#eea23a'),(.89,'#22af9e'),(1,'#22af9e')])


def tendon_mask_colors(point_mask,cells,hard_ids):
    """Use the same continuous mask palette in both 2D and 3D reviews."""
    colors=tendon_mask_colormap()(np.asarray(point_mask)[cells].mean(1))
    hard=np.zeros(len(point_mask),bool);hard[hard_ids]=True
    colors[hard[cells].all(1)]=[.27,.44,.75,1.]
    return colors


def right_arm_faces(registration):
    names=registration['bone_names'].tolist()
    tokens=('humerus','ulna','radius','scapula','clavicle','wrist','metacarpal','finger')
    selected=[i for i,n in enumerate(names) if n.startswith('R_') and any(t in n for t in tokens)]
    faces=registration['triangles'][np.isin(registration['bone_groups'],selected)].copy()
    if not len(faces):raise RuntimeError('No source right-arm bone faces')
    return faces,[names[i] for i in selected]


def add_bones_2d(ax,xyz,faces):
    from matplotlib.collections import PolyCollection
    tri=xyz[faces];order=np.argsort(tri[:,:,1].mean(1))
    collection=PolyCollection(tri[order][:,:,[0,2]],facecolors='#afa99e',
        edgecolors='none',linewidths=0,alpha=BONE_OPACITY,zorder=1)
    ax.add_collection(collection)
    return collection


def add_bones_3d(ax,xyz,faces,clip=False):
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    collection=Poly3DCollection(xyz[faces],facecolors='#e8ddc8',
        linewidths=0,alpha=BONE_OPACITY,shade=True,axlim_clip=clip,
        lightsource=LightSource(azdeg=30,altdeg=45))
    ax.add_collection3d(collection)
    return collection


def soft_ties(state):
    # Saved targets are indexed by mesh vertex: target_mode=mesh uses identity pts.
    p=np.asarray(state['positions']);target=np.asarray(state['targets'])
    if p.shape!=target.shape:raise RuntimeError('Expected saved mesh-mode targets indexed by vertex')
    free=np.ones(len(p),bool);free[state['hard_ids']]=False
    if 'soft_ids' in state:
        ids=np.asarray(state['soft_ids'],dtype=np.int32)
        if ids.ndim!=1 or np.any(ids<0) or np.any(ids>=len(p)) or len(np.unique(ids))!=len(ids):
            raise RuntimeError('Invalid saved soft attachment vertex IDs')
        if not free[ids].all():raise RuntimeError('Soft attachment overlaps hard pins')
        return ids.copy(),target.copy()
    return np.flatnonzero(free),target.copy()


def add_soft_2d(ax,xyz,target_xyz,ids,markers=True):
    from matplotlib.collections import LineCollection
    lines=np.stack((xyz[ids][:,[0,2]],target_xyz[ids][:,[0,2]]),axis=1)
    collection=LineCollection(lines,colors='#903aad',linewidths=.55,alpha=.7,zorder=3)
    ax.add_collection(collection)
    if markers:
        ax.scatter(target_xyz[ids,0],target_xyz[ids,2],s=7,facecolors='none',edgecolors='#903aad',
            linewidths=.45,alpha=.8,zorder=4)
    return collection


def add_soft_3d(ax,xyz,target_xyz,ids):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    lines=np.stack((xyz[ids],target_xyz[ids]),axis=1)
    collection=Line3DCollection(lines,colors='#d17beb',linewidths=.4,alpha=.65)
    ax.add_collection3d(collection)
    ax.scatter(*target_xyz[ids].T,s=2,c='#d17beb',alpha=.6,depthshade=False)
    return collection


def render_mask(dataset,output):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/rlmuscle/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from analyze_rlmuscle_bicep_regions import boundary,dimensions

    dataset=dataset.resolve();output=output.resolve()
    if output.exists():raise RuntimeError('Use a new render directory; keep previous images')
    output.mkdir(parents=True)
    state=np.load(dataset/'a0.npz');plan=np.load(dataset/'mask-plan.npz')
    report=json.loads((dataset/'mask-plan.json').read_text())
    source_path=Path(report['source']);previous=np.load(source_path)
    for k in ('positions','rest','tets','bones','hard_ids','targets'):
        np.testing.assert_array_equal(state[k],previous[k])
    reg=np.load(ROOT/'.cache/rlmuscle/mujoco-arm-v3/registration.npz')
    p=state['positions'].astype(float);rest=state['rest'];cells=state['tets'];bones=state['bones']
    h=bones[reg['humerus']];up=np.linalg.svd(h-h.mean(0),full_matrices=False)[2][0]
    if up@(h.mean(0)-reg['pivot'])<0:up=-up
    _,raw,center=dimensions(p);axis=raw[0]
    if axis@up<0:axis=-axis
    normal=np.array(reg['axis'],float);normal/=np.linalg.norm(normal)
    axis-=normal*(axis@normal);axis/=np.linalg.norm(axis)
    basis=np.stack((np.cross(normal,axis),normal,axis),axis=1)
    xyz=(p-center)@basis*1000;bone_xyz=(bones-center)@basis*1000
    soft_ids,targets=soft_ties(state);target_xyz=(targets-center)@basis*1000
    settings_path=source_path.parent/'solver-settings.json'
    settings=json.loads(settings_path.read_text())
    if not settings['soft_bone_bindings'] or settings['soft_bone_constraints']!=len(soft_ids):
        raise RuntimeError('Saved source does not confirm the requested soft ties')
    bonefaces,names=right_arm_faces(reg)
    if bonefaces.max()>=len(bones):raise RuntimeError('Bone topology escaped saved point array')
    faces,owner=boundary(cells,rest);tri=xyz[faces];order=np.argsort(tri[:,:,1].mean(1))
    hard=np.zeros(len(rest),bool);hard[state['hard_ids']]=True;fixed=hard[cells].all(1)
    cmap=tendon_mask_colormap()
    for full in (False,True):
        cloud=np.concatenate((xyz,bone_xyz[np.unique(bonefaces)])) if full else xyz
        lo=cloud.min(0)-8;hi=cloud.max(0)+8
        fig,axes=plt.subplots(1,2,figsize=(14,9) if full else (11,10),facecolor='white')
        for ax,mask,title in zip(axes,(previous['tendonmask'],state['tendonmask']),
                               ('Прежняя разметка','Выбранная разметка mask8050-02')):
            collection=add_bones_2d(ax,bone_xyz,bonefaces)
            assert collection.get_alpha()==BONE_OPACITY
            colors=tendon_mask_colors(mask,cells,state['hard_ids'])
            ax.add_collection(PolyCollection(tri[order][:,:,[0,2]],facecolors=colors[owner[order]],
                edgecolors='#333',linewidths=.12,zorder=2))
            add_soft_2d(ax,xyz,target_xyz,soft_ids)
            ax.scatter(xyz[report['tip_vertex_ids'],0],xyz[report['tip_vertex_ids'],2],s=12,c='black',zorder=4)
            ax.set(xlim=(lo[0],hi[0]),ylim=(lo[2],hi[2]),aspect='equal')
            ax.set_xlabel('мм');ax.set_ylabel('мм');ax.set_title(title);ax.grid(alpha=.12)
        fig.suptitle('Кости: непрозрачность 40% | мягкие привязки — фиолетовые линии и цели',fontsize=14)
        fig.text(.5,.035,'Голубой m=0,89; переход оранжевый; красный m=0; синий hard. Мягкие цели — пустые кружки.',ha='center',fontsize=10)
        fig.text(.5,.012,'Пассивная поза 90°. Все 1080 мягких связей: вершина → сохранённая цель, без увеличения длины линий.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.06,1,.95))
        fig.savefig(output/('arm-bones.png' if full else 'mask-before-after.png'),dpi=150);plt.close(fig)
    # Separate close view keeps the mask readable while exposing interior targets.
    fig,ax=plt.subplots(figsize=(7,10),facecolor='white')
    add_bones_2d(ax,bone_xyz,bonefaces)
    colors=cmap(state['tendonmask'][cells].mean(1));colors[fixed]=[.27,.44,.75,1.]
    ax.add_collection(PolyCollection(tri[order][:,:,[0,2]],facecolors=colors[owner[order]],
        edgecolors='none',alpha=.2,zorder=2))
    links=add_soft_2d(ax,xyz,target_xyz,soft_ids)
    assert len(links.get_segments())==len(soft_ids)
    ax.scatter(xyz[soft_ids,0],xyz[soft_ids,2],s=2,c='#303030',alpha=.5,zorder=4)
    cloud=np.concatenate((xyz,target_xyz[soft_ids]));lo=cloud.min(0)-8;hi=cloud.max(0)+8
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[2],hi[2]),aspect='equal',xlabel='мм',ylabel='мм')
    ax.grid(alpha=.12);ax.set_title('1080 мягких привязок K=1e6\nЛиния: вершина → цель; кружок: цель XPBD')
    fig.text(.5,.025,'Цели учитывают исходное смещение от кости; это не точки на её поверхности.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(output/'soft-bindings.png',dpi=150);plt.close(fig)
    np.savez(output/'soft-bindings.npz',vertex_ids=soft_ids,positions=p[soft_ids],
        targets=targets[soft_ids],hard_ids=state['hard_ids'],stiffness=settings['soft_bone_stiffness'])
    atomic_json(output/'render.json',dict(ok=True,dataset=str(dataset),source_previous=str(source_path),
        source_state_sha256=hashlib.sha256((dataset/'a0.npz').read_bytes()).hexdigest(),
        source_maskplan_sha256=hashlib.sha256((dataset/'mask-plan.npz').read_bytes()).hexdigest(),
        bone_opacity=BONE_OPACITY,bone_triangles=len(bonefaces),bone_names=names,
        soft_links=len(soft_ids),soft_stiffness=settings['soft_bone_stiffness'],
        soft_targets='Exact saved target_pos+rest_offset, identity vertex mapping in mesh target mode',
        only_right_arm=True,geometry_changed=False,mask_changed=False,
        solver_rerun=False,UE_launched=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();render_mask(args.input,args.output)


if __name__=='__main__':main()
