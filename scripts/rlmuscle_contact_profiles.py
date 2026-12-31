"""Reduced rigid-frame soft contact envelopes measured from source muscle points."""
import xml.etree.ElementTree as ET
import numpy as np


def add_profiles(root,reg,muscle_points):
    pivot=reg['pivot'];axis=reg['axis'];bones=reg['rest'].astype(float)
    names=reg['bone_names'].tolist();faces=reg['triangles'];groups=reg['bone_groups']
    hum=bones[reg['humerus']]
    _,_,vt=np.linalg.svd(hum-hum.mean(0));up=vt[0]
    if up@(hum.mean(0)-pivot)<0:up=-up
    wrist_ids=np.unique(faces[groups==names.index('R_wrist')])
    down=bones[wrist_ids].mean(0)-pivot
    length_down=float(np.linalg.norm(down));down/=length_down
    length_up=float(np.percentile((hum-pivot)@up,99))
    asset=root.find('asset');upper=root.find(".//body[@name='upper_arm']")
    fore=root.find(".//body[@name='forearm']")
    report=[]
    for label,body,direction,length,stations in (
        ('upperarm_tissue_contact',upper,up,length_up,(.10,.22,.38,.55,.72,.87,.96)),
        ('forearm_tissue_contact',fore,down,length_down,(.12,.25,.40,.55,.72,.87,.96))):
        x=axis-direction*(axis@direction);x/=np.linalg.norm(x);y=np.cross(direction,x)
        points=muscle_points.astype(float)-pivot
        longitudinal=points@direction
        vertices=[];sections=[]
        for s in stations:
            distance=np.abs(longitudinal-length*s)
            ids=np.flatnonzero(distance<length*.045)
            if len(ids)<25:ids=np.argsort(distance)[:50]
            uv=np.column_stack((points[ids]@x,points[ids]@y))
            lo,hi=np.percentile(uv,[1,99],axis=0)
            center=(lo+hi)/2;radii=np.maximum((hi-lo)/2,.003)
            # Tissue crossing the shared hinge is not two independent rigid
            # bodies. Retain the old MyoArm crease exclusion: taper the first
            # third, while measuring the remaining bulk from source geometry.
            taper=min(1.,s/.35)
            radii*=taper
            ring_center=pivot+direction*(s*length)+x*center[0]+y*center[1]
            for a in np.linspace(0,2*np.pi,20,endpoint=False):
                vertices.append(ring_center+x*radii[0]*np.cos(a)+y*radii[1]*np.sin(a))
            sections.append(dict(fraction=s,center_m=ring_center.tolist(),radii_m=radii.tolist(),
                crease_taper=taper,source_points=len(ids)))
        vertices=np.array(vertices)
        local=vertices-(pivot if body is fore else 0)
        ET.SubElement(asset,'mesh',name=label+'_mesh',vertex=' '.join(map(str,local.ravel())))
        ET.SubElement(body,'geom',name=label,type='mesh',mesh=label+'_mesh',mass='0',
            contype='0',conaffinity='0',group='5',rgba='.8 .45 .2 .2')
        report.append(dict(name=label,length_m=length,sections=sections))
    contact=ET.SubElement(root,'contact')
    ET.SubElement(contact,'pair',name='arm_soft_tissue',geom1='upperarm_tissue_contact',
        geom2='forearm_tissue_contact',condim='1',margin='0',solref='.03 1',solimp='.1 .95 .015 .5 2')
    return dict(provenance='Our convex section envelopes of unchanged source arm muscle points; uncalibrated soft mechanics proxy',
        pressure_model='MuJoCo compliant contact, same solref/solimp as prior MyoArm contact model',
        activation_dependent=False,profiles=report)
