"""Explicitly restrict a train-fitted code chart before upper-policy training."""
import copy
from dataclasses import fields

import numpy as np
import torch

from .vertical_motion import Motion


def restrict_chart(bundle, components):
    """Keep leading train principal directions; never change lower weights."""
    if components is None:
        return bundle
    size=bundle['chart']['components']
    if not 1<=components<=size:
        raise ValueError(f'Chart has {size} fitted components; requested {components}')
    from .vertical_hierarchy import Executor
    executor=Executor(bundle)
    environment=bundle['parent_contract']['environment']
    norm=environment['normalization']
    mean,std=np.array(norm['mean']),np.array(norm['std'])
    names={f.name for f in fields(Motion)}
    windows=[]
    for description in environment['dataset']['train']:
        motion=Motion(**{k:v for k,v in description.items() if k in names})
        for time in np.arange(201)*.02:
            qv=np.stack(motion.reference(time+np.arange(21)*.02),axis=-1)
            windows.append(((qv-mean)/std).ravel())
    with torch.no_grad():
        z=executor.policy.mlp_extractor.encoder(torch.tensor(np.array(windows),dtype=torch.float32)).numpy()
    result=copy.deepcopy(bundle)
    chart=result['chart']
    basis=np.asarray(chart['basis'])[:,:components]
    centered=z-np.asarray(chart['center'])
    chart['explained_variance']=float(np.sum((centered@basis)**2)/np.sum(centered**2))
    chart['basis']=basis.tolist()
    chart['scales']=chart['scales'][:components]
    chart['fitted_components']=size
    chart['components']=components
    chart['fit']+=f'; explicitly retain first{components} principal directions'
    return result


def hold_curve(bundle):
    """A one-dimensional train-code prior for this one-axis stand.

    Index stationary train codes along the first train principal direction.
    No task goal or native outcome is used to assign the upper policy's action.
    This deliberately restricted chart is not a full-body latent-space claim.
    """
    from .vertical_hierarchy import Executor
    executor=Executor(bundle)
    environment=bundle['parent_contract']['environment']
    norm=environment['normalization']
    mean,std=np.array(norm['mean']),np.array(norm['std'])
    descriptions=[m for m in environment['dataset']['train'] if m['family']=='hold']
    windows=[np.tile((np.array([m['start_m'],0.])-mean)/std,21) for m in descriptions]
    with torch.no_grad():
        z=executor.policy.mlp_extractor.encoder(torch.tensor(np.array(windows),dtype=torch.float32)).numpy()
    direction=np.asarray(bundle['chart']['basis'])[:,0]
    order=np.argsort(z@direction)
    z=z[order]
    if len(z)<3 or np.linalg.norm(z[-1]-z[0])<1e-3:raise ValueError('Insufficient distinct stationary train codes')
    result=copy.deepcopy(bundle)
    result['chart']={'kind':'hold_curve','components':1,'scales':[1.],
        'center':z[len(z)//2].tolist(),'knots':z.tolist(),
        'knot_coordinates':np.linspace(0.,1.,len(z)).tolist(),
        'source_names':[descriptions[i]['name'] for i in order],
        'fit':'stationary train codes ordered by first train PCA direction; uniformly indexed knots',
        'mapping':'piecewise-linear interpolation of frozen train-code knots; action in[0,1]',
        'scope':'one-dimensional code prior for the one-axis stand; no general body manifold claim'}
    return result
