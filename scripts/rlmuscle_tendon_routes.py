"""Validate and choose a continuous native wrapping side over a joint range."""
import numpy as np
import mujoco


def select_sides(model,pivot,axis,qmax):
    """Keep attachments and cylinder fixed; place side sites within a valid arc.

    A side site is a routing hint, not an attachment. Search only its angular
    location, requiring native moments/lengths to stay continuous throughout
    the requested interval, with margin to the opposite routing branch.
    """
    data=mujoco.MjData(model)
    x=np.array([1.,0,0]);x-=axis*(x@axis)
    if np.linalg.norm(x)<.1:x=np.array([0.,1,0])-axis*axis[1]
    x/=np.linalg.norm(x);y=np.cross(axis,x)
    qs=np.linspace(0,qmax,281)
    selected={};reports={}
    for name in ('TRIlong','TRIlat','TRImed'):
        sid=model.site(name+'_side').id;tid=model.tendon(name).id
        radius=.04
        records=[]
        for deg in np.arange(0,360,5):
            alpha=np.radians(deg)
            site=pivot+radius*(x*np.cos(alpha)+y*np.sin(alpha))
            model.site_pos[sid]=site
            lengths=[];moments=[]
            for q in qs:
                data.qpos[0]=q;mujoco.mj_forward(model,data)
                lengths.append(float(data.ten_length[tid]));moments.append(float(-data.ten_J.reshape(model.ntendon,1)[tid,0]))
            lengths=np.array(lengths);moments=np.array(moments)
            # Native dLength/dq must agree with the sampled geometric curve.
            error=np.max(np.abs(np.diff(lengths)/np.diff(qs)+(moments[1:]+moments[:-1])/2))
            valid=bool(np.all(moments<-.001) and error<.002)
            records.append(dict(deg=int(deg),valid=valid,site=site,min_moment=float(moments.min()),
                max_moment=float(moments.max()),derivative_error=float(error)))
        good=np.array([r['valid'] for r in records])
        if not good.any():raise RuntimeError(f'No continuous native wrap sector for {name}: {records}')
        # Choose the middle of the widest feasible sector, not a boundary case.
        margins=[]
        bad=np.flatnonzero(~good)
        for i in np.flatnonzero(good):
            distance=36 if not len(bad) else int(np.min(np.minimum((i-bad)%72,(bad-i)%72)))
            margins.append((distance,i))
        margin,index=max(margins)
        chosen=records[index];model.site_pos[sid]=chosen['site']
        selected[name]=chosen['site']
        reports[name]=dict(side_deg=chosen['deg'],valid_sector_count=int(good.sum()),margin_deg=margin*5,
            min_moment_m=chosen['min_moment'],max_moment_m=chosen['max_moment'],
            derivative_error_m=chosen['derivative_error'],samples=len(qs))
    return selected,reports


if __name__=='__main__':
    import json
    from rlmuscle_mujoco import PhysicalArm
    a=PhysicalArm()
    sites,report=select_sides(a.model,np.array(a.config['pivot_m']),np.array(a.config['axis']),np.radians(160)-a.offset)
    print(json.dumps(dict(sites={k:v.tolist() for k,v in sites.items()},report=report)),flush=True)
