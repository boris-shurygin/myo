"""Read-only durations and phases of the existing five-skill reference bank."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_five_skills as c
from myo.motion_similarity import canonical, sha, write

OUT=c.ROOT/'runs/five_skill_reference_timing'


def main():
    torch.set_num_threads(1)
    data=c.read_data();OUT.mkdir(exist_ok=True)
    rows=[]
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
    t=np.arange(46)*c.DT
    for k,name in enumerate(c.NAMES):
        target=np.stack([c.profile(0.,k,x) for x in t]);color=f'C{k}'
        axes[0].plot(t*1000,target[:,0]*1000,label=name,color=color)
        axes[1].plot(t*1000,target[:,1]*1000,label=name,color=color)
        for split in ('train','dev'):
            for demo in data['demonstrations'][split]:
                if demo['skill']!=k:continue
                a=np.asarray(demo['trace']);actual_t=a[:,13]*c.DT
                expected=np.stack([c.profile(demo['q0'],k,x) for x in actual_t])
                np.testing.assert_allclose(a[:,3:5],expected,atol=1e-14,rtol=0)
                assert len(a)==45 and np.isclose(actual_t[-1],.9)
                assert np.allclose(a[9:,4],c.SPEEDS[k],atol=1e-14)
                crossing=np.flatnonzero(np.sign(c.SPEEDS[k])*a[:,2]>=.95*abs(c.SPEEDS[k])) if k else []
                rows.append(dict(name=name,skill=k,split=split,context=demo['context'],
                    duration_ms=900,target_ramp_ms=200 if k else 0,
                    target_constant_velocity_ms=700 if k else 0,
                    target_hold_ms=0 if k else 900,
                    target_total_displacement_mm=float((a[-1,3]-demo['q0'])*1000),
                    actual_total_displacement_mm=float((a[-1,1]-demo['q0'])*1000),
                    actual_final_velocity_mm_s=float(a[-1,2]*1000),
                    first_95_percent_crossing_ms=float(actual_t[crossing[0]]*1000) if len(crossing) else None))
                if split=='train' and demo['context']==1:
                    axes[2].plot(actual_t*1000,a[:,2]*1000,color=color,label=name)
                    axes[2].plot(t*1000,target[:,1]*1000,'--',color=color,alpha=.4)
        e=data['references'][k].reshape(21,2)*[.05,.1]
        np.testing.assert_allclose(e[:,1],c.SPEEDS[k],atol=1e-9)
        h=canonical()[k].reshape(16,2)*[.05,.1]
        np.testing.assert_allclose(h[:,1],c.SPEEDS[k],atol=1e-9)
    axes[0].set(title='Given position trajectory',ylabel='Position relative to start, mm')
    axes[1].set(title='Given velocity trajectory',ylabel='Velocity, mm/s')
    axes[2].set(title='Physical demonstration, central train start',ylabel='Velocity, mm/s')
    for ax in axes:
        ax.axvspan(0,200,color='grey',alpha=.1)
        ax.axvline(400,color='grey',linestyle=':',linewidth=.8)
        ax.set(xlabel='Time from reference start, ms',xlim=(0,900));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);axes[2].legend(fontsize=8)
    fig.suptitle('Five current skills: 900ms records; no braking/hold tail in moving references')
    for ext in ('png','svg'):fig.savefig(OUT/f'trajectories.{ext}',dpi=150)
    plt.close(fig)
    write(OUT/'audit.json',dict(data_sha=sha(c.DATA),script_sha=sha(Path(__file__)),
        sources={str(p.relative_to(c.ROOT)):sha(p) for p in
            (Path(c.__file__),c.ROOT/'src/myo/motion_similarity.py')},
        demonstrations_checked=len(rows),E_reference=dict(frames=21,span_ms=400),
        S_reference=dict(frames=16,span_ms=300),
        S_training_window_endpoints_ms=[400,900],rows=rows,
        new_simulation_steps=0,PPO_updates=0,S_updates=0))
    print(json.dumps(dict(demonstrations_checked=len(rows),PPO_updates=0,S_updates=0,
        new_simulation_steps=0,artifacts=str(OUT))))


if __name__=='__main__':main()
