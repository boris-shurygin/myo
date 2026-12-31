"""Post-selection coordinate plots and matched summaries for temporal memory."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/temporal_memory/TM01'
TITLES={0:'Удержание',1:'Подъём',2:'Спуск',3:'Быстрый подъём',4:'Быстрый спуск'}


def trace(case):
    a=np.asarray(case['burnin']+case['physical_samples'],float)
    return np.r_[0.,a[:,13]*20],np.r_[case['q0_mm'],a[:,1]*1000]


def main():
    data=json.loads((OUT/'stress.json').read_text());assert data['status']=='complete'
    summaries={key:{kind:value[kind]['summary'] for kind in ('hold_long','pulse')}
               for key,value in data['policies'].items()}
    recovery={}
    for key,value in data['policies'].items():
        rows=value['pulse']['cases'];times=[r['recovered_after_s'] for r in rows if r['recovered_after_s'] is not None]
        recovery[key]=dict(recovered=len(times),total=len(rows),median_s=float(np.median(times)) if times else None,
            recovery_v_rmse_mm_s=float(np.mean([r['recovery_v_rmse_mm_s'] for r in rows])),
            maximum_v_error_mm_s=max(r['max_v_error_mm_s'] for r in rows))
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for context,ax in enumerate(axes):
        for name,tag,color,style in (('MHP01','best','grey','--'),('MHP01','last','grey',':'),
                                    ('TM01','best','tab:blue','--'),('TM01','last','tab:blue','-')):
            row=next(r for r in data['policies'][f'{name}/{tag}']['hold_long']['cases'] if r['context']==context)
            ax.plot(*trace(row),style,color=color,label=f'{name} {tag}',linewidth=2)
        ax.axhline(row['q0_mm'],color='grey',linestyle=':',label='Начальная координата')
        ax.set(title=f"Удержание, q0={row['q0_mm']:.2f}мм",xlabel='Время, мс',ylabel='Координата, мм')
        ax.grid(alpha=.25);ax.legend()
    fig.suptitle('Длительное удержание: best и last с памятью и без неё')
    for ext in ('png','svg'):fig.savefig(OUT/f'stress_hold_positions.{ext}',dpi=150)
    plt.close(fig)
    for skill,title in TITLES.items():
        fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        for ax,force in zip(axes,(-.2,.2)):
            for name,style in (('MHP01','--'),('TM01','-')):
                row=next(r for r in data['policies'][f'{name}/best']['pulse']['cases']
                         if r['skill_id']==skill and r['context']==1 and r['force_N']==force)
                ax.plot(*trace(row),style,label=name,linewidth=2)
            ax.axvspan(400,440,color='grey',alpha=.2,label='Внешний импульс')
            ax.set(title=f"q0={row['q0_mm']:.2f}мм, сила{force:+.1f}Н",xlabel='Время, мс',ylabel='Координата, мм')
            ax.grid(alpha=.25);ax.legend()
        fig.suptitle(f'{title}: реакция на внешний толчок, best')
        for ext in ('png','svg'):fig.savefig(OUT/f'stress_{skill}_positions.{ext}',dpi=150)
        plt.close(fig)
    (OUT/'stress_analysis.json').write_text(json.dumps(dict(summaries=summaries,recovery=recovery),indent=2)+'\n')
    print(json.dumps(dict(summaries=summaries,recovery=recovery),indent=2))


if __name__=='__main__':main()
