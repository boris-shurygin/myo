"""Readable empirical CDFs for saved KD01 scores; no fitting or policy loading."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/kinematic_fixed_cycle/KD01'


def main():
    choices=[('Исходный D',RUN/'initial_scores.npz'),
        ('A: дольше, R1=5',RUN/'A_more_fit/last_scores.npz'),
        ('B: дольше, R1=0',RUN/'B_no_R1/last_scores.npz'),
        ('C: удержания, R1=5',RUN/'C_hold_data/last_scores.npz'),
        ('D: удержания, R1=0; best3968',RUN/'D_no_R1_hold/best_scores.npz'),
        ('D: удержания, R1=0; last4096',RUN/'D_no_R1_hold/last_scores.npz')]
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for ax,(label,path) in zip(axes.ravel(),choices,strict=True):
        with np.load(path) as a:
            for key,name in (('real_dev','Эталон'),('replay','Старые отрицательные'),('hold_dev_center','Удержание центра')):
                x=np.sort(a[key]);y=np.arange(1,len(x)+1)/len(x)
                ax.step(np.r_[-10,x,10],np.r_[0,y,1],where='post',label=name,linewidth=1.6)
        ax.axvline(0,color='.5',linestyle='--',linewidth=.9)
        ax.set(title=label,xlabel='Сырой выход D',ylabel='Доля ответов ≤ D',xlim=(-2,2),ylim=(-.02,1.02))
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower right')
    fig.suptitle('Распределения ответов D: все выборки, показан диапазон −2…2')
    fig.savefig(RUN/'score_cdf.png',dpi=150);plt.close(fig)
    # The steep spikes of constant holds make per-family density histograms
    # unreadable. CDF keeps those point-like concentrations and the full mass.
    print('Saved '+str(RUN/'score_cdf.png'))


if __name__=='__main__':main()
