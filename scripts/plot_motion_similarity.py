"""Standalone figures for the completed motion-similarity ranking study."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import study_motion_similarity as study


def save(fig, path):
    for extension in ('png','svg'):
        fig.savefig(path.with_suffix('.'+extension),dpi=140)
    plt.close(fig)


def main():
    out=study.OUT
    result=json.loads((out/'summary.json').read_text())
    rows=json.loads((study.PANEL/'records.json').read_text())
    windows=np.load(study.PANEL/'windows_scores.npz')
    colors={'identity':'#bd6b16','family':'#167dad','initial':'#777777'}
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for seed in (0,1):
        for objective in ('initial','identity','family'):
            arm=f'seed{seed}_{"identity" if objective=="initial" else objective}'
            if objective!='initial':
                evaluations=[json.loads(line) for line in (out/arm/'evaluations.jsonl').read_text().splitlines()]
                axes[seed,0].plot([r['step'] for r in evaluations],
                    [max(r['M'],1e-8) for r in evaluations],color=colors[objective],label=objective)
            tag='initial' if objective=='initial' else 'best'
            score=np.load(out/arm/(tag+'_scores.npz'))['score']
            points=[]
            for alpha in np.linspace(0,1,9):
                chosen=[(i,r) for i,r in enumerate(rows) if r['panel']=='physical' and
                    r['skill']==3 and r['kind']=='slow' and r['alpha']==alpha]
                values=[float(score[windows['offsets'][i]:windows['offsets'][i+1]].mean()) for i,_ in chosen]
                points.append((np.mean([r['v_rmse_mm_s'] for _,r in chosen]),
                               np.mean(values),min(values),max(values)))
            a=np.array(points)
            axes[seed,1].plot(a[:,0],a[:,1],'o-',color=colors[objective],label=objective)
            axes[seed,1].fill_between(a[:,0],a[:,2],a[:,3],color=colors[objective],alpha=.12)
        axes[seed,0].set(title=f'Seed {seed}: общий dev ranking loss',xlabel='Обновлений на arm',ylabel='M')
        axes[seed,0].set_yscale('log')
        axes[seed,1].set(title=f'Seed {seed}: fast_up, физическое замедление',
            xlabel='Измеренная vRMSE, мм/с',ylabel='S; выше — ближе к эталону',ylim=(-.02,1.02))
        for ax in axes[seed]:ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Одинаковые сети/данные; различаются только отношения родства')
    save(fig,out/'learning_and_transfer')

    fig,axes=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    for seed in (0,1):
        for j,objective in enumerate(('identity','family')):
            arm=f'seed{seed}_{objective}';ax=axes[seed,j]
            distance=np.array(result['evaluations'][arm]['best']['dev']['mean_distance'])
            image=ax.imshow(1-distance,vmin=0,vmax=1,cmap='viridis')
            for row in range(5):
                for col in range(5):ax.text(col,row,f'{1-distance[row,col]:.2f}',ha='center',va='center',fontsize=9,
                    color='white' if 1-distance[row,col]<.5 else 'black')
            ax.set(xticks=range(5),yticks=range(5),xticklabels=study.s.NAMES,yticklabels=study.s.NAMES,
                title=f'{arm}, best: среднее S на dev',xlabel='Выполненное движение',ylabel='Reference')
            fig.colorbar(image,ax=ax,shrink=.75)
    save(fig,out/'reference_similarity')

    fig,axes=plt.subplots(3,5,figsize=(16,9),constrained_layout=True)
    for skill,name in enumerate(study.s.NAMES):
        kinds=('slow','ripple','pause') if skill else ('drift_up','drift_down','ripple')
        for row,kind in enumerate(kinds):
            ax=axes[row,skill]
            for seed in (0,1):
                for objective in ('identity','family'):
                    score=np.load(out/f'seed{seed}_{objective}'/'best_scores.npz')['score']
                    mean=[]
                    for alpha in np.linspace(0,1,9):
                        ids=[i for i,r in enumerate(rows) if r['panel']=='physical' and
                            r['skill']==skill and r['kind']==kind and r['alpha']==alpha]
                        mean.append(np.mean([score[windows['offsets'][i]:windows['offsets'][i+1]].mean() for i in ids]))
                    ax.plot(np.linspace(0,1,9),mean,'o-' if seed==0 else 's--',markersize=3,
                        color=colors[objective],label=f'{objective}, seed{seed}')
            ax.set(title=f'{name}: {kind}',xlabel='Искажение задания α',ylabel='Среднее S',ylim=(-.02,1.02))
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Новые физические отклонения; checkpoint выбран только по dev эталонам')
    save(fig,out/'physical_curves')
    sources={str(Path(__file__)):study.s.sha(Path(__file__))}
    study.s.write(out/'plot_sources.json',sources)
    print('PLOTS_COMPLETE',flush=True)


if __name__=='__main__':main()
