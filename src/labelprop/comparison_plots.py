"""Descriptive paired-draw figures; SD bars are not confidence intervals."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def _estimate(values, valid):
    if not np.all(valid):
        return None
    return np.mean(values, axis=0), np.std(values, axis=0, ddof=1)


def _legend(fig):
    fig.legend(handles=[Line2D([], [], marker='o', ls='none', color='#2764AD', label='Raw'),
                        Line2D([], [], marker='o', ls='none', color='#00856A', label='CMN at raw-selected bandwidth')],
               loc='upper center', ncol=2, frameon=False)


def plot_selected_metrics(result, budgets, n_nodes):
    fig, axes = plt.subplots(3, len(budgets), figsize=(12, 10), squeeze=False)
    groups = [('1NN', 0, None), ('kNN LOO', 1, None), ('NW LOO', 4, 5),
              ('H10 LOO', 8, 9), ('Hfull LOO', 12, 13)]
    names = ['Accuracy (co-primary)', 'Balanced accuracy (co-primary)', 'SIRA recall (secondary, exploratory)']
    for b, budget in enumerate(budgets):
        for k, name in enumerate(names):
            ax = axes[k, b]
            for i, (_, raw, cmn) in enumerate(groups):
                for j, offset, color in [(raw, -.09, '#2764AD'), (cmn, .09, '#00856A')]:
                    if j is None:
                        continue
                    estimate = _estimate(100*result['metrics'][b, :, j, k], result['valid'][b, :, j])
                    if estimate is None:
                        ax.text(2, i+offset, 'incomplete: withheld', color='#AA3333', fontsize=7)
                    else:
                        mean, sd = estimate
                        ax.errorbar(mean, i+offset, xerr=sd, fmt='o', color=color, capsize=3, lw=1.4, ms=4)
            ax.set(yticks=np.arange(5), yticklabels=[v[0] for v in groups], xlim=(0,100),
                   xlabel='Mean ± label-draw SD (%)', title=f'l={budget}: {name}')
            ax.invert_yaxis()
            ax.grid(axis='x', color='#DDDDDD', lw=.6)
            ax.spines[['top','right']].set_visible(False)
    _legend(fig)
    R = result['valid'].shape[1]
    fig.text(.025,.015,
             f'Dry Bean 07, n={n_nodes:,} R2 inliers; same first {R} saved draws, l=35/150. Identical query nodes within each comparison.\n'
             'Co-primary evaluation: accuracy and balanced accuracy. SIRA secondary after development findings. Selection uses raw LOO accuracy.\n'
             f'Bars: draw SD, not new-dataset confidence intervals. All {R} draws required per estimate; incomplete estimates withheld. CMN not separately tuned.', fontsize=8)
    fig.tight_layout(rect=(0,.105,1,.955))
    return fig


def plot_policy_differences(result, budgets, n_nodes):
    fig, axes = plt.subplots(3, len(budgets), figsize=(12,9), squeeze=False)
    for f,(name,fixed,selected) in enumerate([('NW',2,4),('H10',6,8),('Hfull',10,12)]):
        for b,budget in enumerate(budgets):
            ax = axes[f,b]
            for cmn,offset,color in [(0,-.10,'#2764AD'),(1,.10,'#00856A')]:
                valid = result['valid'][b,:,fixed+cmn] & result['valid'][b,:,selected+cmn]
                delta = 100*(result['metrics'][b,:,selected+cmn]-result['metrics'][b,:,fixed+cmn])
                estimate = _estimate(delta,valid)
                if estimate is None:
                    ax.text(.04,.10+cmn*.15,'incomplete pairs: withheld',transform=ax.transAxes,color='#AA3333',fontsize=8)
                else:
                    mean,sd = estimate
                    ax.errorbar(mean,np.arange(3)+offset,xerr=sd,fmt='o',color=color,capsize=3,lw=1.4,ms=4)
            ax.axvline(0,lw=.8,color='#555555')
            ax.set(yticks=np.arange(3),yticklabels=['Accuracy','Balanced accuracy','SIRA recall'],
                   xlabel='LOO minus sigma=m (pp)',title=f'{name}, l={budget}')
            ax.invert_yaxis()
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='x',lw=.6,color='#DDDDDD')
    _legend(fig)
    R = result['valid'].shape[1]
    fig.text(.025,.015,
             f'Dry Bean 07, n={n_nodes:,}; first {R} identical draws. Each family: geometric sigma=m versus raw-accuracy LOO.\n'
             f'Points: mean paired gain; bars: paired draw SD, not confidence intervals. All {R} pairs required; failures retained and incomplete means withheld.\n'
             'Positive values favour LOO. Accuracy/balanced accuracy co-primary; SIRA secondary. No family/rule selected from query scores.',fontsize=8)
    fig.tight_layout(rect=(0,.115,1,.95))
    return fig


def plot_class_differences(result,budgets,classes,n_nodes):
    pairs=[(8,4,'H10 raw'),(12,4,'Hfull raw'),(9,5,'H10 CMN'),(13,5,'Hfull CMN')]
    values=np.full((len(budgets),len(classes),4),np.nan)
    for b in range(len(budgets)):
        for j,(left,right,_) in enumerate(pairs):
            if (result['valid'][b,:,left] & result['valid'][b,:,right]).all():
                values[b,:,j]=100*(result['recall'][b,:,left]-result['recall'][b,:,right]).mean(axis=0)
    finite=values[np.isfinite(values)]
    limit=max(1,np.max(np.abs(finite))) if len(finite) else 1
    fig,axes=plt.subplots(1,len(budgets),figsize=(12,6),squeeze=False)
    cmap=plt.get_cmap('RdBu').copy();cmap.set_bad('#DDDDDD')
    for b,budget in enumerate(budgets):
        ax=axes[0,b]
        im=ax.imshow(values[b],vmin=-limit,vmax=limit,cmap=cmap,aspect='auto')
        ax.set(xticks=np.arange(4),xticklabels=[v[2] for v in pairs],yticks=np.arange(len(classes)),
               yticklabels=classes,title=f'l={budget}: selected harmonic minus NW')
        ax.tick_params(axis='x',labelrotation=25)
        for c in range(len(classes)):
            for j in range(4):
                v=values[b,c,j]
                ax.text(j,c,f'{v:+.1f}' if np.isfinite(v) else 'NA',ha='center',va='center',
                        color='white' if np.isfinite(v) and abs(v)>.6*limit else '#222222',fontsize=9)
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label='Recall difference (pp)')
    R=result['valid'].shape[1]
    fig.text(.025,.02,
             f'Dry Bean 07, n={n_nodes:,}; same first {R} draws. Mean paired class-recall changes at raw-LOO-selected sigma.\n'
             f'Raw/CMN compare matching rules. All {R} pairs required per entry; NA means withheld, not zero. Full class pattern retained beyond SIRA.\n'
             'Class labels used here only for assessment. This does not establish a geometric cause or cluster-assumption violation.',fontsize=8)
    fig.tight_layout(rect=(0,.15,1,1))
    return fig
