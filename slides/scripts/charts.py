from style import *
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
def save(fig,name): fig.savefig(OUT+name+'.svg',bbox_inches='tight',pad_inches=0.05); plt.close(fig)

# ---- 1. paired H10 LOO - NW LOO per draw (11_comparison_detail) ----
d=pd.read_csv(T+'11_comparison_detail.csv')
pairs=[(35,False),(35,True),(150,False),(150,True)]
fig,axes=plt.subplots(1,2,figsize=(9.2,4.6),sharey=True)
pt=pd.read_csv(T+'11_comparison_paired.csv')
for ax,metric,lab in zip(axes,['accuracy','balanced_accuracy'],['Accuracy','Balanced accuracy']):
    ax.axhline(0,color=MUTED,lw=1)
    for i,(l,cmn) in enumerate(pairs):
        L='H10 LOO'+(' + CMN' if cmn else ''); R='NW LOO'+(' + CMN' if cmn else '')
        a=d[(d.labels==l)&(d.configuration==L)].set_index('draw')[metric]
        b=d[(d.labels==l)&(d.configuration==R)].set_index('draw')[metric]
        diff=(a-b).dropna()*100
        row=pt[(pt.labels==l)&(pt.left==L)&(pt.right==R)&(pt.metric==metric)].iloc[0]
        assert abs(row.mean_pp-diff.mean())<1e-6, (l,cmn,metric)
        col=ORANGE if l==150 else '#C9A0A8'
        x=i+np.linspace(-0.18,0.18,len(diff))
        ax.scatter(x,diff.values,s=46,color=col,alpha=.85,zorder=3,edgecolor='white',lw=.6)
        ax.plot([i-.28,i+.28],[diff.mean()]*2,color=PLUM if l==150 else MUTED,lw=3,zorder=4)
        w=int((diff>0).sum())
        ax.text(i,ax.get_ylim()[1] if False else 13.2,f"{w}/10",ha='center',fontsize=17,fontweight='bold',color=PLUM if l==150 else MUTED)
    ax.set_xticks(range(4)); ax.set_xticklabels(['raw','CMN','raw','CMN'])
    ax.set_ylim(-9,15); ax.set_title(lab,loc='left',pad=16)
    ax.text(0.5,-0.2,'l = 35',transform=ax.get_xaxis_transform(),ha='center',color=MUTED,fontsize=17)
    ax.text(2.5,-0.2,'l = 150',transform=ax.get_xaxis_transform(),ha='center',color=PLUM,fontsize=17,fontweight='bold')
    ax.axvline(1.5,color=GRID,lw=1)
axes[0].set_ylabel('H10 LOO − NW LOO (pp)')
fig.tight_layout(w_pad=2); save(fig,'paired_h10_nw')

# ---- 2. method means at l=150 (11_comparison_summary + SVM) ----
s=pd.read_csv(T+'11_comparison_summary.csv'); sv=pd.read_csv(T+'14_svm_sigma_summary.csv')
# ---- 3. SIRA error vs DERMASON fraction (12_sira_edge_errors), l=140 harmonic ----
e=pd.read_csv(T+'12_sira_edge_errors.csv'); r=e[(e.labels==140)&(e.method=='harmonic')].iloc[0]
cols=['error[f = 0]','error[0 < f <= 0.2]','error[0.2 < f <= 0.5]','error[f > 0.5]']
vals=[r[c]*100 for c in cols]
fig,ax=plt.subplots(figsize=(7.4,4.6))
colors=['#F6C9A8','#F2A27A','#EC7A4E',ORANGE]
b=ax.bar(range(4),vals,color=colors,width=.66)
b[-1].set_color('#C2410C')
for i,v in enumerate(vals): ax.text(i,v+2,f"{v:.0f}%",ha='center',fontsize=24,fontweight='bold',color=PLUM)
ax.set_xticks(range(4)); ax.set_xticklabels(['0','0 – 0.2','0.2 – 0.5','> 0.5'],fontsize=18)
ax.set_xlabel("share of a SIRA grain's edge weight going to DERMASON neighbours",fontsize=17,color=MUTED)
ax.set_ylabel('SIRA error rate (%)'); ax.set_ylim(0,100); ax.spines['left'].set_visible(False); ax.tick_params(left=False); ax.set_yticks([])
save(fig,'sira_error')
print('SIRA',vals, r.share_errors_to_dermason, e[['labels','method','auc_mean','auc_draws']].values.tolist())

# ---- 4. K-means clusters vs varieties (04_clusters_vs_varieties) ----
c=pd.read_csv(T+'04_clusters_vs_varieties.csv'); k=c[c.method=='K-means'].pivot(index='variety',columns='cluster',values='count')
order=['DERMASON','SIRA','SEKER','HOROZ','CALI','BARBUNYA','BOMBAY']; k=k.loc[order]
k=k[k.idxmax(axis=0).map(order.index).sort_values().index] if False else k
dom=k.idxmax(axis=0); k=k[sorted(k.columns,key=lambda j:(order.index(dom[j]),-k[j].max()))]
share=k.div(k.sum(axis=1),axis=0)
fig,ax=plt.subplots(figsize=(7.6,5.2))
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('c',['#FFF8F2','#F6B98A',ORANGE,'#7A1F3D'])
ax.imshow(share.values,cmap=cm,vmin=0,vmax=1,aspect='auto')
for i in range(7):
    for j in range(7):
        v=k.values[i,j]
        if v>0: ax.text(j,i,f"{v:,}",ha='center',va='center',fontsize=16,color='white' if share.values[i,j]>.45 else INK)
ax.set_yticks(range(7)); ax.set_yticklabels(order,fontsize=16)
ax.set_xticks(range(7)); ax.set_xticklabels([f"C{j+1}" for j in range(7)],fontsize=16)
ax.set_xlabel('K-means cluster (K = 7, R2)',color=MUTED); 
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
ax.add_patch(Rectangle((-.5,-.5),1,2,fill=False,ec=PLUM,lw=3))
save(fig,'kmeans')
print(k)

# ---- 5. Label budget (06_accuracy_by_l) ----
a=pd.read_csv(T+'06_accuracy_by_l.csv'); a=a[a.set=='unlabelled graph nodes']
fig,ax=plt.subplots(figsize=(7.8,4.8))
for m,col,lab in [('harmonic',PLUM,'harmonic argmax'),('CMN (Zhu q)',ORANGE,'CMN (Zhu q)')]:
    g=a[a.method==m]; ax.plot(g.l,g['mean']*100,'-o',color=col,lw=2.5,label=lab,ms=7)
    ax.fill_between(g.l,(g['mean']-g['std'])*100,(g['mean']+g['std'])*100,color=col,alpha=.13,lw=0)
ax.set_xscale('log'); ax.set_xticks([7,14,35,70,140,350,700]); ax.set_xticklabels(['7','14','35','70','140','350','700'])
ax.set_xlabel('labelled grains l (log scale)'); ax.set_ylabel('accuracy on unlabelled nodes (%)'); ax.set_ylim(15,100)
ax.legend(frameon=False,loc='lower right'); ax.grid(axis='y',color=GRID)
save(fig,'budget')
# ---- 6. vary-U (06_vary_u, variant a) ----
v=pd.read_csv(T+'06_vary_u.csv'); v=v[v.variant=='a_sigma_m_subsample']
fig,axes=plt.subplots(1,2,figsize=(9.6,4.4),sharey=True)
for ax,m,tt in zip(axes,['harmonic','CMN (Zhu q)'],['raw harmonic','CMN (Zhu q)']):
    for l,col in [(7,ORANGE),(35,'#B8435A'),(140,PLUM)]:
        g=v[(v.method==m)&(v.l==l)]; ax.plot(g.n,g['mean']*100,'-o',color=col,lw=2.5,label=f'l = {l}')
    ax.set_xscale('log'); ax.set_xticks([500,1000,3000,13460]); ax.set_xticklabels(['500','1k','3k','13,460'])
    ax.set_title(tt,loc='left'); ax.grid(axis='y',color=GRID); ax.set_xlabel('graph nodes n')
axes[0].set_ylabel('accuracy on fixed S₅₀₀ queries (%)'); axes[1].legend(frameon=False)
save(fig,'varyu')
# ---- 7. SVM distance diagnostic l=150 ----
dd=pd.read_csv(T+'14_svm_distance_diagnostic.csv'); dd=dd[dd.labels==150]
fig,ax=plt.subplots(figsize=(7.6,4.4)); x=np.arange(4); w=.26
for o,(cname,col,lab) in enumerate([('svm_error','#4A1530','SVM at σ = m'),('nw_m_error','#D07A8C','NW m'),('h10_m_error',ORANGE,'H10 m')]):
    ax.bar(x+(o-1)*w,dd[cname]*100,w,color=col,label=lab)
ax.set_xticks(x); ax.set_xticklabels([(f"{a:g}–{b:g} m" if b!=np.inf else f"> {a:g} m")+f"\n{s*100:.0f}%" for a,b,s in zip(dd.distance_over_m_from,dd.distance_over_m_to.astype(float),dd.query_share)],fontsize=16)
ax.set_ylabel('error rate (%)'); ax.set_xlabel('distance to nearest anchor (share of queries), l = 150',color=MUTED); ax.legend(frameon=False); ax.grid(axis='y',color=GRID)
save(fig,'svm_distance')
print(dd)
