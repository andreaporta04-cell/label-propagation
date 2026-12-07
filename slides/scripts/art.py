import numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from data import load
from style import CLS, PLUM, ORANGE, OUT
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
rng=np.random.default_rng(7)
d=load()
R2=['Area','AspectRation','ShapeFactor4','Solidity','roundness','Extent']
Z=np.log(d[R2].values); Z=(Z-Z.mean(0))/Z.std(0)
ok=(np.abs(Z)<=5).all(1); d=d[ok].reset_index(drop=True); Z=Z[ok]
P=PCA(2).fit(Z).transform(Z)
BEAN="M-1,0.05 C-1,-0.62 -0.42,-0.8 -0.05,-0.5 C0.18,-0.34 0.3,-0.36 0.48,-0.56 C0.8,-0.82 1.05,-0.45 1,0.05 C0.96,0.6 0.45,0.8 0,0.78 C-0.5,0.8 -1,0.6 -1,0.05 Z"
def bean(x,y,s,rot,fill,stroke,sw=2.2,op=1,extra=''):
    return f'<path d="{BEAN}" transform="translate({x:.1f},{y:.1f}) rotate({rot:.0f}) scale({s:.2f},{s*0.82:.2f})" fill="{fill}" stroke="{stroke}" stroke-width="{sw/s:.3f}" opacity="{op}" {extra}/>'
def layout(idx,W,H,pad=60):
    p=P[idx]; p=(p-p.min(0))/(p.max(0)-p.min(0))
    return np.c_[pad+p[:,0]*(W-2*pad), pad+(1-p[:,1])*(H-2*pad)]
def knn_edges(idx,k):
    nn=NearestNeighbors(n_neighbors=k+1).fit(Z[idx]); _,J=nn.kneighbors(Z[idx])
    E=set()
    for i,row in enumerate(J):
        for j in row[1:]: E.add(tuple(sorted((i,int(j)))))
    return sorted(E)
def spread(xy,mind=34,it=60):
    xy=xy.copy()
    for _ in range(it):
        D=xy[:,None]-xy[None]; r=np.sqrt((D**2).sum(-1))+np.eye(len(xy))*1e9
        f=np.clip(mind-r,0,None)/r; xy+=0.5*(D*f[...,None]).sum(1)
    return xy
def svg(W,H,body,bg=''): return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{bg}{body}</svg>'
def write(name,s): open(OUT+name+'.svg','w').write(s)

# ---------- title art: organic blob + real graph ----------
cls_take={'DERMASON':22,'SIRA':18,'SEKER':16,'HOROZ':14,'CALI':12,'BARBUNYA':12,'BOMBAY':8}
idx=np.concatenate([rng.choice(np.where(d.Class==c)[0],n,replace=False) for c,n in cls_take.items()])
W,H=1100,860
xy=spread(layout(idx,W,H,120),46)
E=knn_edges(idx,3)
th=np.linspace(0,2*np.pi,240,endpoint=False)
rad=1+0.16*np.sin(2*th+0.6)+0.09*np.cos(3*th+1.2)+0.05*np.sin(5*th)
def blob(sc,cx=W/2,cy=H/2,rx=500,ry=380):
    pts=[(cx+sc*rx*r*np.cos(t), cy+sc*ry*r*np.sin(t)) for r,t in zip(rad,th)]
    return 'M'+' L'.join(f'{x:.1f},{y:.1f}' for x,y in pts)+' Z'
g=['<defs><radialGradient id="bg" cx="45%" cy="40%" r="70%"><stop offset="0" stop-color="#FDE3D3"/><stop offset="0.7" stop-color="#F9CDB8"/><stop offset="1" stop-color="#F4B39C"/></radialGradient></defs>']
g.append(f'<path d="{blob(1.0)}" fill="url(#bg)" opacity="0.9"/>')
for s in np.linspace(0.35,1.0,26): g.append(f'<path d="{blob(s,W/2+40*(1-s),H/2-30*(1-s))}" fill="none" stroke="#E8622C" stroke-opacity="0.16" stroke-width="1.2"/>')
for i,j in E: g.append(f'<line x1="{xy[i,0]:.1f}" y1="{xy[i,1]:.1f}" x2="{xy[j,0]:.1f}" y2="{xy[j,1]:.1f}" stroke="#5B1538" stroke-opacity="0.55" stroke-width="2"/>')
anch=[int(np.where(d.Class.values[idx]==c)[0][0]) for c in ['SIRA','DERMASON','BOMBAY','HOROZ']]
for i,(x,y) in enumerate(xy):
    rot=rng.uniform(-40,40)
    if i in anch:
        c=d.Class.values[idx][i]; g.append(bean(x,y,19,rot,CLS[c],'white',2.5))
    else: g.append(bean(x,y,13,rot,'#FFFDF9','#5B1538',2.2))
write('art_title',svg(W,H,''.join(g)))

# ---------- conclusion art: a chain of beans (decorative) ----------
W3,H3=980,340
t=np.linspace(0,1,15)
cx=50+t*870; cy=255-150*t+45*np.sin(t*7)
pts=np.c_[cx,cy]
g=[]
for k in range(len(pts)-1):
    g.append(f'<line x1="{pts[k,0]:.0f}" y1="{pts[k,1]:.0f}" x2="{pts[k+1,0]:.0f}" y2="{pts[k+1,1]:.0f}" stroke="#F3C7B6" stroke-opacity=".7" stroke-width="2.5"/>')
side=[(2,-55),(5,50),(8,-50),(11,50),(13,-45)]
for k,dy in side:
    x,y=pts[k,0]+25,pts[k,1]+dy
    g.append(f'<line x1="{pts[k,0]:.0f}" y1="{pts[k,1]:.0f}" x2="{x:.0f}" y2="{y:.0f}" stroke="#F3C7B6" stroke-opacity=".6" stroke-width="2.5"/>')
    g.append(bean(x,y,15,rng.uniform(-30,30),'none','#F3C7B6',2.4))
for k,(x,y) in enumerate(pts):
    if k==0: g.append(bean(x,y,24,-10,'#F2A7A0','none'))
    elif k==len(pts)-1: g.append(bean(x,y,24,15,ORANGE,'none'))
    else: g.append(bean(x,y,16,rng.uniform(-30,30),'#3E1028','#F3C7B6',2.4))
write('art_chain',svg(W3,H3,''.join(g)))

# ---------- bean gallery: one common scale, class-mean major/minor axis length (pixels) ----------
gm=load().groupby('Class')[['MajorAxisLength','MinorAxisLength']].mean()
for c,(Mj,mn) in gm.iterrows():
    sx=Mj/2; sy=mn/2/0.79
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="-320 -200 640 400" width="640" height="400"><defs><radialGradient id="g" cx="35%" cy="30%" r="80%"><stop offset="0" stop-color="white" stop-opacity=".55"/><stop offset=".45" stop-color="white" stop-opacity="0"/><stop offset="1" stop-color="black" stop-opacity=".18"/></radialGradient></defs>
<ellipse cx="6" cy="{mn/2+14:.0f}" rx="{Mj/2*0.85:.0f}" ry="10" fill="#5B1538" opacity=".10"/>
<g transform="scale({sx:.2f},{sy:.2f})"><path d="{BEAN}" fill="{CLS[c]}"/><path d="{BEAN}" fill="url(#g)"/></g></svg>'''
    write('bean_'+c,s)
