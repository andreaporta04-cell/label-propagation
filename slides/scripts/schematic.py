"""Clean SCHEMATIC graphs for slides 2, 5, 7, 9 (two interleaved 'moons' = two classes).
Positions are hand-designed, not data. The harmonic panel (slide 5) is solved exactly on this toy graph."""
import numpy as np
from style import OUT
ORANGE='#E8622C'; PLUM='#5B1538'; NW='#D07A8C'
BEAN="M-1,0.05 C-1,-0.62 -0.42,-0.8 -0.05,-0.5 C0.18,-0.34 0.3,-0.36 0.48,-0.56 C0.8,-0.82 1.05,-0.45 1,0.05 C0.96,0.6 0.45,0.8 0,0.78 C-0.5,0.8 -1,0.6 -1,0.05 Z"
W,H=560,420
rng=np.random.default_rng(3)
n=11
tA=np.linspace(np.pi,0,n); tB=np.linspace(np.pi,0,n)
A=np.c_[215+140*np.cos(tA), 225-140*np.sin(tA)]          # upper moon (class 0)
B=np.c_[375+140*np.cos(tB), 215+140*np.sin(tB)]          # lower moon (class 1)
P=np.r_[A,B]+rng.normal(0,4,(2*n,2)); y=np.r_[np.zeros(n,int),np.ones(n,int)]
P=P-P.min(0)+32; W,H=[int(v) for v in P.max(0)+32]
N=len(P); D=np.linalg.norm(P[:,None]-P[None],axis=-1)
E=set()
for i in range(N):
    for j in np.argsort(D[i])[1:3]: E.add(tuple(sorted((i,int(j)))))
E=sorted(E)
assert all(y[i]==y[j] for i,j in E), 'cross-class edge'
rot=rng.uniform(-25,25,N)
COL=[ORANGE,PLUM]; TINT=['#F7BE9F','#C99AB2']   # faint fill = true class (hidden from the method)
def bean(i,fill,stroke,s=17,sw=2.6,op=1,extra=''):
    x,yy=P[i]; return f'<path d="{BEAN}" transform="translate({x:.1f},{yy:.1f}) rotate({rot[i]:.0f}) scale({s},{s*0.82:.1f})" fill="{fill}" stroke="{stroke}" stroke-width="{sw/s:.3f}" opacity="{op}" {extra}/>'
def line(i,j,col=PLUM,op=.7,w=3,extra=''):
    return f'<line x1="{P[i,0]:.1f}" y1="{P[i,1]:.1f}" x2="{P[j,0]:.1f}" y2="{P[j,1]:.1f}" stroke="{col}" stroke-opacity="{op}" stroke-width="{w}" stroke-linecap="round" {extra}/>'
def svg(body): return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{body}</svg>'
def write(name,body): open(OUT+name+'.svg','w').write(svg(body))
def nodes(anch, hide=None, q=None, fills=None):
    out=[]
    for i in range(N):
        if i==hide: out.append(bean(i,TINT[y[i]],COL[y[i]],20,3.2,extra='stroke-dasharray="0.22 0.16"'))
        elif i in anch: out.append(bean(i,COL[y[i]],'white',21,3))
        elif i==q: out.append(bean(i,TINT[y[i]],ORANGE,21,4.5))
        elif fills is not None: out.append(bean(i,fills[i][0],PLUM,17,2,op=fills[i][1]))
        else: out.append(bean(i,TINT[y[i]],PLUM,17))
    return ''.join(out)
edges=lambda op=.7: ''.join(line(i,j,op=op) for i,j in E)

# slide 2: kNN picks the Euclidean-nearest anchor (wrong moon); the graph follows the moon
a0,a1=0,2*n-1; q=n-1                      # anchors: left end of A, right end of B; query: right end of A
assert D[q,a1]<D[q,a0]
write('q_knn', line(q,a1,ORANGE,.9,3.5,'stroke-dasharray="9 8"')+line(q,a0,ORANGE,.35,2.5,'stroke-dasharray="4 8"')+nodes([a0,a1],q=q))
path=list(range(q,-1,-1))
pl=' '.join(f'{P[i,0]:.1f},{P[i,1]:.1f}' for i in path)
write('q_graph', edges(.35)+f'<polyline points="{pl}" fill="none" stroke="{ORANGE}" stroke-width="9" stroke-opacity=".55" stroke-linecap="round" stroke-linejoin="round"/>'+nodes([a0,a1],q=q))

# slide 5 strip + harmonic solution on this toy graph
write('toy_points', nodes([]))  # tinted by true class
write('toy_edges', edges()+nodes([]))
anch=[a0,a1]
write('toy_labels', edges(.45)+nodes(anch))
Wm=np.zeros((N,N)); m=np.median([D[i,j] for i,j in E])
for i,j in E: Wm[i,j]=Wm[j,i]=np.exp(-D[i,j]**2/m**2)
L=np.diag(Wm.sum(1))-Wm; U=[i for i in range(N) if i not in anch]
Y=np.zeros((N,2)); Y[a0,0]=1; Y[a1,1]=1
F=Y.copy(); F[U]=np.linalg.solve(L[np.ix_(U,U)],Wm[np.ix_(U,anch)]@Y[anch])
fills=[(COL[int(F[i].argmax())],0.45+0.55*F[i].max()) for i in range(N)]
write('toy_prop', edges(.45)+nodes(anch,fills=fills))
print('toy harmonic accuracy on U:',(F[U].argmax(1)==y[U]).mean())

# slide 7: LOO, hide one anchor label (node kept)
anch4=[0,8,13,21]; hid=8
write('toy_loo', edges(.45)+nodes(anch4,hide=hid)+f'<circle cx="{P[hid,0]:.1f}" cy="{P[hid,1]:.1f}" r="34" fill="none" stroke="{ORANGE}" stroke-width="3" stroke-dasharray="7 6"/>')

# slide 9: alpha = 0 (each query averages the anchors directly) vs alpha = 1 (U-U edges on)
anch_a=[0,6,15,21]
def anchor_links():
    out=[]
    for i in range(N):
        if i in anch_a: continue
        w=np.array([np.exp(-D[i,a]**2/150**2) for a in anch_a]); w/=w.sum()
        out+= [line(i,a,NW,0.10+0.6*wi,1+2.5*wi) for a,wi in zip(anch_a,w)]
    return ''.join(out)
uu=[(i,j) for i,j in E if i not in anch_a and j not in anch_a]
write('toy_alpha0', anchor_links()+''.join(line(i,j,PLUM,.25,2,'stroke-dasharray="4 7"') for i,j in uu)+nodes(anch_a))
write('toy_alpha1', anchor_links()+''.join(line(i,j,PLUM,.85,3.2) for i,j in uu)+nodes(anch_a))
print('ok')
