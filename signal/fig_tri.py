import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from front import *
from ambiguous_cracks import CN
def triangulation(P,rng=None):
    """maximal non-crossing family of visible pairs inside the hull; returns triangles inside the hull not crossed by the crack"""
    K=arc(P);n=len(P);h=[int(i) for i in ConvexHull(np.array(P)).vertices];cr=[tuple(sorted(e)) for e in K.E]
    ch=[tuple(sorted((a,b))) for a,b in zip(h,h[1:]+h[:1]) if tuple(sorted((a,b))) not in cr]
    vis=[]
    for u in range(len(K.S)):
        for v,l in K.A[u]: vis.append((l,*sorted((K.S[u][0],K.S[v][0]))))
    E=list(cr)+ch
    for l,a,b in sorted(set(vis)):
        if (a,b) in E: continue
        if all(cross(P[a],P[b],P[c],P[d]) is None for c,d in E): E.append((a,b))
    T=[t for t in combinations(range(n),3) if all(e in E for e in combinations(t,2)) and not any(intri(P[k],*[P[i] for i in t]) for k in range(n) if k not in t)]
    return K,h,ch,E,T
if __name__=='__main__':
    plt.rcParams.update({'font.size':10,'mathtext.fontset':'cm','font.family':'serif'})
    f,ax=plt.subplots(1,2,figsize=(9.2,4.5));out={}
    for a,P,nm in((ax[0],SP,'E'),(ax[1],CN,'N')):
        K,h,ch,E,T=triangulation(P);V=np.array(P);cr=[tuple(sorted(e)) for e in K.E]
        if nm=='E': a.plot([0,6,6,0,0],[0,0,6,6,0],color='.5',lw=1)
        for t in T: a.fill(*V[list(t)].T,color='#1f78b4',alpha=.10,lw=0)
        for e in E:
            if e in cr: continue
            a.plot(*V[list(e)].T,color='#d95f02' if e in ch else '#1f78b4',lw=1.6 if e in ch else .9,ls='--' if e in ch else '-')
        a.plot(*V.T,color='k',lw=2)
        off={'E':[(-.2,.02),(.22,-.12),(.2,.18),(-.24,.18),(-.26,-.1),(.02,-.24),(.25,.13),(-.22,.18)],'N':[(.22,0),(-.18,.17),(-.13,-.2),(.12,-.26),(.02,.2),(.18,-.12),(-.2,.03),(-.21,.02)]}[nm]
        for i,p in enumerate(V): a.text(p[0]+off[i][0],p[1]+off[i][1],'ABCDEFGH'[i],ha='center',va='center',fontsize=13)
        if nm=='N': a.set_xlim(1.0,6.1);a.set_ylim(1.5,4.7)
        a.set_aspect('equal');a.axis('off');print(nm,'chords',[''.join('ABCDEFGH'[i] for i in e) for e in ch],'triangles',[''.join('ABCDEFGH'[i] for i in t) for t in T])
        # least amplification: place vertices one at a time through triangles whose two others are placed
        eps={i:0. for i in h}
        gain={i:0. for i in h}
        for _ in range(9):
            for t in T:
                for w in t:
                    if w in h: continue
                    p,q=[i for i in t if i!=w]
                    if p in gain and q in gain:
                        u,v=V[p]-V[w],V[q]-V[w];co=abs(u@v)/np.hypot(*u)/np.hypot(*v);g=np.sqrt(2)/np.sqrt(1-co)*(1+max(gain[p],gain[q]))
                        if g<gain.get(w,1e9)-1e-12: gain[w]=g
        print({'ABCDEFGH'[i]:round(g,2) for i,g in gain.items()})
    f.tight_layout();f.savefig('triangulation.pdf');f.savefig('triangulation.png',dpi=110)
