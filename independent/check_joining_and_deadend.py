# (1) the joining rule of Lemma 4.2 at every meeting of two branches, (2) Lemma 3.1 on random arcs
from solver import *
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from collections import Counter
rng=np.random.default_rng(11)
def simple(P):
    n=len(P);S=[(P[i],P[i+1]) for i in range(n-1)]
    X=lambda a,b,c,d:orient(a,b,c)*orient(a,b,d)<0 and orient(c,d,a)*orient(c,d,b)<0
    return not any(X(*S[i],*S[j]) for i in range(n-1) for j in range(i+2,n-1))
def info(K,s):
    d,m,pr=K.solve(bd(s));fp=[]
    for u in range(len(K.S)):
        q=u
        while pr[q] is not None:q=pr[q]
        fp.append(K.S[q][0])
    return d,m,fp
def slope(K,s,i):
    k=int((s%24)//6);t=np.array([(1,0),(0,1),(-1,0),(0,-1)][k],float);x=np.array(bd(s));w=x-np.array(K.V[i]);return t@w/np.linalg.norm(w)
c=Counter();mins=9;N=2400
for t in range(60):
    while True:
        n=rng.integers(3,9);P=[tuple(p) for p in rng.uniform(.4,5.6,(n,2))]
        if simple(P): break
    K=arc(P);S=(np.arange(N)+.5)*24/N;D=np.array([K.solve(bd(s))[0] for s in S]);k=len(K.S)
    for a,b in itertools.combinations(range(k),2):
        f=D[:,a]-D[:,b]
        for i in np.where(f*np.roll(f,-1)<0)[0]:
            lo,hi=S[i],S[i]+24/N;fl=f[i]
            for _ in range(46):
                q=(lo+hi)/2;d=K.solve(bd(q))[0]
                if (d[a]-d[b])*fl>0:lo=q
                else:hi=q
            e=1e-6;L=info(K,lo-e);R=info(K,lo+e)
            if abs(L[0][a]-L[0][b])>1e-4: c['jump']+=1;continue
            sl=abs(slope(K,lo-e,L[2][a])-slope(K,lo-e,L[2][b]));sr=abs(slope(K,lo+e,R[2][a])-slope(K,lo+e,R[2][b]))
            same=(L[1][a]==R[1][a] and L[1][b]==R[1][b]);exch=(L[1][a]==R[1][b] and L[1][b]==R[1][a] and {L[1][a],L[1][b]}=={0,1})
            tip=K.S[a][0]==K.S[b][0] and any(z in K.nb[K.S[a][0]] for z in(0,n-1)) and max(sl,sr)<1e-4
            if tip: c['end coincidence, labels exchanged' if exch else 'end BAD']+=1
            else:
                c['crossing, labels kept' if same else 'crossing BAD']+=1;mins=min(mins,sl,sr)
print(dict(c),'least slope difference at a crossing',mins)
# --- Lemma 3.1
c=Counter();M=300;g=(np.arange(M)+.5)*6/M;GX,GY=np.meshgrid(g,g);G=np.c_[GX.ravel(),GY.ravel()]
def inh(h,X,e): return (X@h.equations[:,:2].T+h.equations[:,2]<-e).all(1)
for t in range(400):
    n=rng.integers(3,8);P=[tuple(p) for p in rng.uniform(.5,5.5,(n,2))]
    if not simple(P): continue
    h=ConvexHull(P);V=np.array(P);hv=list(h.vertices);E={frozenset((i,i+1)) for i in range(n-1)}
    ch=[(hv[i],hv[(i+1)%len(hv)]) for i in range(len(hv)) if frozenset((hv[i],hv[(i+1)%len(hv)])) not in E]
    I=inh(h,G,1e-9)
    for i in range(n-1):       # thicken the segments
        a,b=V[i],V[i+1];w=b-a;s=np.clip(((G-a)@w)/(w@w),0,1);I&=np.linalg.norm(G-a-s[:,None]*w,axis=1)>.024
    lab,_=label(I.reshape(M,M));touch={}
    for z,(i,j) in enumerate(ch):
        q=V[i]+np.linspace(.03,.97,400)[:,None]*(V[j]-V[i]);cen=V[hv].mean(0);
        nrm=np.array([-(V[j]-V[i])[1],(V[j]-V[i])[0]]);nrm/=np.linalg.norm(nrm)
        if nrm@(cen-V[i])<0:nrm=-nrm
        q=q+.03*nrm;ix=np.clip((q/6*M).astype(int),0,M-1)
        for l in set(lab[ix[:,1],ix[:,0]])-{0}: touch.setdefault(l,set()).add(z)
    ok=all(len(v)<=1 for v in touch.values())
    K=arc(P);xs=[bd(s) for s in rng.uniform(0,24,14)];So=[K.solve(x) for x in xs];ent=False
    for i,j in itertools.combinations(range(14),2):
        L,m,u=K.first(xs[i],xs[j],So[i],So[j]);path=[np.array(xs[i])]
        if u is not None:
            q=[];w=u
            while w is not None:q.append(w);w=So[i][2][w]
            q=q[::-1];w=So[j][2][u]
            while w is not None:q.append(w);w=So[j][2][w]
            path+=[V[K.S[w][0]] for w in q]
        path.append(np.array(xs[j]))
        for a,b in zip(path,path[1:]):
            T=a+np.linspace(0,1,60)[:,None]*(b-a);ent|=bool(inh(h,T,1e-3).any())
    c['pocket holds' if ok else 'pocket fails','enters interior' if ent else 'stays outside']+=1
print(dict(c))
