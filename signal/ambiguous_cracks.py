"""Bars (last legs of the minimizers), rank of J, and deformations that keep the graded data.
  python3 ambiguous_cracks.py              the arc C_N of the paper and its deformation
  python3 ambiguous_cracks.py SEED SECONDS random simple arcs: how often J has rank < 2 nu"""
from rigidity import *
import sys,time
CN=[(5.62,2.72),(1.49,4.21),(2.3,1.98),(4.39,3.03),(2.59,3.24),(2.8,2.9),(2.18,3.2),(2.61,2.28)]
def data(P,N):
    K=arc(P);o=[K.solve(bd((i+.5)*24/N)) for i in range(N)]
    return np.array([a[0] for a in o]),np.array([a[1] for a in o]),[a[2] for a in o],[s[0] for s in K.S]
def bars(P,N):
    d,m,pr,vt=data(P,N);pin={vt[u] for u in range(len(vt)) if m[:,u].min()==0}
    e={tuple(sorted((vt[u],vt[p[u]]))) for p in pr for u in range(len(vt)) if p[u] is not None and vt[u]!=vt[p[u]]}
    return sorted(b for b in e if not(b[0] in pin and b[1] in pin)),[i for i in range(len(P)) if i not in pin]
def jac(V,B,fr):
    J=np.zeros((len(B),2*len(fr)));ix={v:i for i,v in enumerate(fr)}
    for k,(a,b) in enumerate(B):
        e=(V[a]-V[b])/np.linalg.norm(V[a]-V[b])
        if a in ix:J[k,2*ix[a]:2*ix[a]+2]=e
        if b in ix:J[k,2*ix[b]:2*ix[b]+2]=-e
    return J
def rank(P,N):
    B,fr=bars(P,N)
    return len(fr),int((np.linalg.svd(jac(np.array(P),B,fr),compute_uv=False)>1e-9).sum()) if fr and B else 0
def flex(P,B,fr,t):
    V=np.array(P,float);L=np.array([np.linalg.norm(V[a]-V[b]) for a,b in B]);n=max(1,int(np.ceil(abs(t)/.005)));w0=None
    for _ in range(n):
        w=np.linalg.svd(jac(V,B,fr))[2][-1]
        if w@(w0 if w0 is not None else np.sign(w[np.argmax(abs(w))])*w)<0:w=-w
        w0=w;V[fr]+=(t/n*w).reshape(-1,2)
        for _ in range(6):
            g=np.array([np.linalg.norm(V[a]-V[b]) for a,b in B])-L;V[fr]-=(np.linalg.pinv(jac(V,B,fr))@g).reshape(-1,2)
    return [tuple(map(float,p)) for p in V]
def draw(rng):
    if rng.random()<.3:
        n=rng.integers(7,19);a=rng.uniform(0,TAU);r=rng.uniform(2.4,2.75);P=[];c=rng.uniform(2.9,3.1,2);s=rng.choice([-1,1]);sh=rng.uniform(.03,.12)
        for i in range(n):
            P.append((c[0]+r*np.cos(a),c[1]+r*np.sin(a)));a+=s*rng.uniform(.7,2.1);r=max(r*(1-rng.uniform(.4,1.6)*sh*1.6),.1)
        return P
    n=rng.integers(7,13);P=[tuple(rng.uniform(.3,5.7,2))]
    while len(P)<n:
        for _ in range(60):
            q=tuple(rng.uniform(.3,5.7,2)) if rng.random()<.6 else tuple(np.array(P[-1])+rng.normal(0,1.3,2))
            if simple(P+[q]):P.append(q);break
        else:return None
    return P
if __name__=='__main__':
    if len(sys.argv)<3:
        B,fr=bars(CN,6000);V=np.array(CN);print('bars',['ABCDEFGH'[a]+'ABCDEFGH'[b] for a,b in B]);print('singular values',np.linalg.svd(jac(V,B,fr),compute_uv=False).round(3))
        d0,m0,_,_=data(CN,4800);print('depths',m0.min(0))
        for t in(-.2,-.1,.05,.08):
            Q=flex(CN,B,fr,t);d,m,_,_=data(Q,4800);print(t,'E,F,G,H ->',np.round(Q[4:],4).tolist(),'max |difference| of times',abs(d-d0).max(),'different orders',int((m!=m0).sum()))
    else:
        rng=np.random.default_rng(int(sys.argv[1]));t0=time.time();C=Counter()
        while time.time()-t0<float(sys.argv[2]):
            P=draw(rng)
            if P is None or not simple(P): continue
            nu,r=rank(P,240)               # full rank on a coarse grid is full rank; otherwise refine
            if nu and r<2*nu: nu,r=rank(P,6000)
            C[nu,2*nu-r]+=1
        print(sorted((int(a),int(b),c) for (a,b),c in C.items()))
