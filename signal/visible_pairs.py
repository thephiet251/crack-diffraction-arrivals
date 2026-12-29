"""Closed diffractive trajectories x -> cone points -> x (no reflection, or one specular reflection per leg)."""
from solver import *
import re
def visible_pairs(K):
    e={}
    for u in range(len(K.S)):
        for v,l in K.A[u]:
            a,b=K.S[u][0],K.S[v][0];e[tuple(sorted((a,b)))]=l
    return e
def pinned(K,N=2400):
    s=set()
    for i in range(N):
        for u,_ in K.start(bd((i+.5)*24/N)): s.add(K.S[u][0])
    return s
def rankfull(P,E=None,N=2400):
    K=Crack(P,E) if E else arc(P);V=np.array(P);pin=pinned(K,N);fr=[i for i in range(len(P)) if i not in pin];ix={v:i for i,v in enumerate(fr)};J=[]
    for (a,b) in visible_pairs(K):
        if a in pin and b in pin: continue
        r=np.zeros(2*len(fr));e=(V[a]-V[b])/np.linalg.norm(V[a]-V[b])
        if a in ix:r[2*ix[a]:2*ix[a]+2]=e
        if b in ix:r[2*ix[b]:2*ix[b]+2]=-e
        J.append(r)
    sv=np.linalg.svd(np.array(J),compute_uv=False) if fr else np.array([1.])
    return len(fr),int((sv>1e-9).sum()),len(J),sv[-1]
if __name__=='__main__':
    from ambiguous_cracks import CN,bars,flex
    B,fr=bars(CN,6000);Q=flex(CN,B,fr,-.2)
    for P in(CN,Q):
        K=arc(P);e=visible_pairs(K);print('pinned',sorted(pinned(K)),'rank',rankfull(P));print({'ABCDEFGH'[a]+'ABCDEFGH'[b]:round(l,4) for (a,b),l in sorted(e.items())})
    import ast
    n=bad=0
    for l in open('ambiguous_arcs.txt'):
        nu,r,_,sv=rankfull(ast.literal_eval(l));n+=1;bad+=r<2*nu
    print('arcs with deficient J',n,'deficient with all visible pairs',bad)
