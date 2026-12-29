"""Reconstruction from the whole diffracted signal.
signal(K): the set of ({P,P'},c,n): on some interval of x the arrival |x-P|+|x-P'|+c with n turns is present.
Each leg may carry one specular reflection on a face; reflected legs are clutter for the reconstruction."""
from solver import *
from itertools import combinations
from collections import defaultdict
R=9
def refl(p,a,b):
    a=np.array(a);u=np.array(b)-a;u=u/np.hypot(*u);w=np.array(p)-a;return tuple(a+2*(w@u)*u-w)
def cross(p,q,a,b):
    d1,d2=orient(p,q,a),orient(p,q,b)
    if d1*d2>=0 or orient(a,b,p)*orient(a,b,q)>=0: return None
    t=d1/(d1-d2);return (a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]))
class Sig:
    def __init__(s,K,bounce=True,N=2400):
        s.K=K;n=len(K.S);s.adj=[[(v,l) for v,l in K.A[u]] for u in range(n)];s.direct=[list(a) for a in s.adj]
        s.ports=defaultdict(set)              # cone point -> apparent positions seen from the boundary
        for i in range(N):
            x=bd((i+.5)*24/N)
            for u,_ in K.start(x): s.ports[u].add(tuple(np.round(K.V[K.S[u][0]],R)))
            if bounce:
                for (e0,e1) in K.E:
                    for i0 in range(len(K.V)):
                        if i0 in(e0,e1): continue
                        q=s.leg(x,i0,(e0,e1),None)
                        if q: s.ports[q[0]].add(tuple(np.round(q[1],R)))
        if bounce:
            for i0 in range(len(K.V)):
                for (e0,e1) in K.E:
                    if i0 in(e0,e1): continue
                    for j0 in range(len(K.V)):
                        if j0 in(e0,e1): continue
                        if j0<i0: continue
                        q=s.leg(K.V[i0],j0,(e0,e1),i0)
                        if q:
                            u=K.id[i0,K.sec(i0,q[2])];l=hypot(K.V[i0][0]-q[1][0],K.V[i0][1]-q[1][1])
                            s.adj[u].append((q[0],l))
                            if q[0]!=u: s.adj[q[0]].append((u,l))
    def leg(s,p,j,e,i):
        K=s.K;a,b=K.V[e[0]],K.V[e[1]];w=K.V[j]
        if orient(a,b,p)*orient(a,b,w)<=0: return None
        im=refl(w,a,b);h=cross(p,im,a,b)
        if h is None: return None
        # both parts free; the face itself is touched at h only
        for (c,d) in K.E:
            if (c,d)==tuple(e): continue
            A,B=K.V[c],K.V[d]
            if i not in(c,d) and cross(p,h,A,B): return None
            if j not in(c,d) and cross(h,w,A,B): return None
        return K.id[j,K.sec(j,h)],im,h
    def data(s,nmax,cmax):
        out=set()
        for u0 in s.ports:
            layer={(u0,0.)}
            for n in range(1,nmax+1):
                for u,c in layer:
                    for P in s.ports[u0]:
                        for Q in s.ports.get(u,()): out.add((min(P,Q),max(P,Q),c,n))
                if n<nmax: layer={(v,round(c+l,R)) for u,c in layer for v,l in s.adj[u] if c+l<=cmax}
        return out
if __name__=='__main__':
    import time
    from ambiguous_cracks import CN,flex,bars
    from checks import CR
    B,fr=bars(CN,3000);CN2=flex(CN,B,fr,-.2)
    for nm,P in(('C_N',CN),("C_N'",CN2),('C_E',SP),('C_R',CR)):
        t=time.time()
        for b in(False,True):
            S=Sig(arc(P),b);print(nm,'bounce',b,'ports',sum(map(len,S.ports.values())),'legs',sum(map(len,S.adj))//2,[len(S.data(n,9.)) for n in(1,3,4,5)],round(time.time()-t,1))
    a=Sig(arc(CN)).data(3,9.);b=Sig(arc(CN2)).data(3,9.)
    f=lambda D,n:{(p,q,round(c,6)) for p,q,c,m in D if m==n}
    for n in(1,2,3): print('turns',n,'common',len(f(a,n)&f(b,n)),'only one',len(f(a,n)^f(b,n)))
