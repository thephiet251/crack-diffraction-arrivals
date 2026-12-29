# Separation assumption on random simple arcs: exact coincidences at chain changes
from solver import *
rng=np.random.default_rng(5)
def simple(P):
    n=len(P);S=[(P[i],P[i+1]) for i in range(n-1)]
    X=lambda a,b,c,d:orient(a,b,c)*orient(a,b,d)<0 and orient(c,d,a)*orient(c,d,b)<0
    return not any(X(*S[i],*S[j]) for i in range(n-1) for j in range(i+2,n-1))
def ch(K,s):
    d,m,pr=K.solve(bd(s));o=[]
    for u in range(len(K.S)):
        q=[u]
        while pr[q[-1]] is not None:q.append(pr[q[-1]])
        o.append(tuple(q))
    return d,o
tot=0;endc=0;bad=[];N=2400;gaps=[];npt=0;tips=0
while tot<150:
    n=rng.integers(3,9);P=[tuple(p) for p in rng.uniform(.4,5.6,(n,2))]
    if not simple(P): continue
    tot+=1;K=arc(P);S=(np.arange(N)+.5)*24/N;C=[ch(K,s)[1] for s in S]
    F=[0,6,12,18]
    for i in range(N):
        for u in range(len(K.S)):
            if C[i][u]!=C[(i+1)%N][u]:
                lo,hi=S[i],S[i]+24/N
                for _ in range(46):
                    q=(lo+hi)/2
                    if ch(K,q)[1][u]==C[i][u]:lo=q
                    else:hi=q
                if not any(abs(lo-f)<1e-8 for f in F):F.append(lo)
    npt+=len(F)
    for f in F:
        d=ch(K,f-1e-6)[0];d2=ch(K,f+1e-6)[0]
        for a,b in itertools.combinations(range(len(d)),2):
            g=max(abs(d[a]-d[b]),abs(d2[a]-d2[b]))
            if g<1e-5:
                va,vb=K.S[a][0],K.S[b][0]; x=bd(f)
                R=[t for t in(0,n-1) if va==vb and va in K.nb[t]]
                e=any(abs(np.hypot(x[0]-P[va][0],x[1]-P[va][1])-d[a])<1e-5 and abs(np.hypot(x[0]-P[t][0],x[1]-P[t][1])+np.hypot(P[t][0]-P[va][0],P[t][1]-P[va][1])-d[a])<1e-5 for t in R)
                if e: endc+=1
                else: bad.append((P,f,K.S[a],K.S[b],g))
            else: gaps.append(g)
print('cracks',tot,'points of F',npt,'end coincidences',endc,'other coincidences',len(bad));print(bad[:3]);print('least other gaps',sorted(gaps)[:6])
