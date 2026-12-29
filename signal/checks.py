from solver import *
CR=[(.32,.48),(5.05,1.47),(5.89,5.51),(.60,4.72),(.46,1.54),(3.59,1.77),(4.68,4.23),(1.62,4.74)]
def coll(P):
    b=9
    for t in itertools.combinations(P,3):
        a,c,d=sorted(np.linalg.norm(np.subtract(p,q)) for p,q in itertools.combinations(t,2))
        b=min(b,abs(orient(*t))/(a*c))
    return b
def chains(K,x):
    d,m,pr=K.solve(x);o=[]
    for u in range(len(K.S)):
        q=[];v=pr[u]
        while v is not None:q.append(v);v=pr[v]
        o.append(tuple(q))
    return d,m,o
def breaks(K,N=2400):
    # breakpoints of the chain vector, by bisection; corners included
    f=lambda s:tuple(chains(K,bd(s))[2]);g=(np.arange(N)+.5)*24/N;C=[f(s) for s in g];B=[0.,6.,12.,18.];seq=[C[0]]
    for i in range(N):
        a,b=g[i],g[(i+1)%N]+(24 if i==N-1 else 0);ca,cb=C[i],C[(i+1)%N]
        if ca!=cb:
            if i<N-1: seq.append(cb)
            for _ in range(45):
                c=(a+b)/2;cc=f(c%24)
                if cc==ca:a=c
                else:b=c
            B.append(a%24)
    return sorted(B),seq
def gaps(K):
    B,seq=breaks(K);out=[]
    for s in B:
        d=np.sort(K.solve(bd(s))[0]);out.append((np.diff(d).min(),s))
    return len(B),sorted(out)[:4],seq
if __name__=='__main__':
    for nm,P in (('CE',SP),('CR',CR)):
        K=arc(P);n,g,seq=gaps(K);print(nm,'sine',coll(P),'F',n,'smallest gaps',g)
        rng=np.random.default_rng(1)
        for eps in (1e-2,3e-3,1e-3):
            same=0
            for _ in range(20):
                a=rng.uniform(0,TAU,8);Q=[(p[0]+eps*np.cos(t),p[1]+eps*np.sin(t)) for p,t in zip(P,a)]
                same+=breaks(arc(Q),2400)[1]==seq
            print('  displacement',eps,'same chain sequence',same,'/20')
