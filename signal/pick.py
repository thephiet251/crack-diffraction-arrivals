from recon import *
import warnings;warnings.filterwarnings('ignore')
def arrivals(P,E,x,y,nmax=4,tmax=16.):
    K=Crack(P,E);S=Sig(K,True,8)      # legs between cone points, one bounce
    def ports(p):
        o=[(u,l,'d') for u,l in K.start(p)]
        for e in K.E:
            for j in range(len(P)):
                if j in e: continue
                q=S.leg(p,j,e,None)
                if q: o.append((q[0],hypot(p[0]-q[1][0],p[1]-q[1][1]),'r'))
        return o
    nm='ABCD';out=[]
    layer=[(u,l,nm[K.S[u][0]]+('*' if f=='r' else '')) for u,l,f in ports(x)];end={}
    for u,l,f in ports(y): end.setdefault(u,[]).append((l,f))
    for n in range(1,nmax+1):
        for u,c,w in layer:
            for l,f in end.get(u,()):
                if c+l<=tmax: out.append((round(c+l,6),n,w+('*' if f=='r' else '')))
        layer=[(v,c+l,w+nm[K.S[v][0]]) for u,c,w in layer for v,l in S.adj[u] if c+l<=tmax]
    # specular
    for e in K.E:
        a,b=P[e[0]],P[e[1]]
        if orient(a,b,x)*orient(a,b,y)>0 and cross(x,refl(y,a,b),a,b): out.append((round(hypot(*(np.array(x)-refl(y,a,b))),6),0,'spec'))
    return sorted(set(out))
if __name__=='__main__':
    rng=np.random.default_rng(2);best=[]
    for _ in range(4000):
        a=rng.uniform(0,pi,2);L=rng.uniform(1.4,2.2,2)/2;c=np.array([[0,0],rng.uniform(-2,2,2)])
        P=[tuple(map(float,c[i]+s*L[i]*np.array([np.cos(a[i]),np.sin(a[i])]))) for i in(0,1) for s in(-1,1)];E=[(0,1),(2,3)]
        if cross(P[0],P[1],P[2],P[3]) or min(hypot(P[i][0]-P[j][0],P[i][1]-P[j][1]) for i in(0,1) for j in(2,3))<1.0: continue
        t=rng.uniform(0,TAU);x=(3*np.cos(t),3*np.sin(t))
        try: A=arrivals(P,E,x,x,3,14.)
        except Exception: continue
        # targets: return trajectories Q W Q with Q,W on different slits, W not seen directly from x
        K=Crack(P,E);seen={K.S[u][0] for u,_ in K.start(x)}
        ts=[r for r in A if r[1]==3 and len(r[2])==3 and r[2][0]==r[2][2] and ('AB'.find(r[2][0])>=0)!=('AB'.find(r[2][1])>=0) and 'ABCD'.index(r[2][1]) not in seen]
        for r in ts:
            g=min([abs(r[0]-q[0]) for q in A if abs(q[0]-r[0])>1e-5]+[9]);same=[q for q in A if abs(q[0]-r[0])<=1e-5 and q[2]!=r[2]]
            if not same: best.append((g,r,P,x,len(A)))
    best.sort(key=lambda b:-b[0])
    for b in best[:6]: print(b)
    g,r,P,x,_=best[0];print(arrivals(P,[(0,1),(2,3)],x,x,3,14.))
