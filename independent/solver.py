# Independent solver, written from the definitions in the paper only.
import numpy as np, heapq, itertools
from math import atan2,pi,hypot
TAU=2*pi
def orient(a,b,c): return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
class Crack:
    def __init__(s,V,E):
        s.V=[tuple(map(float,v)) for v in V]; s.E=[tuple(e) for e in E]
        s.nb={i:[] for i in range(len(V))}
        for a,b in s.E: s.nb[a].append(b); s.nb[b].append(a)
        s.dir={i:sorted(s.ang(i,s.V[j]) for j in s.nb[i]) for i in s.nb}
        s.S=[(i,k) for i in s.nb for k in range(len(s.nb[i]))]   # sector k = (dir[k],dir[k+1])
        s.id={t:n for n,t in enumerate(s.S)}
        n=len(s.S); s.A=[[] for _ in range(n)]
        for (i,j) in itertools.permutations(range(len(V)),2):
            if j in s.nb[i]:
                # along the segment: left side of i->j is the sector starting at dir i->j ; at j it is the sector ending at dir j->i
                d=hypot(s.V[i][0]-s.V[j][0],s.V[i][1]-s.V[j][1])
                ki=s.dir[i].index(s.ang(i,s.V[j])); kj=s.dir[j].index(s.ang(j,s.V[i])); mi,mj=len(s.dir[i]),len(s.dir[j])
                s.A[s.id[i,ki]].append((s.id[j,(kj-1)%mj],d)); s.A[s.id[i,(ki-1)%mi]].append((s.id[j,kj],d))
            elif s.free(s.V[i],s.V[j],{i,j}):
                d=hypot(s.V[i][0]-s.V[j][0],s.V[i][1]-s.V[j][1])
                s.A[s.id[i,s.sec(i,s.V[j])]].append((s.id[j,s.sec(j,s.V[i])],d))
    def ang(s,i,p): return atan2(p[1]-s.V[i][1],p[0]-s.V[i][0])%TAU
    def sec(s,i,p):
        a=s.ang(i,p); D=s.dir[i]; k=sum(d<a for d in D)-1
        return k%len(D)
    def opening(s,i,k):
        D=s.dir[i]; return TAU if len(D)==1 else (D[(k+1)%len(D)]-D[k])%TAU
    def free(s,p,q,skip=()):
        for a,b in s.E:
            if a in skip or b in skip: 
                continue
            A,B=s.V[a],s.V[b]
            if orient(p,q,A)*orient(p,q,B)<0 and orient(A,B,p)*orient(A,B,q)<0: return False
        return True
    def start(s,x):
        return [(s.id[i,s.sec(i,x)],hypot(x[0]-s.V[i][0],x[1]-s.V[i][1])) for i in s.nb if s.free(x,s.V[i],{i})]
    def solve(s,x):
        n=len(s.S); d=[np.inf]*n; m=[10**6]*n; pr=[None]*n; H=[]
        for u,w in s.start(x): d[u]=w;m[u]=0;heapq.heappush(H,(w,0,u))
        done=set()
        while H:
            w,k,u=heapq.heappop(H)
            if u in done: continue
            done.add(u)
            for v,l in s.A[u]:
                if v in done: continue
                if w+l<d[v]-1e-12 or (w+l<d[v]+1e-12 and k+1<m[v]): d[v]=w+l;m[v]=k+1;pr[v]=u;heapq.heappush(H,(w+l,k+1,v))
        return np.array(d),np.array(m),pr
    def first(s,x,y,X=None,Y=None):
        if s.free(x,y): return hypot(x[0]-y[0],x[1]-y[1]),0,None
        X=X or s.solve(x);Y=Y or s.solve(y); t=X[0]+Y[0]; u=int(np.argmin(t)); return t[u],X[1][u]+Y[1][u]+1,u
def bd(s,L=6.):
    s%=4*L; k=int(s//L); t=s-L*k
    return [(t,0.),(L,t),(L-t,L),(0.,L-t)][k]
arc=lambda P:Crack(P,[(i,i+1) for i in range(len(P)-1)])
SP=[(.4408,.2542),(5.4245,.9380),(5.5409,5.5498),(.8290,5.0437),(.4138,1.2576),(3.9068,1.5297),(4.4547,4.0183),(1.2051,4.1745)]
BL=[(1.1439,.7439),(4.8525,1.1029),(5.5205,4.0113),(1.2545,3.9372),(2.0062,1.8305),(3.9036,1.6986)]
