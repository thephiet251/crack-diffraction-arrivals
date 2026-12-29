"""Advancing-front reconstruction from the diffracted signal.
An access (z,P,c,n): the point z is reached from the boundary point through P by a chain of length c with n turns, z included."""
from recon import *
from collections import Counter
from scipy.spatial import ConvexHull
import time
class Index:
    def __init__(s,D):
        t=defaultdict(list)
        for p,q,c,n in D: t[p,q,n].append(c)
        s.t={k:np.sort(np.array(v)) for k,v in t.items()};s.P=sorted({p for p,q,n in s.t if p==q and n==1 and s.t[p,q,n][0]<1e-7});s.S={}
    def has(s,p,q,n,c,tol=3e-7):
        a=s.t.get((min(p,q),max(p,q),n))
        if a is None: return False
        i=np.searchsorted(a,c);return bool((i<len(a) and a[i]-c<tol) or (i and c-a[i-1]<tol))
    def star(s,acc):
        z,P,c,n=acc;k=(P,round(c,7),n)
        if k not in s.S:
            a=s.t.get((P,P,2*n+1),np.zeros(0));b=(a-2*c)/2
            s.S[k]=[float(x) for x in b if x>1e-6 and s.has(P,P,2*n+3,2*c+4*x)]
        return s.S[k]
def intri(z,a,b,c):
    s=[orient(a,b,z),orient(b,c,z),orient(c,a,z)];return min(s)>1e-7 or max(s)<-1e-7
def reach(D,maxturn,hull,tries=3,log=None):
    I=Index(D);ins=lambda z:0<z[0]<6 and 0<z[1]<6;pts=[];st=Counter()
    def find(z,tol=3e-5):
        for i,p in enumerate(pts):
            if hypot(p[0]-z[0],p[1]-z[1])<tol: return i
        return None
    base=[(P,P,0.,1) for P in hull];pts+=list(hull);tri=set();seen=Counter();heap=[];tk=itertools.count()
    def edge(a,b,Z,sg): heapq.heappush(heap,(1,a[3]+b[3],a[2]+b[2],next(tk),'e',a,b,Z,sg))
    H=list(range(len(hull)));cen=np.mean(np.array(hull),0)
    for i,j in zip(H,H[1:]+H[:1]): edge(base[i],base[j],None,np.sign(orient(hull[i],hull[j],cen)))
    def grade(a,b,Z,z,zm,rs):          # 0 certain, 2 undecided, None rejected
        if find(z) is not None: return 0
        if zm is not None and find(zm) is not None: return None
        if any(intri(p,a[0],b[0],z) for p in pts): return None
        if Z is not None and cross(a[0],b[0],Z,z) is not None:
            d=hypot(Z[0]-z[0],Z[1]-z[1]);r,s=rs
            ok=any(any(abs(d-x)<3e-6 for x in I.star(u)) for u in((z,a[1],a[2]+r,a[3]+1),(z,b[1],b[2]+s,b[3]+1)) if 2*u[3]+3<=maxturn)
            can=any(2*u<=maxturn-3 for u in(a[3]+1,b[3]+1))
            return (0 if ok else None) if can else 2
        return 0 if Z is None else 2
    while heap:
        g,_,_,_,kind,a,b,Z,*rest=heapq.heappop(heap)
        if kind=='e':
            sg=rest[0];ka,kb=find(a[0]),find(b[0]);key=(ka,kb,sg) if ka<kb else (kb,ka,-sg)
            if seen[key]>=tries: continue
            if 2*max(a[3],b[3])+3>maxturn or a[3]+b[3]+1>maxturn: st['turn limit']+=1;continue
            seen[key]+=1;p,q=np.array(a[0]),np.array(b[0]);L=np.hypot(*(q-p));e=(q-p)/L;nn=np.array([-e[1],e[0]])
            for r in I.star(a):
                for s in I.star(b):
                    if abs(r-s)>=L-1e-9 or r+s<=L+1e-9 or not I.has(a[1],b[1],a[3]+b[3]+1,a[2]+r+s+b[2]): continue
                    t=(r*r-s*s+L*L)/(2*L);h=np.sqrt(max(r*r-t*t,0));z=tuple(map(float,p+t*e+sg*h*nn));zm=tuple(map(float,p+t*e-sg*h*nn)) if Z is not None else None
                    if ins(z):
                        gr=grade(a,b,Z,z,zm,(r,s))
                        if gr is not None: heapq.heappush(heap,(gr,a[3]+b[3],a[2]+b[2]+r+s,next(tk),'v',a,b,Z,z,zm,(r,s)))
        else:
            z,zm,(r,s)=rest;gr=grade(a,b,Z,z,zm,(r,s))
            if gr is None: continue
            k=find(z)
            if k is None:
                pts.append(z);k=len(pts)-1;st['undecided' if g else 'certain']+=1
                if log is not None: log.append((k,g,a[3],b[3]))
                if len(pts)>60: st['overflow']=1;break
            z=pts[k];tri.add(tuple(sorted((find(a[0]),find(b[0]),k))))
            ua=(z,a[1],a[2]+r,a[3]+1);ub=(z,b[1],b[2]+s,b[3]+1);sd=lambda p,q,w:np.sign(orient(p,q,w))
            edge(a,ua,b[0],-sd(a[0],z,b[0]));edge(b,ub,a[0],-sd(b[0],z,a[0]))
    return pts,tri,I,dict(st)
def hull_of(P):
    h=ConvexHull(np.array(P)).vertices;return [tuple(np.round(P[i],R)) for i in h]
def same(D1,D2,nmax,tol=1e-4):
    from scipy.spatial import cKDTree
    for n in range(1,nmax+1):
        a=np.array([(*p,*q,c) for p,q,c,m in D1 if m==n]);b=np.array([(*p,*q,c) for p,q,c,m in D2 if m==n])
        if len(a)==0 or len(b)==0:
            if len(a)!=len(b): return False
            continue
        if cKDTree(a).query(b,p=np.inf)[0].max()>tol or cKDTree(b).query(a,p=np.inf)[0].max()>tol: return False
    return True
def finish(D,pts,tri,I,nh,bounce=False,cmax=40.,ncmp=3,limit=200000,full=(9,40.),prune=True):
    """all simple arcs through the points, along sides of the triangles, whose signal is the measured one up to ncmp turns"""
    G=[set() for _ in pts]
    for t in tri:
        for a,b in combinations(t,2): G[a].add(b);G[b].add(a)
    for a,b in combinations(range(nh),2):
        if I.has(pts[a],pts[b],2,hypot(pts[a][0]-pts[b][0],pts[a][1]-pts[b][1])): G[a].add(b);G[b].add(a)
    TE=[(a,b) for a in range(len(pts)) for b in G[a] if a<b];cr={}
    def bars_crossed(u,v):
        k=(min(u,v),max(u,v))
        if k not in cr: cr[k]=[e for e in TE if x(u,v,*e)]
        return cr[k]
    DD={t for t in D if t[3]<=ncmp and t[2]<=cmax};X={};out=[];cnt=[0,0]
    def x(a,b,c,d):
        k=(a,b,c,d)
        if k not in X: X[k]=cross(pts[a],pts[b],pts[c],pts[d]) is not None
        return X[k]
    def dfs(path,left):
        cnt[0]+=1
        if cnt[0]>limit: return
        if not left and path[0]<path[-1] and len(path)>2:
            cnt[1]+=1;K=arc([pts[i] for i in path])
            if same(Sig(K,bounce,480).data(1,cmax),DD,1):
                S=Sig(K,bounce,2400)
                if same(S.data(ncmp,cmax),DD,ncmp) and same(S.data(full[0],full[1]),D,full[0]): out.append([pts[i] for i in path])
        for j in G[path[-1]]:
            if j in path or any(x(path[-1],j,path[k],path[k+1]) for k in range(len(path)-2)): continue
            q=path+[j];S_=set(q)|set(range(nh))
            if prune and any(a in S_ and b in S_ for u,v in zip(q,q[1:]) for a,b in bars_crossed(u,v)): continue
            dfs(q,left-{j})
    for i in range(len(pts)): dfs([i],set(range(nh))-{i})
    return out,cnt
def run(P,bounce,mt,cmax,ncmp=3):
    t=time.time();D=Sig(arc(P),bounce).data(mt,cmax);t1=time.time();h=hull_of(P);pts,tri,I,st=reach(D,mt,h);t2=time.time()
    f,cnt=finish(D,pts,tri,I,len(h),bounce,min(cmax,16.),ncmp,full=(mt,cmax))
    if not f: f,cnt=finish(D,pts,tri,I,len(h),bounce,min(cmax,16.),ncmp,full=(mt,cmax),prune=False)
    ok=[len(q)==len(P) and min(np.abs(np.array(q)-np.array(P)).max(),np.abs(np.array(q[::-1])-np.array(P)).max())<1e-3 for q in f]
    hit=sum(any(hypot(z[0]-p[0],z[1]-p[1])<1e-4 for z in pts) for p in P)
    return dict(turns=mt,arrivals=len(D),true=hit,of=len(P),spurious=len(pts)-hit,triangles=len(tri),state=st,arcs=cnt,cracks=len(f),correct=sum(ok),sec=[round(t1-t,1),round(t2-t1,1),round(time.time()-t2,1)])
def solve_all(P,bounce=False,seq=(5,7,9,11),cmax=40.):
    for mt in seq:
        r=run(P,bounce,mt,cmax)
        if r['cracks']: return r
    return r
if __name__=='__main__':
    import sys
    from ambiguous_cracks import CN;from checks import CR
    for nm,P in(('C_N',CN),('C_E',SP),('C_R',CR)): print(nm,solve_all(P),flush=True)
