from solver import *
import subprocess,sys,os
from collections import Counter
from scipy.spatial import cKDTree
def simple(P):
    n=len(P);S=[(P[i],P[i+1]) for i in range(n-1)]
    X=lambda a,b,c,d:orient(a,b,c)*orient(a,b,d)<0 and orient(c,d,a)*orient(c,d,b)<0
    return all(0<c<6 for p in P for c in p) and not any(X(*S[i],*S[j]) for i in range(n-1) for j in range(i+2,n-1))
def analyse(P,tag,numax=2,N=2400,run=True):
    K=arc(P);V=np.array(P);n=len(K.S);D=[];M=[];G=[]
    for s in (np.arange(N)+.5)*24/N:
        d,m,pr=K.solve(bd(s));D.append(d);M.append(m);g=[]
        for u in range(n):
            q=[u]
            while pr[q[-1]] is not None:q.append(pr[q[-1]])
            g.append(tuple(q))
        G.append(g)
    FP=np.array([[q[-1] for q in g] for g in G]);D=np.array(D);M=np.array(M);vt=[s[0] for s in K.S]
    R={};seen=set()
    ed=lambda q:Counter(tuple(sorted((vt[a],vt[b]))) for a,b in zip(q,q[1:]))
    for a in range(n):
        for b in range(n):
            if a==b: continue
            f=D[:,a]-D[:,b];ok=(M[:,a]==M[:,b]+1)&(FP[:,a]==FP[:,b])
            for i in np.where(ok)[0]:
                if f[i]>0:
                    x,y=ed(G[i][a]),ed(G[i][b]);q=tuple(sorted((e,x[e]-y[e]) for e in set(x)|set(y) if x[e]!=y[e]))
                    if (a,b,q) not in seen: seen.add((a,b,q));R[a,b,float(f[i])]=q
    dep=M.min(0);pin=[u for u in range(n) if dep[u]==0];fr=[u for u in range(n) if dep[u]>0]
    Pk=sorted({vt[u] for u in pin});nu=len(P)-len(Pk);P6=V[Pk]
    typ=(tuple(dep),frozenset((a,b,q) for (a,b,c),q in R.items()))
    for (a,b,c),q in R.items(): assert abs(sum(k*np.linalg.norm(V[e[0]]-V[e[1]]) for e,k in q)-c)<1e-7
    T=lambda r:abs(r[2]-np.linalg.norm(V[vt[r[0]]]-V[vt[r[1]]]))<1e-7
    m2=[r for r in R if not(dep[r[0]]==0 and dep[r[1]]==0)];req=sum(map(T,m2))
    out=dict(nu=nu,rec=len(R),true=sum(map(T,R)),free=len(fr),req=req,m2=len(m2),typ=typ)
    if nu==0 or nu>numax or not run: return out
    mult=Counter(round(r[2],6) for r in m2);lens=sorted(mult);dd=[np.linalg.norm(a-b) for a,b in itertools.combinations(P6,2)]
    pp=sum(k for l,k in mult.items() if min(abs(l-x) for x in dd)<1e-5)
    pt=[];C=[(k,l) for k in range(len(P6)) for l in sorted({round(r[2],8) for r in m2})]
    for (i,r),(j,s) in itertools.combinations(C,2):
        if i==j: continue
        d=np.linalg.norm(P6[i]-P6[j])
        if d>r+s or d<abs(r-s): continue
        a=(r*r-s*s+d*d)/2/d;h=np.sqrt(max(r*r-a*a,0));e=(P6[j]-P6[i])/d;o=P6[i]+a*e;w=np.array([-e[1],e[0]])
        for g in(1,-1):
            z=o+g*h*w
            if 0<z[0]<6 and 0<z[1]<6: pt.append(z)
    pt=np.array(pt).reshape(-1,2);keep=np.ones(len(pt),bool)
    for i,j in cKDTree(pt).query_pairs(1e-7):keep[max(i,j)]=False
    pt=pt[keep];fn='/tmp/e_%d_%s.txt'%(os.getpid(),tag)
    with open(fn,'w') as f:
        f.write('%d %d %d %d %d %d\n'%(len(pt),len(m2),len(P6),len(fr),nu,req))
        for p in P6:f.write('%.12f %.12f\n'%tuple(p))
        for a,b,c in m2:
            if a in pin:a,b=b,a
            f.write('%d %d %d %.10f\n'%(fr.index(a),0 if b in pin else 1,Pk.index(vt[b]) if b in pin else fr.index(b),c))
        for p in pt:f.write('%.12f %.12f\n'%tuple(p))
    try: r=subprocess.run(['./enumerate',fn],capture_output=True,text=True,timeout=400).stdout.split('\n')
    except subprocess.TimeoutExpired: out['res']='timeout';return out
    finally: os.remove(fn)
    s1=int([l for l in r if l.startswith('s1')][0].split()[1]);top=sorted(mult.values())[::-1]
    # placements outside the enumerated families
    cov=req>pp+sum(top[:3 if nu==2 else 1]) and (nu==1 or req>s1+top[0])
    bur=V[[i for i in range(len(P)) if i not in Pk]];riv=[];ok=False;bst=0
    for l in r:
        if l.startswith('hit'):
            w=l.split();s=int(w[1]);X=np.array(list(map(float,w[2:]))).reshape(2,2)[:nu]
            e=min(max(np.linalg.norm(X[p[i]]-bur[i]) for i in range(nu)) for p in itertools.permutations(range(nu)))
            if e<1e-5: ok=True
            else: riv.append((s,X.round(4).tolist()))
    out.update(cand=len(pt),s1=s1,pp=pp,covered=cov,truth=ok,rivals=len(riv),best=max([x[0] for x in riv],default=0),riv=riv[:2]);return out
if __name__=='__main__':
    o=analyse(SP,'x');print({k:v for k,v in o.items() if k!='typ'})
