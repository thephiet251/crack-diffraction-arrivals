# misread orders, redone with the fast exhaustive enumeration; assignment of samples to branches supplied
import sys;from rigidity import *
me=0;K=arc(SP);V=np.array(SP);N=960;D=[];M=[]
for s in (np.arange(N)+.5)*24/N:
    d,m,_=K.solve(bd(s));D.append(d);M.append(m)
D=np.array(D);M0=np.array(M);vt=[s[0] for s in K.S];n=14;nm=lambda u:'ABCDEFGH'[vt[u]]+str(K.S[u][1])
def runs(ok):          # cyclic runs of length >= 8
    if ok.all(): return [np.arange(N)]
    z=np.where(~ok)[0][0];o=np.roll(ok,-z);r=[];c=[]
    for i,v in enumerate(o):
        if v:c.append((i+z)%N)
        else:
            if len(c)>=8:r.append(c)
            c=[]
    if len(c)>=8:r.append(c)
    return r
CONST={}
for a in range(n):
    for b in range(n):
        if a!=b:
            f=D[:,a]-D[:,b];CONST[a,b]=(f,abs(np.roll(f,-1)-f)<1e-10)
def recs(M):
    R=set()
    for (a,b),(f,c) in CONST.items():
        lab=M[:,a]==M[:,b]+1
        # split where f jumps from one constant to another
        for v in np.unique(np.round(f[c&lab&(f>0)],7)):
            q=runs(lab&(abs(f-v)<2e-7))
            if q: R.add((a,b,float(np.median(f[q[0]]))))
    # merge rounding twins
    o=[]
    for r in sorted(R):
        if not(o and o[-1][:2]==r[:2] and abs(o[-1][2]-r[2])<5e-7):o.append(r)
    return o
R0=recs(M0)
def go(M,tag):
    R=recs(M);pin=[u for u in range(n) if runs(M[:,u]==0)];fr=[u for u in range(n) if u not in pin]
    Pk=sorted({vt[u] for u in pin});nu=8-len(Pk);same=(R==R0)and pin==P0
    if same: return dict(same=True)
    if nu>2: return dict(same=False,nu=nu,rec=len(R))
    T=lambda r:abs(r[2]-np.linalg.norm(V[vt[r[0]]]-V[vt[r[1]]]))<1e-6
    m2=[r for r in R if not(r[0] in pin and r[1] in pin)];req=sum(map(T,m2));P6=V[Pk]
    L=[]
    for r in m2:
        if not any(abs(r[2]-x)<1e-6 for x in L):L.append(r[2])
    pt=[];C=[(k,l) for k in range(len(P6)) for l in L]
    for (i,r),(j,s) in itertools.combinations(C,2):
        if i==j: continue
        d=np.linalg.norm(P6[i]-P6[j])
        if d>r+s or d<abs(r-s): continue
        a=(r*r-s*s+d*d)/2/d;h=np.sqrt(max(r*r-a*a,0));e=(P6[j]-P6[i])/d;o=P6[i]+a*e;w=np.array([-e[1],e[0]])
        for g in(1,-1):
            z=o+g*h*w
            if 0<z[0]<6 and 0<z[1]<6: pt.append(z)
    pt=np.array(pt);keep=np.ones(len(pt),bool)
    for i,j in cKDTree(pt).query_pairs(1e-7):keep[max(i,j)]=False
    pt=pt[keep];fn='/tmp/f_%s.txt'%tag
    with open(fn,'w') as f:
        f.write('%d %d %d %d %d %d\n'%(len(pt),len(m2),len(P6),len(fr),nu,req))
        for p in P6:f.write('%.12f %.12f\n'%tuple(p))
        for a,b,c in m2:
            if a in pin:a,b=b,a
            f.write('%d %d %d %.10f\n'%(fr.index(a),0 if b in pin else 1,Pk.index(vt[b]) if b in pin else fr.index(b),c))
        for p in pt:f.write('%.12f %.12f\n'%tuple(p))
    try:r=subprocess.run(['./enumerate',fn],capture_output=True,text=True,timeout=900).stdout.split('\n')
    except subprocess.TimeoutExpired:return dict(same=False,rec=len(R),req=req,res='timeout')
    bur=V[[i for i in range(8) if i not in Pk]];ok=False;riv={}
    for l in r:
        if l.startswith('hit'):
            w=l.split();s=int(w[1]);X=np.array(list(map(float,w[2:]))).reshape(2,2)
            if min(max(np.linalg.norm(X[p[i]]-bur[i]) for i in range(2)) for p in((0,1),(1,0)))<1e-5:ok=True
            else:riv[tuple(sorted(map(tuple,X.round(4).tolist())))]=s
    return dict(same=False,rec=len(R),req=req,cand=len(pt),truth=ok,tied=sum(v==req for v in riv.values()),better=sum(v>req for v in riv.values()),riv=list(riv.items())[:2])
P0=[u for u in range(n) if runs(M0[:,u]==0)]
if __name__=='__main__':
    for kind in ('single','tenth','all'):
        for u in range(n):
            M=M0.copy();M[:{'single':1,'tenth':96,'all':N}[kind],u]+=1
            print(kind,nm(u),go(M,'m'),flush=True)
