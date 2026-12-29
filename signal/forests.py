# K3 class: random forests (junctions of any degree, several components): the visible pairs determine the hidden vertices locally
from visible_pairs import *
import sys,time
from collections import Counter
rng=np.random.default_rng(int(sys.argv[1]));t0=time.time();C=Counter();mn=9
def ccw(P,a,b,c,d): return orient(P[a],P[b],P[c])*orient(P[a],P[b],P[d])<0 and orient(P[c],P[d],P[a])*orient(P[c],P[d],P[b])<0
while time.time()-t0<float(sys.argv[2]):
    n=int(rng.integers(10,26));comp=int(rng.integers(1,4));P=[tuple(map(float,p)) for p in rng.uniform(.4,5.6,(n,2))];lab=list(range(n));E=[]
    pr=[(np.hypot(P[a][0]-P[b][0],P[a][1]-P[b][1])*rng.uniform(.5,1.5),a,b) for a in range(n) for b in range(a)];pr.sort()
    for _,a,b in pr:
        if len(set(lab))<=comp: break
        if lab[a]!=lab[b] and not any(ccw(P,a,b,c,d) for c,d in E):
            E.append((a,b));la,lb=lab[a],lab[b];lab=[la if l==lb else l for l in lab]
    deg=Counter(v for e in E for v in e)
    if len(deg)<n or len(set(lab))!=comp: continue
    nu,r,_,s=rankfull(P,E,300)
    if nu: C['components',comp]+=1;C['max degree',max(deg.values())]+=1;C['full' if r==2*nu else 'DEFICIENT']+=1;mn=min(mn,s)
print(sorted(C.items(),key=str),'least singular value',mn)
