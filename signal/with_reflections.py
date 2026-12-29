from front import *
from ambiguous_cracks import CN
import sys
for mt,cm in((5,16.),(7,14.),(7,18.)):
    t=time.time();S=Sig(arc(CN),True);D=S.data(mt,cm);print(mt,cm,'quadruples',len(D),'apparent points',len({p for p,q,c,n in D if n==1 and p==q and c<1e-7}),round(time.time()-t,1),flush=True)
    h=hull_of(CN);pts,tri,I,st=reach(D,mt,h);hit=sum(any(hypot(z[0]-p[0],z[1]-p[1])<1e-4 for z in pts) for p in CN);print('  true',hit,'spurious',len(pts)-hit,st,round(time.time()-t,1),flush=True)
    if hit==8:
        f,c=finish(D,pts,tri,I,len(h),True,min(cm,12.),2,full=(3,cm));print('  cracks',len(f),c,[max(min(hypot(z[0]-p[0],z[1]-p[1]) for z in q) for p in CN) for q in f],round(time.time()-t,1),flush=True)
