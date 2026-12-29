"""Section 6.3: C_N lies in a stratum.  Random displacements of the vertices keep the sequence of
pivot chains along the boundary, move the endpoints of the regular arcs in proportion, and at each
endpoint that is not a corner some distance changes its expression |x-Q|+c."""
from checks import *
from rigidity import *
from ambiguous_cracks import CN
def form(K,x):
    d,m,ch=chains(K,x);o=[]
    for u in range(len(K.S)):
        q=ch[u][-1] if ch[u] else u;Q=K.V[K.S[q][0]];o.append((q,round(d[u]-hypot(x[0]-Q[0],x[1]-Q[1]),9)))
    return o
for nm,P in(('C_N',CN),('C_E',SP)):
    K=arc(P);B,seq=breaks(K)
    bad=[s for s in B if min(abs(s-c) for c in(0,6,12,18))>1e-9 and form(K,bd((s-1e-6)%24))==form(K,bd((s+1e-6)%24))]
    print(nm,'endpoints',len(B),'without a change of expression',len(bad));rng=np.random.default_rng(3)
    for eps in(1e-3,1e-4):
        same=0;mx=0
        for _ in range(20):
            a=rng.uniform(0,TAU,len(P));Q=[(p[0]+eps*np.cos(t),p[1]+eps*np.sin(t)) for p,t in zip(P,a)];B2,s2=breaks(arc(Q))
            if s2==seq and len(B2)==len(B): same+=1;mx=max(mx,abs(np.array(B)-np.array(B2)).max())
        print('   displacement',eps,'same sequence',same,'/ 20, largest shift of an endpoint / displacement %.2f'%(mx/eps),flush=True)
