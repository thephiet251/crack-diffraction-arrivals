from front import *
from ambiguous_cracks import CN,flex,bars
from checks import coll
from visible_pairs import visible_pairs,rankfull
for nm,P in(('CE',SP),('CN',CN)):
    K=arc(P);print(nm,'coll',coll(P),'ang',min(min(abs(K.opening(i,k)/pi*j-1) for j in range(1,40)) for i,k in K.S),rankfull(P),'cone pts',len(K.S))
B,fr=bars(CN,3000);Q=flex(CN,B,fr,-.2)
a=Sig(arc(CN),False).data(3,9.);b=Sig(arc(Q),False).data(3,9.);f=lambda D,n:{(p,q,round(c,6)) for p,q,c,m in D if m==n}
for n in(1,2,3): print(n,len(f(a,n)),len(f(b,n)),'common',len(f(a,n)&f(b,n)))
# smallest T needed: longest arrival used is not recorded; error propagation, Monte Carlo
from fig_tri import triangulation
rng=np.random.default_rng(0)
def place(P,T,h,sig,noise):
    V={i:np.array(P[i])+noise*sig*rng.normal(size=2)*0 for i in h};L={}
    def ln(i,j):
        k=(min(i,j),max(i,j))
        if k not in L: L[k]=np.linalg.norm(np.subtract(P[i],P[j]))+sig*rng.normal()
        return L[k]
    return V,ln
order={}
for nm,P in(('CE',SP),('CN',CN)):
    K,h,ch,E,T=triangulation(P);V=np.array(P);gain={i:0. for i in h};par={}
    for _ in range(9):
        for t in T:
            for w in t:
                if w in h: continue
                p,q=[i for i in t if i!=w]
                if p in gain and q in gain:
                    u,v=V[p]-V[w],V[q]-V[w];co=abs(u@v)/np.hypot(*u)/np.hypot(*v);g=np.sqrt(2)/np.sqrt(1-co)*(1+max(gain[p],gain[q]))
                    if g<gain.get(w,1e9)-1e-12: gain[w]=g;par[w]=(p,q)
    od=sorted(par,key=lambda w:gain[w]);print(nm,'parents',{'ABCDEFGH'[w]:'ABCDEFGH'[p]+'ABCDEFGH'[q] for w,(p,q) in par.items()},'bounds',{'ABCDEFGH'[w]:round(float(gain[w]),1) for w in od})
    for sig in(1e-4,1e-3,1e-2):
        err=defaultdict(list)
        for _ in range(4000):
            X,ln=place(P,T,h,sig,0);bad=False
            for w in od:
                p,q=par[w];a_,b_=X[p],X[q];L=np.linalg.norm(b_-a_);r,s=ln(w,p),ln(w,q);e=(b_-a_)/L;t=(r*r-s*s+L*L)/2/L;hh=np.sqrt(max(r*r-t*t,0));nn=np.array([-e[1],e[0]])
                X[w]=a_+t*e+np.sign(orient(P[p],P[q],P[w]))*hh*nn;err[w].append(np.linalg.norm(X[w]-V[w]))
        print('  sigma',sig,{'ABCDEFGH'[w]:round(float(np.sqrt(np.mean(np.square(v)))/sig),2) for w,v in err.items()})
