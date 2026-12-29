from solver import *
import collections
# --- blind: areas, Jacobian
A,B=arc(BL[:4]),arc(BL); x0=(.4,.4)
def area(K,n):
    d,m,_=K.solve(x0);c=0;h=6/n;mx=0
    for a in range(n):
        for b in range(n):
            y=((a+.5)*h,(b+.5)*h)
            if K.free(x0,y): continue
            k=min((d[u]+w,m[u]) for u,w in K.start(y))[1]+1; c+=k>=2; mx=max(mx,k)
    return c*h*h,mx
print('areas A',area(A,500),'B',area(B,500))
pts=[]
for t in np.linspace(.11,5.89,8): pts+=[(t,0.),(t,6.),(0.,t),(6.,t)]
def spec(Q,np_):
    K=arc(Q);o=[]
    for i in range(np_):
        a=K.solve(pts[i])[0]+K.solve(pts[(7*i+17)%32])[0]; o+=[a[u] for u in range(len(K.S)) if K.S[u][0]>=4]
    return np.array(o)
for n in(1,2,3,6):
    J=[]
    for k in(4,5):
        for c in(0,1):
            Qp=[list(p) for p in BL];Qm=[list(p) for p in BL];Qp[k][c]+=1e-6;Qm[k][c]-=1e-6; J.append((spec(Qp,n)-spec(Qm,n))/2e-6)
    s=np.linalg.svd(np.array(J).T,compute_uv=False);print(n,s,s[0]/s[-1])
# --- spiral: 720 paths
P=SP;n=8
def cross(a,b,c,d): return orient(a,b,c)*orient(a,b,d)<0 and orient(c,d,a)*orient(c,d,b)<0
ok=[]
for q in itertools.permutations(range(1,7)):
    p=(0,)+q+(7,);S=[(P[p[i]],P[p[i+1]]) for i in range(7)]
    if not any(cross(*S[i],*S[j]) for i in range(7) for j in range(i+2,7)): ok.append(p)
print('simple paths',len(ok),(0,1,2,3,4,5,6,7) in ok)
T=arc(P);N=24
def dat(K,x):
    d,m,_=K.solve(x);o=np.lexsort((m,d));return d[o],m[o]
alive=[p for p in ok]; cnt=0; xs=[bd(s) for s in (np.arange(960)+.5)*24/960]
for x in xs[:3]:
    D=dat(T,x); new=[]
    for p in alive:
        K=arc([P[i] for i in p]); cnt+=1; E=dat(K,x)
        if np.allclose(D[0],E[0],atol=1e-9) and (D[1]==E[1]).all(): new.append(p)
    alive=new;print('alive',len(alive),'solves',cnt)
    if len(alive)==1: break
