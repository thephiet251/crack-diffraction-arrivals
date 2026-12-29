from solver import *
z=np.load('../data/data_E.npz'); C=arc(SP)
dm=0;lm=0
for x,D,L in zip(z['xs'],z['D'],z['Mlab']):
    d,m,_=C.solve(tuple(x)); o=np.lexsort((m,d)); p=np.lexsort((L,D)); dm=max(dm,abs(d[o]-D[p]).max()); lm+=int((m[o]!=L[p]).sum())
print('spiral: max distance difference old vs independent',dm,' label mismatches',lm)
P=np.array(SP); print('diam',max(np.linalg.norm(a-b) for a in P for b in P))
def sine(P):
    return min(abs(orient(*[P[i] for i in t]))/ (np.linalg.norm(np.subtract(P[t[a]],P[t[b]]))*np.linalg.norm(np.subtract(P[t[a]],P[t[c]]))) for t in itertools.combinations(range(len(P)),3) for a,b,c in((0,1,2),(1,0,2),(2,0,1)))
for nme,Q in(('spiral',SP),('blind',BL)):
    K=arc(Q); an=[min(K.opening(i,0),K.opening(i,1))/pi for i in range(1,len(Q)-1)]
    print(nme,'min sine',round(sine(Q),4),'inner angles/pi',np.round(an,4),'rel gap to pi/j',[round(min(abs(a*j-1) for j in range(1,20)),3) for a in an])
xs=z['xs']; import collections
X=[C.solve(tuple(x)) for x in xs]; nm=lambda u:'ABCDEFGH'[C.S[u][0]]+str(C.S[u][1])
M=np.array([x[1] for x in X]); print('depth',{nm(u):int(M[:,u].min()) for u in range(14)})
for u in range(14):
    if M[:,u].min()>0:
        q=collections.Counter(nm(x[2][u]) for x in X); pv=X[0][2][u]
        print(nm(u),dict(q),'leg on crack:',C.S[pv][0] in C.nb[C.S[u][0]])
# blind
A,B=arc(BL[:4]),arc(BL); xs=[bd(s) for s in (np.arange(32)+.37)*24/32]
SA=[A.solve(x) for x in xs];SB=[B.solve(x) for x in xs]; df=0;mm=0
for i,j in itertools.combinations(range(32),2):
    a=A.first(xs[i],xs[j],SA[i],SA[j]);b=B.first(xs[i],xs[j],SB[i],SB[j]); df=max(df,abs(a[0]-b[0]));mm+=a[1]!=b[1]
print('blind: max diff',df,'pivot mismatches',mm)
from scipy.spatial import ConvexHull
h=ConvexHull(BL); print('hull area',h.volume,'vertices',h.vertices,'depth of E,F',[-max(h.equations@np.r_[p,1]) for p in BL[4:]])
rng=np.random.default_rng(0)
def area(K,n=360):
    x0=(.4,.4); d,m,_=K.solve(x0); c=0
    for a in range(n):
        for b in range(n):
            y=((a+.5)*6/n,(b+.5)*6/n)
            if K.free(x0,y): continue
            t=min((d[u]+w,m[u]) for u,w in K.start(y)); c+=t[1]+1>=2
    return c*36/n/n
print('area m>=2: A',area(A,180),'B',area(B,180))
