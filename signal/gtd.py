from pick import *
def ang(P,e,j,q):     # angle at tip j from the slit direction to q, in [0,2pi)
    a=P[j];b=P[e[0] if e[1]==j else e[1]];t=np.arctan2(b[1]-a[1],b[0]-a[0]);return (np.arctan2(q[1]-a[1],q[0]-a[0])-t)%TAU
def parts(P,E,j,q1,q2):
    e=next(e for e in E if j in e);f,g=ang(P,e,j,q1),ang(P,e,j,q2);return np.cos((f-g)/2),np.cos((f+g)/2)
def coef(P,E,j,q1,q2):      # Keller, sound-hard half plane: u_d = D e^{ikr}/sqrt r for a unit plane wave; D=-e^{i pi/4}/(2 sqrt(2 pi k)) (1/cos((f-g)/2)+1/cos((f+g)/2)); k^{-1/2} left out
    a,b=parts(P,E,j,q1,q2);return -np.exp(1j*pi/4)/(2*np.sqrt(TAU))*(1/a+1/b)
def amp(P,E,x,word):        # leading coefficient of e^{ikt} k^{-(1+n)/2} for a point source at x, G=i/4 H0, no reflections, legs across free space
    q=[x]+[P['ABCD'.index(c)] for c in word]+[x];A=.25j*np.sqrt(2/pi)*np.exp(-1j*pi/4)
    for i in range(1,len(q)-1): A*=coef(P,E,'ABCD'.index(word[i-1]),q[i-1],q[i+1])
    for i in range(len(q)-1): A/=np.sqrt(hypot(q[i][0]-q[i+1][0],q[i][1]-q[i+1][1]))
    return A
if __name__=='__main__':
    E=[(0,1),(2,3)];rng=np.random.default_rng(4);best=[]
    for _ in range(60000):
        a=rng.uniform(0,pi,2);L=rng.uniform(1.4,2.4,2)/2;c=np.array([[0,0],rng.uniform(-2.2,2.2,2)])
        P=[tuple(map(float,np.round(c[i]+s*L[i]*np.array([np.cos(a[i]),np.sin(a[i])]),2))) for i in(0,1) for s in(-1,1)]
        if cross(P[0],P[1],P[2],P[3]) or min(hypot(P[i][0]-P[j][0],P[i][1]-P[j][1]) for i in(0,1) for j in(2,3))<.9: continue
        t=rng.uniform(0,TAU);x=tuple(map(float,np.round((3*np.cos(t),3*np.sin(t)),2)))
        K=Crack(P,E);seen={K.S[u][0] for u,_ in K.start(x)}
        if len(seen)>3: continue
        # reject near-transition turns
        pts=[x]+P;ok=True
        leg={(None,j) for j in seen}
        for u in range(4):
            for v,_ in K.A[u]: leg.add((K.S[u][0],K.S[v][0]))
        for j in range(4):
            inn=[(x if i is None else P[i],i) for i,jj in leg if jj==j]
            for q1,i1 in inn:
                for q2,i2 in inn:
                    p=parts(P,E,j,q1,q2);sib=j^1
                    if min(abs(p[0]),abs(p[1]))<.22: ok=False
        if not ok: continue
        try: A=arrivals(P,E,x,x,3,14.)
        except Exception: continue
        if any(r[1]==0 for r in A): continue
        T=sorted({r[0] for r in A});g=min(np.diff(T)) if len(T)>1 else 9
        tg=[r for r in A if r[1]==3 and len(r[2])==3 and '*' not in r[2] and r[2][0]==r[2][2] and 'ABCD'.index(r[2][1]) not in seen]
        if tg: best.append((round(float(g),3),len(T),len(tg),P,x))
    best.sort(key=lambda b:-b[0]);print(len(best))
    for b in best[:8]: print(b)
    if best:
        for r in arrivals(best[0][3],E,best[0][4],best[0][4],3,14.): print(r)
