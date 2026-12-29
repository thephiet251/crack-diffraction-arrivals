"""Compatible placements: every branch of positive depth has, at (almost) every boundary point, a record
as target that the placement realizes.  The true placement is compatible by Lemma 4.9."""
from solver import *
CR=[(.32,.48),(5.05,1.47),(5.89,5.51),(.60,4.72),(.46,1.54),(3.59,1.77),(4.68,4.23),(1.62,4.74)]
def compat(P,pts,N=1200,tol=2e-7):
    """number of compatible maps into P_0 + X for each X in pts"""
    K=arc(P);V=np.array(P);n=len(K.S);D=[];M=[];F=[]
    for s in (np.arange(N)+.5)*24/N:
        d,m,pr=K.solve(bd(s));D.append(d);M.append(m);g=[]
        for u in range(n):
            q=u
            while pr[q] is not None:q=pr[q]
            g.append(q)
        F.append(g)
    D,M,F=map(np.array,(D,M,F));vt=[s[0] for s in K.S];dep=M.min(0);pin=[u for u in range(n) if dep[u]==0];fr=[u for u in range(n) if dep[u]>0]
    P0=sorted({vt[u] for u in pin});q=len(P0)
    groups={}
    for b in fr:
        G=set()
        for i in range(N):
            G.add(tuple((a,round(D[i,b]-D[i,a],9)) for a in range(n) if a!=b and F[i,a]==F[i,b] and M[i,b]==M[i,a]+1))
        # drop sets containing another set
        G=[g for g in G if not any(set(h)<set(g) for h in G)];groups[b]=G
    out=[]
    for X in pts:
        W=np.vstack([V[P0]]+([X] if len(X) else []));k=len(W);DD=np.linalg.norm(W[:,None]-W[None],axis=2);ok=np.ones((k,)*len(fr),bool)
        for b in fr:
            for g in groups[b]:
                H=np.zeros_like(ok)
                for a,c in g:
                    E=abs(DD-c)<tol;sh=[1]*len(fr);ib=fr.index(b);sh[ib]=k
                    if a in pin:H|=E[:,P0.index(vt[a])].reshape(sh)
                    else:
                        ia=fr.index(a);sh[ia]=k;H|=(E if ia<ib else E.T).reshape(sh)
                ok&=H
        out.append(int(ok.sum()))
    return out,{str(K.S[b]):len(groups[b]) for b in fr},len(fr)
if __name__=='__main__':
    V=np.array(SP);print('C_E true points',compat(SP,[V[6:]]))
    import rigidity;o=rigidity.analyse(CR,'cc');W=np.array(CR);
    # exact coordinates of the two rivals
    e=(W[7]-W[5])/np.linalg.norm(W[7]-W[5]);w=W[6]-W[5];r=W[5]+2*(w@e)*e-w
    print('C_R truth, reflection',compat(CR,[W[6:],np.array([r,W[7]])]),'third',compat(CR,[np.array(o['riv'][0][1])],tol=2e-4)[0])
