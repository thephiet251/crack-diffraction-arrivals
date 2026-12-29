"""Sound-hard straight slits, point source and receiver. The jump phi of the field on slit j is sum_m c_m sin(m t), s=L cos t.
Self term: Galerkin with sin(p t) of (d2/ds2+k2) S, by parts: a(phi,psi)= int int G (k2 phi psi - phi' psi') ; cross terms smooth."""
import numpy as np
from scipy.special import hankel1,j0,y0
from scipy.linalg import lu_factor,lu_solve
E_G=0.5772156649015329
def selfmat(L,k,M,N):
    # int int i/4 H0(k L|cos t-cos u|) f(t) g(u) dt du over [0,pi]^2 for cosine basis, log part split
    t=(np.arange(N)+.5)*np.pi/N;c=np.cos(t);r=L*np.abs(c[:,None]-c[None,:]);J=j0(k*r)
    with np.errstate(divide='ignore',invalid='ignore'):
        H=.25j*(J+1j*y0(k*r))+J/(2*np.pi)*np.log(np.abs(c[:,None]-c[None,:]))      # smooth remainder
    np.fill_diagonal(H,.25j-(np.log(k*L/2)+E_G)/(2*np.pi))
    # log|cos t-cos u| = -log2 - sum 2/n cos nt cos nu ; exact quadrature weights
    n=np.arange(1,N);C=np.cos(np.outer(n,t));LW=-np.log(2)-2*(C.T/n)@C
    A=H-J/(2*np.pi)*LW                      # kernel values to be used with weights (pi/N)^2 for band-limited densities
    return A*(np.pi/N)**2,t
class Slits:
    def __init__(s,seg,k,ppw=5.):
        s.k=k;s.g=[]
        for a,b in seg:
            a,b=np.array(a,float),np.array(b,float);L=np.hypot(*(b-a))/2;M=int(ppw*k*L/2/np.pi*2)+40;s.g.append((a,b,L,(b-a)/(2*L),M))
        blocks=[];s.off=np.cumsum([0]+[g[4] for g in s.g]);n=s.off[-1];Z=np.zeros((n,n),complex);s.q=[]
        for a,b,L,T,M in s.g:
            N=2*M;A,t=selfmat(L,k,M,N);m=np.arange(1,M+1);S=np.sin(np.outer(m,t));C=np.cos(np.outer(m,t))*m[:,None]
            y=(a+b)/2+L*np.cos(t)[:,None]*T;s.q.append((t,S,y,np.array([-T[1],T[0]]),N))
        for i,(a,b,L,T,M) in enumerate(s.g):
            t,S,y,nu,N=s.q[i];A,_=selfmat(L,k,M,N);m=np.arange(1,M+1);C=np.cos(np.outer(m,t))*m[:,None];W=S*np.sin(t)*L
            Z[s.off[i]:s.off[i+1],s.off[i]:s.off[i+1]]=k*k*W@A@W.T-C@A@C.T
            for j in range(len(s.g)):
                if j==i: continue
                t2,S2,y2,nu2,N2=s.q[j];Lj=s.g[j][2];K=s.d2G(y,nu,y2,nu2)
                Z[s.off[i]:s.off[i+1],s.off[j]:s.off[j+1]]=(S*np.sin(t)*L*np.pi/N)@K@(S2*np.sin(t2)*Lj*np.pi/N2).T
        s.lu=lu_factor(Z)
    def d2G(s,x,nx,y,ny):
        k=s.k;d=x[:,None,:]-y[None,:,:];r=np.hypot(d[...,0],d[...,1]);a=(d@nx)/r;b=(d@ny)/r;h0,h1=hankel1(0,k*r),hankel1(1,k*r)
        # d/dnx d/dny G, G=i/4 H0(kr)
        return .25j*(k*h1/r*(nx@ny)+a*b*(k*k*h0-2*k*h1/r))
    def dG(s,x,y,ny):      # d/dny G(x,y)
        d=x[None,:]-y;r=np.hypot(d[:,0],d[:,1]);return .25j*s.k*hankel1(1,s.k*r)*(d@ny)/r
    def scattered(s,src,recs):
        src=np.array(src,float);rhs=np.zeros(s.off[-1],complex)
        for i,(a,b,L,T,M) in enumerate(s.g):
            t,S,y,nu,N=s.q[i];rhs[s.off[i]:s.off[i+1]]=-(S*np.sin(t)*L*np.pi/N)@s.dG(src,y,nu)
        c=lu_solve(s.lu,rhs);o=[]
        for x in recs:
            x=np.array(x,float);v=0
            for i,(a,b,L,T,M) in enumerate(s.g):
                t,S,y,nu,N=s.q[i];v+=(S.T@c[s.off[i]:s.off[i+1]]*np.sin(t)*L*np.pi/N)@s.dG(x,y,nu)
            o.append(v)
        return np.array(o)
if __name__=='__main__':
    # check on one slit against the lengths of the paper, and self-convergence; reciprocity on two
    for k in(20.,60.):
        a=[Slits([((-1,0),(1,0))],k,p).scattered((-.2,-1),[(.5,.9)])[0] for p in(4,6)];print(k,a,abs(a[0]-a[1]))
    G=[((-1,0),(1,0)),((-.3,1.1),(1.2,1.6))]
    for k in(20.,60.):
        a=[Slits(G,k,p).scattered((-2,-1.3),[(2.2,-.4)])[0] for p in(4,6)];b=Slits(G,k,6).scattered((2.2,-.4),[(-2,-1.3)])[0];print(k,a,abs(a[0]-a[1]),abs(a[1]-b))
