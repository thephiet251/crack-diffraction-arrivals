# m=3 arrivals on the hard slit: s->A->B->A->r and s->B->A->B->r, wrapping a tip along both faces
import numpy as np
z=np.load('../data/wave_hard.npz');k,u=z['ks'],z['u'];m=(k>=40);k,u=k[m],u[m]
A,B,s,r=map(np.array,([-1.,0],[1.,0],[-.2,-1.],[.5,.9]));d=lambda p,q:float(np.linalg.norm(p-q))
t1=[d(s,B)+d(B,r),d(s,A)+d(A,r)];t2=[d(s,A)+2+d(B,r),d(s,B)+2+d(A,r)];t3=[t+4 for t in t1];t4=[t+4 for t in t2]
print(t3,t4)
for J in(4,5):
  for h in(1.,.5):
    for p in np.arange(1,3.51,.25):
        C=[k**(-1-h*j)*np.exp(1j*k*t) for t in t1 for j in range(J)]+[k**(-1.5-h*j)*np.exp(1j*k*t) for t in t2 for j in range(J)]+[k**(-p-h*j)*np.exp(1j*k*t) for t in t3 for j in range(2)]
        X=np.array(C).T*k[:,None];c=np.linalg.lstsq(X,u*k,rcond=None)[0];print(J,h,p,'%.2e'%(np.linalg.norm(X@c-u*k)/np.linalg.norm(u*k)),end=' | ')
    print()
# successive removal with m=4 at order 2.5
for p in np.arange(1,3.51,.25):
    J=5;C=[k**(-1.-j)*np.exp(1j*k*t) for t in t1 for j in range(J)]+[k**(-1.5-j)*np.exp(1j*k*t) for t in t2 for j in range(J)]+[k**(-p-j)*np.exp(1j*k*t) for t in t3 for j in range(3)]+[k**(-2.5-j)*np.exp(1j*k*t) for t in t4 for j in range(2)]
    X=np.array(C).T*k[:,None];c=np.linalg.lstsq(X,u*k,rcond=None)[0];print(p,'%.2e'%(np.linalg.norm(X@c-u*k)/np.linalg.norm(u*k)),end=' | ')
print()
def fit(p,N3=3,J=5,lo=40):
    mm=k>=lo;K=k[mm];U=u[mm]
    C=[K**(-1.-j)*np.exp(1j*K*t) for t in t1 for j in range(J)]+[K**(-1.5-j)*np.exp(1j*K*t) for t in t2 for j in range(J)]+[K**(-p-j)*np.exp(1j*K*t) for t in t3 for j in range(N3)]+[K**(-2.5-j)*np.exp(1j*K*t) for t in t4 for j in range(3)]+[K**(-3.-j)*np.exp(1j*K*(t+4)) for t in t3 for j in range(2)]
    X=np.array(C).T*K[:,None];c=np.linalg.lstsq(X,U*K,rcond=None)[0];return np.linalg.norm(X@c-U*K)/np.linalg.norm(U*K),np.abs(c)
r,c=fit(1.0,4);i=4*5;print('p=1 start, |coefficients| of k^-1..k^-4 for the two m=3 arrivals',c[i:i+4],c[i+4:i+8],'residual %.1e'%r)
r,c=fit(2.0,3);print('p=2',c[i:i+3],c[i+3:i+6],'%.1e'%r,'m=1',c[0],c[5],'m=2',c[10],c[15])
for p in np.arange(1.25,3.3,.25):print(p,'%.1e'%fit(p,3)[0],end=' ')
