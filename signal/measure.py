import numpy as np
from scipy.optimize import minimize_scalar
from gtd import *
P=[(-.81,-.79),(1.16,.95),(-1.06,.7),(0.,2.76)];x=(-.7,2.45);E=[(0,1),(2,3)];N='ABCD'
k,u=np.load('u4.npy');k=k.real;d=lambda a,b:hypot(a[0]-b[0],a[1]-b[1])
def win(k0,w,b=16.):
    z=1-((k-k0)/w)**2;return np.where(z>0,np.i0(b*np.sqrt(np.maximum(z,0))),0.)
def gated(t,k0,s,p): g=win(k0,s);return np.sum(g*k**p*u*np.exp(-1j*k*t))/np.sum(g)
L={}
for nm,mult in(('D',1),('C',1),('CD',2),('DBD',1),('CBD',2),('CAD',2),('CBC',1)):
    q=[x]+[P[N.index(c)] for c in nm]+[x];t=sum(d(a,b) for a,b in zip(q,q[1:]));n=len(nm);p=(1+n)/2;K=abs(amp(P,E,x,nm))*mult
    ks=np.array([90,110,130,150,170,190.]);a=np.array([abs(gated(t,z,66,p)) for z in ks])/K
    f=lambda z:-abs(gated(z,142,118,p));tt=np.linspace(t-.05,t+.05,201);z0=tt[np.argmin([f(z) for z in tt])];z=minimize_scalar(f,bounds=(z0-.001,z0+.001),method='bounded',options=dict(xatol=1e-10)).x;L[nm]=z
    print(nm,n,'t %.6f read %.6f diff %.1e'%(t,z,z-t),'ratio',np.round(a,3),'exponent %.3f pred %.1f'%(-p+np.polyfit(np.log(ks),np.log(a),1)[0],-p))
BD=(L['DBD']-L['D'])/2;print('BD',BD,d(P[1],P[3]))
BC=L['CBD']-L['D']/2-L['C']/2-BD;print('BC',BC,d(P[1],P[2]),'alt',(L['CBC']-L['C'])/2)
D_,C_=np.array(P[3]),np.array(P[2]);e=(C_-D_);l=np.hypot(*e);e=e/l;nn=np.array([-e[1],e[0]]);t=(BD**2-BC**2+l*l)/(2*l);h=np.sqrt(BD**2-t*t)
for s in(1,-1): print('B?',D_+t*e+s*h*nn,'error',np.hypot(*(D_+t*e+s*h*nn-np.array(P[1]))))
