"""Section 6.4: the arrival C,B,C, which Table 1 leaves out.  Within 0.165 of it lie C,D,C and the
trajectory D,C,D with one leg between D and C reflected on [A,B]; the windows of Table 1 resolve
0.247, so its ratio in measure.py oscillates.  Here: the window over the whole band, which resolves
0.138, and a joint fit with the two neighbours on the windows of the table."""
exec(open('measure.py').read().split("L={}")[0])
A,B,C,D=map(np.array,P);X=np.array(x)
e=(B-A)/np.hypot(*(B-A));m=A+2*((C-A)@e)*e-(C-A)                         # mirror image of C in the line AB
cr=lambda p,q:p[0]*q[1]-p[1]*q[0];s=cr(e,D-A)/(cr(e,D-A)-cr(e,m-A));z=(D+s*(m-D)-A)@e;assert 0<z<np.hypot(*(B-A))
T=[2*d(X,C)+2*d(C,B),2*d(X,D)+d(D,m)+d(C,D),2*d(X,C)+2*d(C,D)];K=abs(amp(P,E,x,'CBC'))
print('CBC %.4f, DCD reflected %.4f, CDC %.4f'%tuple(T))
for b in(14.,15.,16.,17.):
    g=win(142,118,b);print('whole band, window parameter %g: ratio %.4f'%(b,abs(np.sum(g*k**2*u*np.exp(-1j*k*T[0]))/np.sum(g))/K))
for c in range(90,191,20):
    g=win(c,66);M=np.array([[np.sum(g*np.exp(1j*k*(b-a)))/np.sum(g) for b in T] for a in T])
    r=np.array([np.sum(g*k**2*u*np.exp(-1j*k*a))/np.sum(g) for a in T]);print('k=%d'%c,'alone %.3f'%(abs(r[0])/K),'fitted with its two neighbours %.3f'%(abs(np.linalg.solve(M,r)[0])/K))
# C,A,D is followed after 0.18 by the same reflected trajectory; its ratio alone and fitted with it
T=[d(X,C)+d(C,A)+d(A,D)+d(D,X),T[1]];K=2*abs(amp(P,E,x,'CAD'))
for c in range(90,191,20):
    g=win(c,66);M=np.array([[np.sum(g*np.exp(1j*k*(b-a)))/np.sum(g) for b in T] for a in T])
    r=np.array([np.sum(g*k**2*u*np.exp(-1j*k*a))/np.sum(g) for a in T]);print('k=%d'%c,'C,A,D alone %.3f'%(abs(r[0])/K),'fitted with its neighbour %.3f'%(abs(np.linalg.solve(M,r)[0])/K))
