"""Section 6.4: the two-slit field under refinement of the discretization, and reciprocity."""
from twoslit import *
G=[((-.81,-.79),(1.16,.95)),((-1.06,.7),(0.,2.76))];x=(-.7,2.45);y=(2.,-1.)
for k in(60.,250.):
    a,b=Slits(G,k,4.),Slits(G,k,6.);p,q=a.scattered(x,[x,y]),b.scattered(x,[x,y])
    print('k=%g'%k,'|u|',abs(q),'refinement',abs(p-q),'reciprocity %.1e'%abs(q[1]-b.scattered(y,[x])[0]))
