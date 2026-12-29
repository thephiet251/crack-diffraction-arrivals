import sys,numpy as np
from multiprocessing import Pool
from twoslit import Slits
P=[(-.81,-.79),(1.16,.95),(-1.06,.7),(0.,2.76)];X=(-.7,2.45);G=[(P[0],P[1]),(P[2],P[3])]
def f(k): return Slits(G,k,4.).scattered(X,[X])[0]
if __name__=='__main__':
    import os;os.environ['OPENBLAS_NUM_THREADS']='1'
    k=np.arange(24,260.01,.16)
    with Pool(2) as p: u=np.array(p.map(f,k,chunksize=8))
    np.save('u4.npy',np.array([k,u]))
