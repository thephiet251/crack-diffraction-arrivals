from front import *
from ambiguous_cracks import draw,rank
from checks import coll
from rigidity import simple
import sys,ast,re,signal
seed=int(sys.argv[1]);T=float(sys.argv[2]);mode=sys.argv[3];NM=int(sys.argv[4]);rng=np.random.default_rng(seed);t0=time.time();C=Counter()
class TO(Exception): pass
def h(*a): raise TO()
signal.signal(signal.SIGALRM,h)
if mode=='amb':
    L=[ast.literal_eval(l) for l in open('ambiguous_arcs.txt')]
    it=iter(L[seed::2])
else:
    def gen():
        while True:
            P=draw(rng)
            if P is not None and simple(P): yield P
    it=gen()
for P in it:
    if time.time()-t0>T: break
    if len(P)>NM or coll(P)<.02 or min(hypot(a[0]-b[0],a[1]-b[1]) for a,b in combinations(P,2))<.15: continue
    if mode!='amb' and rank(P,240)[0]==0: continue
    P=[tuple(float(round(c,4)) for c in p) for p in P];signal.alarm(200)
    try: r=solve_all(P,seq=(5,7,9,11))
    except TO: C['time']+=1;print('time',P,flush=True);continue
    finally: signal.alarm(0)
    k='unique' if r['cracks']==1 and r['correct'] else 'several' if r['correct'] else 'wrong' if r['cracks'] else 'vertices missing' if r['true']<r['of'] else 'other'
    C[k]+=1;C['turns',r['turns'],k]+=1
    if k!='unique': print(k,r,P,flush=True)
print(sorted(C.items(),key=str))
