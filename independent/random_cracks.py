# hunt for violations of Assumption 4.11: a wrong placement with MORE records than the truth
import sys;exec(open('rigidity.py').read().split("if __name__")[0].replace('./enumerate','./enumerate').replace("if nu==0 or nu>numax or not run: return out","if nu>numax or not run or len(fr)==0 or len(fr)>9: return out").replace("timeout=400","timeout=90").replace("s1=int([l for l in r if l.startswith('s1')][0].split()[1])","s1=int([l for l in r if l.startswith('s1')][0].split()[1]);b0=[int(l.split()[1]) for l in r if l.startswith('best0')]\n    if nu==0: out.update(best0=b0[0]);return out\n    ZZ=0").replace("cKDTree(pt).query_pairs(1e-7)","(cKDTree(pt).query_pairs(1e-7) if len(pt) else [])"))
seed=int(sys.argv[1]);rng=np.random.default_rng(100+seed);import time;t0=time.time();f=open('hunt_%d.log'%seed,'w')
while time.time()-t0<float(sys.argv[2]):
    if rng.random()<.35:
        n=rng.integers(5,9);P=[tuple(p) for p in rng.uniform(.3,5.7,(n,2))]
    else:
        n=rng.integers(6,10);a=rng.uniform(0,TAU);r=rng.uniform(2.4,2.75);P=[];cc=rng.uniform(2.9,3.1,2);s=rng.choice([-1,1]);sh=rng.uniform(.03,.12)
        for i in range(n):
            P.append((cc[0]+r*np.cos(a)*1.0,cc[1]+r*np.sin(a)));a+=s*rng.uniform(1.0,2.0);r*=1-rng.uniform(.5,1.6)*sh*2
            r=max(r,.2)
    if not simple(P): continue
    o=analyse(P,'h%d'%seed,N=1200);o.pop('typ');o['n']=int(n);o={k:(v.item() if hasattr(v,'item') else v) for k,v in o.items()}
    print(repr((o,[tuple(map(float,p)) for p in P])),file=f,flush=True)
