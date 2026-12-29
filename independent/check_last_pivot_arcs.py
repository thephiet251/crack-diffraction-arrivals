from rigidity import *
K=arc(SP);V=np.array(SP);z=np.load('../data/data_E.npz')['xs'];N=len(z);n=14
D=[];M=[];C=[]
for x in z:
    d,m,pr=K.solve(tuple(x));D.append(d);M.append(m);g=[]
    for u in range(n):
        q=[u]
        while pr[q[-1]] is not None:q.append(pr[q[-1]])
        g.append(tuple(q))
    C.append(g)
D=np.array(D);M=np.array(M);vt=[s[0] for s in K.S]
cnt=Counter()
for a in range(n):
    for b in range(n):
        if a==b: continue
        f=D[:,a]-D[:,b];ok=abs(np.roll(f,-1)-f)<1e-10
        if ok.all(): arcs=[list(range(N))]
        else:
            s=np.where(~ok)[0][0]+1;arcs=[];cur=[s%N]
            for t in range(s,s+N):
                if ok[t%N]: cur.append((t+1)%N)
                else:
                    if len(cur)>=8:arcs.append(cur)
                    cur=[(t+1)%N]
        for A in arcs:
            i=A[len(A)//2];pv=b in C[i][a][1:];rv=a in C[i][b][1:];kind='P pivot' if pv else 'V pivot' if rv else 'neither'
            cnt[kind]+=1;drop=all(M[A,a]==M[A,b]+1);last=len(C[i][a])>1 and C[i][a][1]==b;c=f[i];leg=abs(c-np.linalg.norm(V[vt[a]]-V[vt[b]]))<1e-9
            cnt[kind,'label',drop,'last',last,'c=|PV|',leg]+=1
print(cnt)
