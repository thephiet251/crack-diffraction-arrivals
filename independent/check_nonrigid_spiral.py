from rigidity import *
Q=[(.32,.48),(5.05,1.47),(5.89,5.51),(.60,4.72),(.46,1.54),(3.59,1.77),(4.68,4.23),(1.62,4.74)];V=np.array(Q)
o=analyse(Q,'cr');typ=o.pop('typ');print(o);k=arc(Q)
e=(V[7]-V[5])/np.linalg.norm(V[7]-V[5]);w=V[6]-V[5];print('mirror of G in FH',V[5]+2*(w@e)*e-w)
true=[(a,b) for a,b,q in typ[1] if len(q)==1 and q[0][1]==1 and set(q[0][0])=={k.S[a][0],k.S[b][0]}]
print('true records at G,H',[('ABCDEFGH'[k.S[a][0]]+str(k.S[a][1]),'ABCDEFGH'[k.S[b][0]]+str(k.S[b][1])) for a,b in true if {k.S[a][0],k.S[b][0]}&{6,7}])
def data(K,s):
    d,m,_=K.solve(bd(s));u=np.lexsort((m,d));return d[u],m[u]
x=[1.1,5.3,9.7,14.2,20.9];T=[data(k,s) for s in x]
for s,X in [(7,o['riv'][0][1]),(7,o['riv'][1][1]),(7,[list(V[7]),list(V[6])])]:
    W=np.vstack([V[:6],X]);c=n=0;md=9
    for q in itertools.permutations(range(8)):
        if q[0]>q[-1]: continue
        p=[tuple(W[i]) for i in q]
        if not simple(p): continue
        c+=1;K=arc(p);dd=max(abs(data(K,t)[0]-T[i][0]).max() for i,t in enumerate(x));md=min(md,dd);n+=dd<1e-6
    print(X,'arcs',c,'reproducing',n,'least misfit',md)
