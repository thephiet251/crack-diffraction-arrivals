import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ambiguous_cracks import *
bar,fr=bars(CN,6000);Q=flex(CN,bar,fr,-.2)
plt.rcParams.update({'font.size':10,'mathtext.fontset':'cm','font.family':'serif'})
f,ax=plt.subplots(1,2,figsize=(9.2,4.0),gridspec_kw={'width_ratios':[1,1.35]})
V=np.array(CN);W=np.array(Q)
for a in ax:
    a.plot(*W[3:].T,color='#d95f02',lw=1.8,ls='--',zorder=3);a.plot(*V.T,color='k',lw=1.8,zorder=2)
ax[0].plot([0,6,6,0,0],[0,0,6,6,0],color='.4',lw=1);ax[0].set_aspect('equal');ax[0].axis('off');ax[0].set_ylim(-.1,6.1)
for i,(dx,dy) in zip(range(4),[(.06,-.36),(-.3,.12),(-.05,-.4),(-.02,-.42)]): ax[0].text(V[i,0]+dx,V[i,1]+dy,'ABCD'[i],fontsize=14)
a=ax[1]
for i,j in bar:
    a.plot(*V[[i,j]].T,color='#1f78b4',lw=5,alpha=.25,zorder=1,solid_capstyle='round')
for i,(dx,dy) in zip(range(2,8),[(.0,-.13),(.02,-.13),(-.1,.07),(.06,.03),(-.1,.05),(-.11,-.06)]): a.text(V[i,0]+dx,V[i,1]+dy,'ABCDEFGH'[i],fontsize=14)
a.plot(*V[4:].T,'o',color='k',ms=5,zorder=4);a.plot(*W[4:].T,'o',mfc='w',mec='#d95f02',ms=5,zorder=5);a.plot(*V[2:4].T,'s',color='k',ms=5,zorder=4)
a.set_xlim(1.85,4.75);a.set_ylim(1.8,3.6);a.set_aspect('equal');a.set_xticks([]);a.set_yticks([])
f.tight_layout();f.savefig('ambiguous_arc.pdf')
