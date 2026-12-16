from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from orx_figstyle import TEXT, PALETTE, use_style, save
root=Path(__file__).resolve().parent.parent
rows=json.loads((root/'runs/ouro-decode-955659d4f3/timing-raw.json').read_text())
assert all((r['context'],r['batch'],r['arm'],r['repeat'])==(512,1,'dense',i) for i,r in enumerate(rows))
t=np.array([r['token_ms'] for r in rows])
assert t.shape==(20,64) and np.isfinite(t).all() and t.min()>0
use_style()
fig,ax=plt.subplots(figsize=(TEXT,2.25),layout='constrained')
x=np.arange(1,21)
for q,marker,c,label in [(.5,'o','blue','Median'),(.95,'^','red','95th percentile')]:
 ax.scatter(x,np.quantile(t,q,axis=1),marker=marker,s=16,color=PALETTE[c],label=label)
ax.axhline(np.median(t),color='#555555',linestyle='--',linewidth=.8)
ax.set(xlabel='Measured replay (64 steps each)',ylabel='Decode time (ms/token)',xticks=[1,5,10,15,20])
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0))
save(fig,str(root/'experiments/E00/replays'))
lo,hi=np.quantile(np.median(t[np.random.default_rng(7).integers(20,size=(10000,20))],axis=(1,2)),[.025,.975])
print(lo,hi)
