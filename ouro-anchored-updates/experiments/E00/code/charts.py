"""Build the baseline panels from the synchronized replay and separate profile."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from orx_figstyle import TEXT, PALETTE, save, use_style


def baseline():
    use_style()
    raw = json.loads(Path('timing-raw.json').read_text())
    profile = json.loads(Path('profile.json').read_text())
    dense = [row for row in raw if row['arm']=='dense']
    rng = np.random.default_rng(7)
    fig, (a,b) = plt.subplots(1,2,figsize=(TEXT,2.25), layout='constrained')
    for i,(batch,context) in enumerate([(1,512),(1,8192),(4,512)]):
        t = np.array([r['token_ms'] for r in dense if (r['batch'],r['context'])==(batch,context)])
        assert t.shape==(20,64) and np.all(np.isfinite(t)) and np.min(t)>0
        lo, hi = np.quantile(np.median(t[rng.integers(20,size=(2000,20))],axis=(1,2)), [.025,.975])
        a.vlines(i,lo,hi,color='black')
        a.scatter(i,np.median(t),color=PALETTE['blue'],zorder=3)
    a.set(xticks=range(3),xticklabels=['512 × 1','8192 × 1','512 × 4'],xlabel='Cached tokens × batch',
          ylabel='Median decode time (ms/step)',xlim=(-.45,2.45))
    calls=np.array(profile['calls_ms']).reshape(8,4,24,2)
    first=calls[:,0].sum()/8
    later=calls[:,1:].sum()/8
    other=profile['total_ms']/8-first-later
    b.bar(['Pass 1','Passes 2–4','Other'],[first,later,other],color=[PALETTE['green'],PALETTE['orange'],'#718096'])
    b.set(xlabel='Gate and up projections vs. rest',ylabel='Profile time (ms/step)')
    save(fig,'baseline')


if __name__=='__main__':
    baseline()
