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


def anchored_comparison(methods):
    import csv

    def read(path):
        with Path(path).open(newline="") as handle:
            return list(csv.DictReader(handle))

    use_style()
    timing = {(row["arm"], row["rank"]): float(row["median_ms_per_step"])
              for row in read("timing.csv")}
    labels = {"pca": "Input PCA", "weighted": "Output-weighted", "skeleton": "Skeleton"}
    fig, (projection, rollout) = plt.subplots(1, 2, figsize=(TEXT, 2.65), layout="constrained")
    for method, color in zip(methods, (PALETTE["blue"], PALETTE["orange"], PALETTE["green"])):
        local = read(f"projection-{method}.csv")
        quality = [row for row in read(f"quality-{method}.csv") if row["arm"] == "anchored"]
        ranks = [row["rank"] for row in quality]
        error = [np.median([float(row["relative_rms"]) for row in local
                            if row["split"] == "test" and row["arm"] == "anchored"
                            and row["rank"] == rank]) for rank in ranks]
        projection.plot([int(rank) for rank in ranks], error, "o-", color=color,
                        label=labels[method])
        rollout.plot([timing[method, rank] for rank in ranks],
                     [float(row["mean_kl"]) for row in quality], "o-", color=color)
    rollout.axvline(timing["dense", "0"], color="0.4", linestyle="--", label="Dense latency")
    projection.set(xlabel="Rank", ylabel="Median relative projection RMS")
    rollout.set(xlabel="Median decode time (ms/token)", ylabel="Mean next-token KL")
    projection.legend()
    rollout.legend()
    save(fig, "anchored-comparison")


def pass_comparison(schedules):
    import csv

    def rows(filename):
        with Path(filename).open(newline="") as handle:
            return list(csv.DictReader(handle))

    use_style()
    timing = {row["arm"]: float(row["median_ms_per_step"]) for row in rows("timing.csv")}
    names = ["dense", *schedules]
    quality = {}
    for schedule in schedules:
        for row in rows(f"quality-{schedule}.csv"):
            if row["arm"] == "dense":
                quality["dense"] = float(row["perplexity"])
            elif row["arm"] == "anchored":
                quality[schedule] = float(row["perplexity"])
    fig, (a,b) = plt.subplots(1,2,figsize=(TEXT,2.45),layout="constrained")
    colors = ["0.45", *[PALETTE["blue"]]*3, PALETTE["orange"]]
    labels = ["Dense","Pass 4","Pass 2","Pass 3","Passes 2–4"]
    a.barh(labels,[quality[name] for name in names],color=colors)
    a.set(xlabel="Validation perplexity")
    a.invert_yaxis()
    b.barh(labels,[timing[name] for name in names],color=colors)
    b.set(xlabel="Median decode time (ms/token)")
    b.invert_yaxis()
    b.tick_params(labelleft=False)
    save(fig, "pass-comparison")


def confirmation():
    import csv
    def read(name):
        with Path(name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    use_style()
    timing, quality = read("timing.csv"), read("quality.csv")
    fig, (a,b) = plt.subplots(1,2,figsize=(TEXT,2.5),layout="constrained")
    colors = ["0.45",PALETTE["green"],PALETTE["orange"]]
    for index,(arm,label) in enumerate((("dense","Dense"),("anchor","Reuse"),("anchored","Correction"))):
        ms = [float(row["median_ms_per_step"]) for row in timing if row["arm"]==arm]
        a.plot(range(len(ms)),ms,"o-",color=colors[index],label=label)
        score = next(float(row["perplexity"]) for row in quality if row["arm"]==arm)
        b.bar(index,score,color=colors[index])
    a.set(xticks=[0,1,2],xticklabels=["512 × 1","8192 × 1","512 × 4"],
          xlabel="Cached tokens × batch",ylabel="Median decode time (ms/step)")
    b.set(xticks=[0,1,2],xticklabels=["Dense","Reuse","Correction"],ylabel="Holdout perplexity")
    a.legend()
    save(fig,"confirmation")
