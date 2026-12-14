"""Test whether two previous loop updates span Ouro's fourth update."""
import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import median

import numpy as np
import torch

from data import articles
from forward_benchmark import CASES, write_csv
from ouro import dense_depth, forward, load_model
from pilot import open_run, prefill, timed_replay


def extract(model, prompts, context, steps, path):
    with torch.inference_mode():
        blocks = []
        for i in range(0, len(prompts), 8):
            ids = torch.tensor([p["ids"] for p in prompts[i:i+8]], device="cuda")
            cache = prefill(model, ids[:, :context])
            states = []
            for t in range(context, context+steps):
                _, h, _ = model.model(input_ids=ids[:, t:t+1], past_key_values=cache, use_cache=True)
                states.append(torch.stack([x[:,0] for x in h], dim=1).cpu())
            blocks.append(torch.stack(states,dim=1))
        hidden = torch.cat(blocks)
        torch.save(hidden, path)
        return hidden


def directions(h):
    x1, x2, x3, x4 = h.double().unbind(-2)
    return torch.stack((x2-x1, x3-x2),dim=-1), x4-x3


def qr_fit(a, y):
    # The reduced R is only 2x2. Its SVD handles rank-deficient directions.
    q, r = torch.linalg.qr(a, mode="reduced")
    u, s, vh = torch.linalg.svd(r, full_matrices=False)
    keep = s > s[..., :1] * 1e-10
    rhs = u.mT @ (q.mT @ y.unsqueeze(-1))
    coef = (vh.mT @ (torch.where(keep,1/s,0.).unsqueeze(-1)*rhs)).squeeze(-1)
    return coef, s


def score(model, hidden, prompts, context, names, fixed, fixed1):
    stats = {name:[] for name in names}
    geom, details = [], []
    for i in range(0,len(prompts),8):
        h = hidden[i:i+8].cuda()
        a, y = directions(h)
        h3, h4 = h[:,:,2], h[:,:,3]
        coef, singular = qr_fit(a, y)
        last = a[...,1]
        one = (last*y).sum(-1)/last.square().sum(-1).clamp_min(1e-30)
        updates = {"oracle2":(a@coef.unsqueeze(-1)).squeeze(-1), "oracle1":one[...,None]*last,
                   "frozen2":a@fixed, "frozen1":fixed1*last}
        preds = {"dense3":h3,"dense4":h4}
        preds.update({name:(h3.double()+dx).to(h.dtype) for name,dx in updates.items()})
        cos = torch.nn.functional.cosine_similarity(a[...,0],last,dim=-1).abs()
        targets = torch.tensor([p["ids"][context+1:context+h.shape[1]+1] for p in prompts[i:i+8]],device="cuda")
        ref_l = []
        for t in range(h.shape[1]):
            ref_l.append(model.lm_head(h4[:,t:t+1].contiguous()).float().squeeze(1))
        for name in names:
            guess = preds[name]
            sums = torch.zeros((len(h),3),device=h.device,dtype=torch.float64)
            for t, ref in enumerate(ref_l):
                logits = ref if name=="dense4" else model.lm_head(guess[:,t:t+1].contiguous()).float().squeeze(1)
                nll = -logits.log_softmax(-1).gather(-1,targets[:,t,None]).squeeze(-1)
                best = logits.argmax(-1)
                sums += torch.stack((nll,best==targets[:,t],best==ref.argmax(-1)),dim=-1)
            err = (guess.double()-h4.double()).square().sum((-1,-2))
            signal = y.square().sum((-1,-2))
            for j,values in enumerate(sums.cpu().tolist()):
                stats[name].append(dict(method=name,article=prompts[i+j]["article_sha256"],tokens=h.shape[1],
                                        nll=values[0],correct=int(values[1]),agree=int(values[2]),
                                        hidden_sq_error=err[j].item(),update_sq_norm=signal[j].item()))
        ratios = (y-updates["oracle2"]).square().sum(-1) / y.square().sum(-1).clamp_min(1e-30)
        vals = torch.stack((cos,singular[...,0]/singular[...,1].clamp_min(1e-30),coef[...,0],coef[...,1],
                            1-ratios),dim=-1).cpu().tolist()
        for j,article in enumerate(vals):
            for t,v in enumerate(article):
                geom.append(dict(article=prompts[i+j]["article_sha256"],step=t,abs_cos=v[0],
                                 condition=v[1],coef1=v[2],coef2=v[3],explained=v[4]))
    for name in names:
        rows = stats[name]
        n=sum(r["tokens"] for r in rows)
        details.append(dict(method=name,tokens=n,perplexity=math.exp(sum(r["nll"] for r in rows)/n),
                            accuracy=sum(r["correct"] for r in rows)/n,agreement=sum(r["agree"] for r in rows)/n,
                            relative_update_error=math.sqrt(sum(r["hidden_sq_error"] for r in rows)/
                                                            sum(r["update_sq_norm"] for r in rows))))
    return details,[r for rows in stats.values() for r in rows],geom


class FrozenDecode:
    def __init__(self,model,coef):
        self.model = model
        self.coef = coef

    def decode(self, ids, cache):
        _, (a,b,c), _ = self.model.model(input_ids=ids,past_key_values=cache,use_cache=True)
        pred = c.float() + self.coef[0]*(b.float()-a.float()) + self.coef[1]*(c.float()-b.float())
        return self.model.lm_head(pred.to(c.dtype))


def timed(model, tokenizer, args, coef):
    corpus = []
    steps = 32
    for article in articles(args.data, "test"):
        corpus.extend(tokenizer.encode(article,add_special_tokens=False,verbose=False))
        corpus.append(tokenizer.eos_token_id)
        if len(corpus)>=max(b*(c+steps) for b,c in CASES):
            break
    raw, summary = [], []
    rng = random.Random(13)
    for batch,ctx in CASES:
        ids = torch.tensor(corpus[:batch*(ctx+steps)],device="cuda").reshape(batch,-1)
        modes = ["dense4","dense3","frozen"]
        orders=[rng.sample(modes,3)]
        for _ in range(3):
            order=rng.sample(modes,3)
            orders.extend([order,order[::-1]])
        for repeat,order in enumerate(orders,-1):
            for name in order:
                depth=4 if name=="dense4" else 3
                with dense_depth(model,depth):
                    _,ms,peak=timed_replay(model,ids,ctx,steps,depth,
                                           FrozenDecode(model,coef) if name=="frozen" else None,"cuda")
                if repeat>=0:
                    raw.append(dict(batch=batch,context=ctx,method=name,repeat=repeat,ms=ms,peak_mib=peak))
        case=[r for r in raw if (r["batch"],r["context"])==(batch,ctx)]
        base={r["repeat"]:median(r["ms"]) for r in case if r["method"]=="dense4"}
        for name in modes:
            group=[r for r in case if r["method"]==name]
            pct=[100*(median(r["ms"])/base[r["repeat"]]-1) for r in group]
            draws=np.median(np.random.default_rng(42).choice(pct,(10000,len(pct))),axis=1)
            summary.append(dict(batch=batch,context=ctx,method=name,median_ms=median(x for r in group for x in r["ms"]),
                                vs_dense4_pct=median(pct),ci_low=np.quantile(draws,.025),ci_high=np.quantile(draws,.975)))
    (args.out/"timing-raw.json").write_text(json.dumps(raw))
    write_csv(args.out/"timing.csv",summary)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","out","states","data"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path("/tmp/Ouro-1.4B"))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    args.states.mkdir(exist_ok=False,parents=True)
    model,tok=load_model(args.model,"cuda",torch.bfloat16)
    meta=open_run(args.run)
    prompts=json.loads((args.run/"prompts.json").read_text())
    context,steps=meta["context"],meta["steps"]
    summaries,articles_out,geometry=[],[],[]
    for split in ("calibration","validation","test"):
        rows=prompts[split][:32]
        h=extract(model,rows,context,steps,args.states/f"{split}.pt")
        if split=="calibration":
            a,y=directions(h.cuda())
            a=a.reshape(-1,2)
            y=y.reshape(-1)
            fixed,_=qr_fit(a,y)
            fixed1=(a[:,1]*y).sum()/a[:,1].square().sum()
            del a,y
            continue
        scores,per,geom=score(model,h,rows,context,["dense3","dense4","oracle1","oracle2","frozen1","frozen2"],fixed,fixed1)
        summaries.extend(dict(split=split,**r) for r in scores)
        articles_out.extend(dict(split=split,**r) for r in per)
        geometry.extend(dict(split=split,**r) for r in geom)
        if split=="validation":
            win=min((r for r in scores if r["method"].startswith("frozen")),key=lambda r:r["perplexity"])
            chosen=win["method"]
            improved=win["perplexity"]<scores[0]["perplexity"]
        print(split,scores,flush=True)
    write_csv(args.out/"scores.csv",summaries)
    write_csv(args.out/"articles.csv",articles_out)
    write_csv(args.out/"geometry.csv",geometry)
    coefs=fixed.tolist() if chosen=="frozen2" else [0.,fixed1.item()]
    info=dict(calibration_articles=32,validation_articles=32,test_articles=32,steps=steps,context=context,
              frozen2=fixed.tolist(),frozen1=fixed1.item(),validation_choice=chosen,validation_improved=improved)
    (args.out/"settings.json").write_text(json.dumps(info,indent=2))
    if improved:
        # Compare actual three-pass caches against the identical prefixes of a four-pass cache.
        predictor=FrozenDecode(model,coefs)
        correct=total=nll=0.
        with dense_depth(model,3):
            for i in range(0,len(rows),8):
                ids=torch.tensor([r["ids"] for r in rows[i:i+8]],device="cuda")
                cache=prefill(model,ids[:,:context],3)
                for t in range(context,context+steps):
                    logits=predictor.decode(ids[:,t:t+1],cache)[:,0].float()
                    target=ids[:,t+1]
                    nll-=logits.log_softmax(-1).gather(-1,target[:,None]).double().sum().item()
                    correct+=(logits.argmax(-1)==target).sum().item()
                    total+=len(ids)
        (args.out/"three-pass-replay.json").write_text(json.dumps(dict(method=chosen,tokens=total,
                            perplexity=math.exp(nll/total),accuracy=correct/total),indent=2))
        timed(model,tok,args,coefs)


if __name__=="__main__":
    main()
