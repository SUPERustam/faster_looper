"""Streaming, disjoint rows. Discard article remainders only at split boundaries."""
import hashlib, random
import torch
from data import articles
from ledger import DATA

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def select(tok,split,sizes,seed,exclude=()):
    # The same article can supply disjoint windows within a split. Keep offsets.
    assert split in ('train','validation','test')
    data=list(articles(DATA,split))
    random.Random(str(seed)+'/'+split).shuffle(data)
    used=set(exclude)
    pool=[]; sources=[]; offset=0
    count=sum(b*(c+33)*groups for b,c,groups in sizes)
    for article in data:
        digest=sha(article.encode())
        if digest in used:continue
        used.add(digest)
        seq=tok.encode(article, add_special_tokens=False, verbose=False)
        sources.append([digest,len(pool),len(seq)])
        pool.extend(seq+[tok.eos_token_id])
        if len(pool)>=count:break
    assert len(pool)>=count,(split,len(pool),count)
    ids=torch.tensor(pool[:count],dtype=torch.int64)
    parts={}; manifest=[]
    for b,c,groups in sizes:
        length=b*groups*(c+33)
        t=ids[offset:offset+length].view(groups,b,c+33)
        parts[b,c]=t
        manifest.append(dict(batch=b,context=c,groups=groups,offset=offset,
                             hashes=[sha(r.numpy().tobytes()) for r in t.flatten(0,1)]))
        offset+=length
    return parts,dict(split=split,seed=seed,articles=sources,ranges=manifest,token_count=count)

def kv_stats(aa,bb):
    ak=aa.key_cache+aa.value_cache
    bk=bb.key_cache+bb.value_cache
    assert len(ak)==len(bk)==192 and all(x.shape==y.shape for x,y in zip(ak,bk))
    # Bitwise comparison catches signed zero as well as ordinary numeric error.
    words=torch.stack([(x.view(torch.int16)!=y.view(torch.int16)).sum() for x,y in zip(ak,bk)]).sum().item()
    mx=torch.stack([(x-y).abs().max() for x,y in zip(ak,bk)]).max().item() if words else 0.
    return dict(words=words,max_abs=mx,total=sum(x.numel() for x in ak))
