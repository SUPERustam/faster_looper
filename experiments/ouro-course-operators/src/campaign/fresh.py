import hashlib,random
from data import articles,SPLITS
from ledger import read,write,DATA,OLD
def select(tok,partition=0):
    banned={p['article_sha256'] for s in read(OLD/'prompts.json').values() for p in s}
    need=32*(partition+1)
    result=[]
    for source in ('test','train'):
        f=DATA/f'{source}-00000-of-00001.parquet'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==SPLITS[source][1]
        consumed=0
        pool=[]
        for text in articles(DATA,source):
            digest=hashlib.sha256(text.encode()).hexdigest()
            if source=='test' and consumed<10000:
                consumed+=len(tok.encode(text,add_special_tokens=False,verbose=False))+1
                continue
            if digest not in banned:
                pool.append((digest,text))
                banned.add(digest)
        random.Random('Ouro-frozen-v1'+source).shuffle(pool)
        print('eligible excluding consumed',source,len(pool),'need',need)
        for digest,text in pool:
            ids=tok.encode(text,add_special_tokens=False,verbose=False)
            if len(ids)>=193:
                result.append(dict(article_sha256=digest,source=source,ids=ids))
            if len(result)>=need:break
        if len(result)>=need:break
    assert len(result)==need
    return result[32*partition:32*(partition+1)]
