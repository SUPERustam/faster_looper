import json
import os
from pathlib import Path
import torch

out = Path(os.environ['OUT'])
root = out.parent/'traces'
modes = ('staggered','aligned','reverse','same_pass','same_head','content','sharp_content','address')

def measure(trace, layer):
    prompt = trace['prompt'][0]
    target = trace['gen'][0,1:]
    labels = prompt[1:]
    vocab, inverse = labels.unique(sorted=True, return_inverse=True)
    assert len(target) == 31 and trace['q'].shape[:3] == (48,4,31)
    pair = 2*layer

    def scores(head, stage):
        q = trace['q'][head,stage].float()
        k = trace['k'][head,stage,:len(prompt)].float()
        return q @ k.T * (q.size(-1)**-0.5)

    prior = scores(pair,0)
    current = scores(pair,1)
    peer = scores(pair+1,1)
    def predict(logits, positions):
        weights = logits.softmax(-1)
        mass = weights.new_zeros((len(target),len(vocab)))
        mass.scatter_add_(1,positions.expand_as(weights),weights)
        return vocab[mass.argmax(1)]
    # All position pairs are inside the observed prompt. No boundary wrap.
    address = prior[:,:-1]
    content = current[:,1:]
    joint = address + content
    variants = (joint, address + current[:,:-1], current[:,:-1] + prior[:,1:],
                peer[:,:-1] + content, current[:,:-1] + content,
                content, 2*content, address)
    return {name:predict(logits,inverse) for name,logits in zip(modes,variants)} | {
                'shifted':predict(joint,inverse.roll(29))}

def load(path):
    return torch.load(path, weights_only=True, mmap=True, map_location='cpu')

train = sorted(root.glob('train*.pt'))
valid = sorted(root.glob('validation*.pt'))
assert (len(train),len(valid)) == (4,12)
hits = {key:torch.zeros(24,dtype=torch.long) for key in modes}
with (out/'results.jsonl').open('x') as dest:
    for step,p in enumerate(train,1):
        trace = load(p)
        for layer in range(24):
            preds = measure(trace,layer)
            for name in modes:
                hits[name][layer] += (preds[name]==trace['gen'][0,1:]).sum()
        print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=16)))
    chosen = {name:int(values.argmax()) for name,values in hits.items()}
    row = dict(chosen=chosen,train_layer_hits={name:v.tolist() for name,v in hits.items()})
    print(json.dumps(row),file=dest,flush=True)
    print(json.dumps(row))
    for step,p in enumerate(valid,5):
        trace = load(p)
        target = trace['gen'][0,1:]
        labels = trace['prompt'][0,1:]
        by_layer = {layer:measure(trace,layer) for layer in set(chosen.values())}
        pred = {name:by_layer[layer][name] for name,layer in chosen.items()}
        pred['shifted'] = by_layer[chosen['staggered']]['shifted']
        pred['same_layer_content'] = by_layer[chosen['staggered']]['content']
        freq = labels.bincount().argmax()
        pred['frequency'] = freq.expand_as(target)
        previous = trace['prompt'][0,:-1]
        bigram = []
        for word in trace['gen'][0,:-1]:
            successors = labels[previous==word]
            bigram.append(successors.bincount().argmax() if len(successors) else freq)
        pred['bigram'] = torch.stack(bigram)
        row = dict(trace=p.stem,eligible=len(target),copyable=int(torch.isin(target,labels).sum()),
                   correct={name:(values==target).int().tolist() for name,values in pred.items()})
        print(json.dumps(row),file=dest,flush=True)
        print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=16)))
