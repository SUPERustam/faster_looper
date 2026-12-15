from fast import Fast
from common import load,native,report,record,base
from cobalt_unpack import pack,scores
import numpy as np
import torch


class Materialized(Fast):
    encoded=False

    def pack(self,cache):
        if not self.encoded:
            return super().pack(cache)
        self.words=0
        self.payload=0
        q=torch.ones(4,128,device='cuda',dtype=torch.bfloat16)
        for axis,arr in enumerate((cache.key_cache,cache.value_cache)):
            for layer in range(24):
                # Lay out each physical head's token tile with four pass streams.
                full=torch.stack([arr[layer+24*p][0] for p in range(4)],1)
                tiles=full.reshape(16,4,-1,1024).transpose(1,2).contiguous().view(torch.int16).reshape(-1,4,1024)
                blob,hdr=pack(tiles.cpu().numpy().view(np.uint16))
                rebuilt=torch.empty_like(tiles)
                scratch=torch.empty(len(tiles),4,8,device='cuda')
                scores[(len(tiles),)](tiles,blob,hdr,q,scratch,rebuilt,15,True,True)
                assert torch.equal(tiles,rebuilt)
                self.payload+=blob.numel()+4*hdr.numel()
                self.words+=tiles.numel()
                decoded=rebuilt.view(torch.bfloat16).reshape(16,-1,4,1024).transpose(1,2).reshape(16,4,self.n,128)
                self.kv[axis,layer,:,0,:self.n].copy_(decoded.permute(1,2,0,3))


@torch.inference_mode()
def run():
    assert torch.cuda.device_count()==1
    m=load()
    path=Materialized(m,1,8192)
    path.capture()
    for j,label in enumerate(('validation0_0','validation1_0')):
        t=torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
        x=t['prompt'].cuda()
        ids,cache,logits=native(m,x,keep=True)
        assert torch.equal(ids,t['gen'])
        for forced in ([False,True] if j==0 else [False]):
            for packed in (False,True):
                path.encoded=packed
                path(x,force=forced)
                result=path.audit(ids,cache,logits)
                row=dict(trace=label,packed=packed,forced=forced,**result)
                if packed:
                    row.update(prefix_words=path.words,stored_bytes=path.payload)
                record('results',**row)
                print(row)
        report(phase='audit',step=j+1,of=2)
run()
