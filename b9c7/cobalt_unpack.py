import os
import json
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def scores(R, B, H, Q, O, W, MASK:tl.constexpr, PACK:tl.constexpr, DUMP:tl.constexpr):
    tile = tl.program_id(0)
    x = tl.arange(0,1024)
    if PACK:
        base = tl.load(H + tile*8)
        compressed = tl.load(H + tile*8 + 1)
        if compressed:
            hi = tl.load(B + base + x).to(tl.uint16)
        else:
            hi = tl.full((1024,),0,tl.uint16)
    for i in tl.static_range(4):
        if MASK & (1 << i):
            if PACK:
                if compressed:
                    ptr = tl.load(H + tile*8 + 2+i)
                    low = tl.load(B + ptr + x).to(tl.uint16)
                    if i != 2:
                        flag = (tl.load(B + ptr+1024 + x//8).to(tl.int32) >> (x%8)) & 1
                        pos = tl.cumsum(flag,0)-1
                        lit = tl.load(B + ptr+1152 + pos, mask=flag!=0,other=0)
                        upper = tl.where(flag!=0,lit.to(tl.uint16),hi)
                    else:
                        upper = hi
                    word = (upper << 8) | low
                else:
                    addr = base + (i*1024+x)*2
                    word = (tl.load(B+addr+1).to(tl.uint16)<<8) | tl.load(B+addr).to(tl.uint16)
            else:
                word = tl.load(R + (tile*4+i)*1024+x).to(tl.uint16)
            word = word.to(tl.uint16)
            if DUMP:
                tl.store(W + (tile*4+i)*1024+x,word.to(tl.int16,bitcast=True))
            z = word.to(tl.bfloat16,bitcast=True).to(tl.float32)
            q = tl.load(Q+i*128+x%128).to(tl.float32)
            dots = tl.sum(tl.reshape(z*q,(8,128)),1)
            tl.store(O + (tile*4+i)*8+tl.arange(0,8),dots)


def pack(raw):
    headers = np.zeros((len(raw),8),np.int32)
    blob = bytearray()
    for t,words in enumerate(raw):
        hi = (words>>8).astype(np.uint8)
        body = bytearray(hi[2].tobytes())
        base = len(blob)
        headers[t,0] = base
        for i in range(4):
            headers[t,2+i] = base+len(body)
            body.extend(words[i].astype(np.uint8).tobytes())
            if i != 2:
                changed = hi[i]!=hi[2]
                body.extend(np.packbits(changed,bitorder='little').tobytes())
                body.extend(hi[i][changed].tobytes())
            body.extend(bytes((-len(body))%32))
        if len(body)<words.nbytes:
            headers[t,1] = 1
            blob.extend(body)
        else:
            blob.extend(words.tobytes())
    return torch.from_numpy(np.frombuffer(blob,np.uint8)).cuda(),torch.from_numpy(headers).cuda()


