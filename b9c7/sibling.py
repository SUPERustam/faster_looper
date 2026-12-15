from fast import *
import flash_attn
assert flash_attn.__version__.startswith('2.8.3')
kern=ctypes.CDLL('/tmp/b9c7/'+out.name+'_sib.so')
kern.sibling.argtypes=[ctypes.c_void_p]*12+[ctypes.c_int]*5+[ctypes.c_void_p]
assert kern.prepare()==0
class Partials:
    layout=0
    def __init__(self,b,n,w,share=True):
        self.b=b;self.n=n;self.w=w;self.share=share
        self.width=w if share else 1
        self.rows=b*4*16*w;self.sp=splits(b,n+1)
        self.acc=torch.empty((self.sp,self.rows,128),device='cuda')
        self.stats=torch.empty((self.sp,self.rows),device='cuda')
        self.lse=torch.empty((self.rows,),device='cuda')
        self.map=torch.arange(b*4*16,device='cuda',dtype=torch.int32).repeat_interleave(w) if not share else None
    def lengths(self,lens):
        # lens is a vector of counts of private KV rows per physical pass.
        keep=lens.flatten()[:,None]
        self.head_lens=torch.where(keep>0,self.n,1).expand(-1,16 if self.share else 16*self.w).contiguous().view(-1).int()
        self.tail_lens=keep.clamp_min(1).expand(-1,16*self.w).contiguous().view(-1).int()
    def __call__(self,q,k,v,kt,vt):
        o=torch.empty_like(q)
        args=[q,k,v,kt,vt,o,self.acc,self.lse,self.stats,self.head_lens,self.tail_lens,self.map]
        assert all(t.is_contiguous() for t in args if t is not None)
        assert k.numel()==self.rows//self.w*self.n*128 and v.shape==k.shape and kt.numel()==self.rows*32*128 and vt.shape==kt.shape
        assert q.numel()==self.rows*128 and q.dtype==k.dtype==v.dtype==kt.dtype==vt.dtype==torch.bfloat16
        code=kern.sibling(*(t.data_ptr() if t is not None else None for t in args),self.rows,self.width,self.n,self.sp,self.layout,torch.cuda.current_stream().cuda_stream)
        assert code==0,code
        return o
