from crew import *
from crew import _promote
lib.advance.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*17

class Controller:
    def setup(self):
        self.route=torch.zeros((3,self.b),dtype=torch.long,device='cuda')
        self.short=torch.zeros((4,self.b,self.w,48,self.w),dtype=torch.int32,device='cuda')
        if self.w==1:
            self.force_second=torch.full_like(self.done,-1)
            self.first_swap=torch.zeros_like(self.done)
            self.no_swaps=torch.zeros_like(self.done)
    def advance(self,h,p,tok,loc,good):
        logits=self.linear(h,self.m.lm_head.weight)
        assert logits.is_contiguous() and logits.dtype==torch.bfloat16 and h.is_contiguous()
        args=[self.short,h,logits,p,tok,self.ids,self.log,self.done,self.teach,self.recover,self.override,self.force_second,
              self.swaps if self.w>1 else self.no_swaps,self.first_swap,self.route,self.h]
        assert all(t.is_contiguous() for t in args)
        rc=lib.advance(self.b,self.w,*(t.data_ptr() for t in args),torch.cuda.current_stream().cuda_stream)
        assert rc==0,rc
        if self.w>1:
            _promote[(2*24*4*self.b,)](self.hist,self.backup,*self.route.unbind(0),self.b,self.w,num_warps=4)
        self.recover.zero_()
        return self.done.min()
class ControlledSolo(Controller,Solo):
    def __init__(self,m,b,n):
        super().__init__(m,b,n)
        self.w=1;self.setup()
class Ordered(Controller,Crew):
    def __init__(self,m,b,n,w,share=True,native_layout=True):
        super().__init__(m,b,n,w,share)
        self.setup()
        if native_layout==-1:self.part.layout=-w
        elif native_layout:
            self.part.layout=w
            self.kv=self.kv.view(2,24,4,b,n,16,128)
            r=torch.arange(b*4*16,device='cuda',dtype=torch.int32)
            ix=r//16*(n*16)+r%16
            self.part.map=ix if share else ix.repeat_interleave(w)
    def pack(self,c):
        if self.part.layout<=0:return super().pack(c)
        for i,arr in enumerate([c.key_cache,c.value_cache]):
            for k,t in enumerate(arr):
                self.kv[i,k%24,k//24].copy_(t.transpose(1,2))
    def audit(self,ids,c,logs):
        if self.part.layout<=0:return super().audit(ids,c,logs)
        tmp=self.kv
        self.kv=tmp.transpose(-3,-2)
        try:return super().audit(ids,c,logs)
        finally:self.kv=tmp

