from ctypes import c_void_p
import torch
from fast import Fast, lib
from common import base, load, native, report, record

lib.merge8.argtypes = [c_void_p]*8
lib.fourtop.argtypes = [c_void_p]*6


class Dispatch(Fast):
    def __init__(self, model, n, integer_weights, scales, mode, checked):
        super().__init__(model, 1, n)
        self.integer_weights = integer_weights
        self.scales = scales
        self.mode = mode
        self.tiled = mode != "dense"
        self.checked = checked
        self.dead = torch.zeros_like(self.log[:,0])
        self.graphs = {}
        if checked:
            self.history = torch.empty((124,8),device='cuda',dtype=torch.long)
            self.cursor = torch.zeros(1,device='cuda',dtype=torch.long)

    def project(self,h):
        if self.short:
            x = h[:,0].float()
            scale = x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
            q = (x/scale).round().clamp(-127,127).to(torch.int8)
            vals = torch.empty((4,384*8),device=h.device)
            token_ids = torch.empty_like(vals,dtype=torch.int32)
            rc = lib.fourtop(q.data_ptr(),self.integer_weights.data_ptr(),self.scales.data_ptr(),
                             vals.data_ptr(),token_ids.data_ptr(),torch.cuda.current_stream().cuda_stream)
            assert rc == 0
            if self.mode == "fused":
                draft = torch.empty((4,1),device=h.device,dtype=torch.long)
                assert h.is_contiguous()
                rc = lib.merge8(vals.data_ptr(),token_ids.data_ptr(),h.data_ptr(),
                                self.m.lm_head.weight.data_ptr(),draft.data_ptr(),None,None,
                                torch.cuda.current_stream().cuda_stream)
                assert rc == 0
            else:
                ids = token_ids.gather(-1,vals.topk(8,dim=-1).indices).long().sort(-1).values
                rows = self.m.lm_head.weight.index_select(0,ids.flatten()).reshape(4,8,-1)
                exact = (rows.float()*x[:,None,:]).sum(-1).bfloat16()
                draft = ids.gather(-1,exact.argmax(-1,keepdim=True))
            final = self.dead
        else:
            final,draft = super().project(h)
        if self.checked:
            receipt = torch.cat((self.p[:,0],torch.where(self.p>=0,draft,-1)[:,0]))
            self.history.index_copy_(0,self.cursor,receipt[None,:])
            self.cursor.add_(1)
        return final,draft

    def capture_routes(self):
        for short in (False, self.tiled):
            self.short = short
            self.tick()
        torch.cuda.synchronize()
        # -1 is a single idle tick. Other keys count idle ticks before verification.
        for key in (-1,0,1,2,3):
            routes = [self.tiled] if key == -1 else [self.tiled]*key+[False]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for self.short in routes:
                    done = self.tick()
                deepest = torch.where(self.p>=0,self.depth,-1).amax()
                signal = (done*5+deepest+1).int()
            self.graphs[key] = graph,signal

    def request(self,prompt,grouped,forced=False):
        self.reset(prompt,forced)
        if self.checked:
            self.cursor.zero_()
        deepest = 0
        self.ticks = self.reads = 0
        previous_done = 0
        while self.ticks < 124:
            assert 0 <= deepest <= 3
            key = 3-deepest if grouped else (0 if deepest==3 else -1)
            graph,signal = self.graphs[key]
            graph.replay()
            self.reads += 1
            self.ticks += max(key,0)+1
            done,depth_code = divmod(signal.item(),5)
            if grouped:
                assert done == previous_done+1
            if done == 31:
                return self.ids[:,:32]
            previous_done = done
            deepest = depth_code-1
        raise RuntimeError('wave exceeded 124 ticks')


@torch.inference_mode()
def run():
    assert torch.cuda.device_count()==1
    model = load()
    w = model.lm_head.weight
    scales = w.float().abs().amax(-1).clamp_min(1e-12)/127
    quant = (w.float()/scales[:,None]).round().clamp(-127,127).to(torch.int8).contiguous()
    reference = {}
    step=0
    for n,labels in [(8192,[f'{s}{i}_0' for s in ('train','validation') for i in range(4)]),
                     (512,[f'validation{i}_{j}' for i in range(4) for j in (1,2)])]:
        for mode in ("dense","gathered","fused"):
            for checked in (True,False):
                path=Dispatch(model,n,quant,scales,mode,checked)
                path.capture_routes()
                for label in labels:
                    trace=torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
                    prompt=trace['prompt'].cuda()
                    assert prompt.shape==(1,n)
                    ids,cache,logs=native(model,prompt,keep=True)
                    assert torch.equal(ids,trace['gen'])
                    for forced in ([False,True] if label in ('validation0_0','validation0_1') else [False]):
                        path.request(prompt,True,forced)
                        key=(label,forced)
                        if checked:
                            assert path.cursor.item()==path.ticks
                            history=path.history[:path.ticks].cpu()
                            if mode == "dense":
                                reference[key]=history
                            decisions_match=torch.equal(history,reference[key])
                        else:
                            decisions_match=None
                        audit=path.audit(ids,cache,logs)
                        row=dict(trace=label,mode=mode,checked=checked,grouped=True,
                                 forced=forced,host_reads=path.reads,live_match=decisions_match,**audit)
                        print(row,flush=True)
                        record('results',**row)
                        assert audit['ids_bad']==audit['logit_bad']==audit['kv_bad']==0
                        assert path.ticks==len(reference[key]) and decisions_match is not False
                        assert path.reads==31
                    del cache,logs
                del path
                torch.cuda.empty_cache()
                step+=1
                report(phase='audit',step=step,of=12)

if __name__=='__main__':
    run()
