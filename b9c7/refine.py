from fast import Fast, lib
from ctypes import c_void_p
from common import base, load, native, record, report
import torch


lib.merge8.argtypes = [c_void_p] * 8
lib.fourtop.argtypes = [c_void_p] * 6


class Refine(Fast):
    def __init__(self, model, n, quant, scales):
        super().__init__(model, 1, n)
        self.quant, self.scales = quant, scales
        self.dead = torch.zeros_like(self.log[:,0])
        self.graphs = {}
        self.row_major = quant.T.contiguous()
        self.bad_scores = torch.zeros((),device='cuda',dtype=torch.long)
        self.counts = torch.zeros(4,device="cuda",dtype=torch.long)
        assert self.row_major.shape == (49152,2048)

    def project(self,h):
        w = self.m.lm_head.weight
        if self.route == 'full':
            final, draft = super().project(h)
        else:
            x = h[:,0].float()
            scale = x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
            q = (x/scale).round().clamp(-127,127).to(torch.int8)
            # The positive per-input scale is common to all candidates.
            stream = torch.cuda.current_stream().cuda_stream
            values = torch.empty((4,384*8),device=h.device,dtype=torch.float32)
            token_ids = torch.empty_like(values,dtype=torch.int32)
            assert lib.fourtop(q.data_ptr(),self.row_major.data_ptr(),self.scales.data_ptr(),
                               values.data_ptr(),token_ids.data_ptr(),stream) == 0
            if self.route in ('reference','audit'):
                best = values.topk(8,dim=-1)
                ids = token_ids.gather(-1,best.indices).long().sort(-1).values
                rows = w.index_select(0,ids.flatten()).reshape(4,8,-1)
                exact = (rows.float()*x[:,None,:]).sum(-1).bfloat16()
                expected = ids.gather(-1,exact.argmax(-1,keepdim=True))
            if self.route == 'reference':
                draft = expected
            else:
                draft = torch.empty((4,1),device=h.device,dtype=torch.long)
                checking = self.route == 'audit'
                if checking:
                    out_ids = torch.empty((4,8),device=h.device,dtype=torch.int32)
                    out_vals = torch.empty_like(out_ids,dtype=torch.bfloat16)
                assert h.is_contiguous()
                assert lib.merge8(values.data_ptr(),token_ids.data_ptr(),h.data_ptr(),w.data_ptr(),
                                  draft.data_ptr(),out_ids.data_ptr() if checking else None,
                                  out_vals.data_ptr() if checking else None,stream) == 0
                if checking:
                    sorted_ids, order = out_ids.sort(-1)
                    same = sorted_ids == ids
                    live = self.p >= 0
                    mismatch = out_vals.gather(-1,order).view(torch.int16) != exact.view(torch.int16)
                    self.bad_scores.add_((mismatch & same & live).sum())
                    self.counts.add_(torch.stack((live.sum(), (live & ~same.all(-1,keepdim=True)).sum(),
                                                  (live & same).sum(), (live & (draft!=expected)).sum())))
            final = self.dead
        self.receipt = torch.cat((self.p[:,0],torch.where(self.p>=0,draft,-1)[:,0]))
        return final,draft

    def capture_routes(self):
        for route in ('full','reference','fused','audit'):
            self.route = route
            for _ in range(2):
                self.tick()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                done = self.tick()
                status = torch.cat((done.view(1),self.p[3],self.receipt))
            self.graphs[route] = graph,status

    def replay(self, prompt, mode, forced):
        self.reset(prompt,forced)
        self.bad_scores.zero_()
        self.counts.zero_()
        verifier = False
        sequence = []
        idle = 0
        for _ in range(124):
            route = 'full' if verifier else mode
            idle += not verifier
            graph,status = self.graphs[route]
            graph.replay()
            done,pos,*receipt = status.tolist()
            sequence.append(receipt)
            verifier = pos >= 0
            if done == 31:
                break
        assert done == 31
        self.ticks = len(sequence)
        w = self.m.lm_head.weight
        full = w.numel()*w.element_size()
        coarse = self.quant.numel()+self.scales.numel()*self.scales.element_size()
        idle_bytes = full if mode=='full' else coarse+4*8*w.size(1)*w.element_size()
        if mode=='audit':
            idle_bytes += 4*8*w.size(1)*w.element_size()
        return sequence,idle,(self.ticks-idle)*full+idle*idle_bytes


@torch.inference_mode()
def run():
    assert torch.cuda.device_count()==1
    model = load()
    w = model.lm_head.weight
    scales = w.float().abs().amax(-1).clamp_min(1e-12)/127
    quant = (w.float()/scales[:,None]).round().clamp(-127,127).to(torch.int8).T.contiguous()
    for n,labels in [(8192,[f'{s}{i}_0' for s in ('train','validation') for i in range(4)]),
                     (512,[f'validation{i}_{j}' for i in range(4) for j in (1,2)])]:
        path = Refine(model,n,quant,scales)
        path.capture_routes()
        for step,label in enumerate(labels,1):
            trace = torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
            prompt = trace['prompt'].cuda()
            assert prompt.shape == (1,n)
            ids,cache,logs = native(model,prompt,keep=True)
            assert torch.equal(ids,trace['gen'])
            for forced in ([False,True] if label in ('validation0_0','validation0_1') else [False]):
                for mode in ('full','reference','fused','audit'):
                    seq,idle,weight_bytes = path.replay(prompt,mode,forced)
                    if mode=='full':
                        full_seq=seq
                    if mode=='reference':
                        reference_seq=seq
                    audit = path.audit(ids,cache,logs)
                    row = dict(trace=label,forced=forced,mode=mode,idle=idle,
                               full_match=seq==full_seq,reference_match=seq==reference_seq if mode in ('fused','audit') else None,
                               live_comparison_counts=path.counts.tolist(),
                               candidate_values=idle*4*8 if mode=='audit' else 0,
                               score_bad=int(path.bad_scores.item()),
                               head_weight_bytes=weight_bytes,**audit)
                    print(row,flush=True)
                    record('results',**row)
                    assert audit['ids_bad']==audit['logit_bad']==audit['kv_bad']==0
            del cache,logs
            report(phase='audit',step=step+(8 if n==512 else 0),of=16)
        del path
run()
