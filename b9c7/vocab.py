from fast import Fast
from common import base, load, native, record, report
import torch


class Vocabulary(Fast):
    size = 8192
    def __init__(self, model):
        super().__init__(model, 1, 8192)
        weight = model.lm_head.weight
        self.index = torch.arange(self.size, device='cuda')
        self.rows = weight[:self.size].clone()
        self.dead = torch.zeros_like(self.log[:,0])
        self.graphs = {}

    def prepare(self, prompt, packed):
        counts = torch.bincount(prompt.flatten(), minlength=self.m.lm_head.weight.size(0))
        ranks = torch.argsort(counts, descending=True, stable=True)
        self.index.copy_(ranks[:self.size].sort().values)
        if packed:
            torch.index_select(self.m.lm_head.weight, 0, self.index, out=self.rows)

    def project(self,h):
        if self.route == 'full':
            final, draft = super().project(h)
        else:
            if self.route == 'mask':
                selected = self.linear(h,self.m.lm_head.weight).index_select(-1,self.index)
            else:
                selected = self.linear(h,self.rows)
            final, draft = self.dead, self.index[selected.argmax(-1)]
        self.receipt = torch.cat((self.p[:,0],torch.where(self.p>=0,draft,-1)[:,0]))
        return final,draft

    def capture_routes(self):
        for route in ('full','mask','packed'):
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
        self.reset(prompt, forced)
        if mode != 'full':
            self.prepare(prompt, mode == 'packed')
        sequence = []
        verifier = False
        small = 0
        for _ in range(124):
            route = 'full' if verifier or mode == 'full' else mode
            small += route != 'full'
            graph,status = self.graphs[route]
            graph.replay()
            done,position,*receipt = status.tolist()
            sequence.append(receipt)
            verifier = position >= 0
            if done == 31:
                break
        assert done == 31
        self.ticks = len(sequence)
        row_bytes = self.m.lm_head.weight.shape[1]*2
        full_rows = self.m.lm_head.weight.shape[0]
        billed_small = small if mode=='packed' else 0
        pack_bytes = 2*self.size*row_bytes if mode=='packed' else 0
        payload = ((self.ticks-billed_small)*full_rows+billed_small*self.size)*row_bytes + pack_bytes
        return sequence,dict(idle_routes=small, pack_bytes=pack_bytes, head_weight_bytes=payload)


