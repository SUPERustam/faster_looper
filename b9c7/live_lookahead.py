from ctypes import c_void_p
import torch
from common import base, load, native, record, report
from dispatch import Dispatch, lib
from lookahead import plan, successors

lib.wave_status.argtypes = [c_void_p] * 4

START = (0, -1, -1, -1)


def compile_policy():
    routes = {}
    pending = {START}
    while pending:
        state = pending.pop()
        route = plan(state, 8, 1)
        routes[state] = route
        frontier = {state}
        for index, kind in enumerate(route):
            assert kind == 'D' or all(s[3] < 0 for s in frontier)
            if index < len(route)-1:
                assert all(s[3] != 30 for s in frontier)
            frontier = {end for s in frontier if s[3] != 30 for end in successors(s)}
        pending.update(frontier - routes.keys())
    assert len(routes) == 235 and len(set(routes.values())) == 12
    return routes


class Lookahead(Dispatch):
    def capture_library(self, policy):
        self.policy = policy
        assert self.p.shape == (4,1) and self.p.is_contiguous() and self.done.numel() == 1
        for self.short in (False, self.tiled):
            self.tick()
        torch.cuda.synchronize()
        for route in sorted(set(policy.values())):
            graph = torch.cuda.CUDAGraph()
            status = torch.empty((), device=self.p.device, dtype=torch.int32)
            with torch.cuda.graph(graph):
                for kind in route:
                    self.short = self.tiled and kind == 'I'
                    self.tick()
                rc = lib.wave_status(self.p.data_ptr(), self.done.data_ptr(), status.data_ptr(),
                                     torch.cuda.current_stream().cuda_stream)
                assert rc == 0
            self.graphs[route] = graph, status

    def request(self, prompt, forced=False):
        self.reset(prompt, forced)
        if self.checked:
            self.cursor.zero_()
        state = START
        self.ticks = self.reads = 0
        while self.ticks < 124:
            route = self.policy[state]
            graph, status = self.graphs[route]
            graph.replay()
            code = status.item()
            self.ticks += len(route)
            self.reads += 1
            if (code >> 20) == 31:
                return self.ids[:,:32]
            state = tuple(((code >> (5*i)) & 31)-1 for i in range(4))
            if state not in self.policy:
                raise RuntimeError(f"unreachable packed state {state} after {route}, word={code}, "
                                   f"live slots={self.p.flatten().tolist()}, commits={self.done.item()}")
        raise RuntimeError('wave exceeded tick budget')


@torch.inference_mode()
def run():
    assert torch.cuda.device_count() == 1
    model = load()
    w = model.lm_head.weight
    scales = w.float().abs().amax(-1).clamp_min(1e-12)/127
    quant = (w.float()/scales[:,None]).round().clamp(-127,127).to(torch.int8).contiguous()
    policy = compile_policy()
    step = 0
    for n,labels in [(8192,[f'{s}{i}_0' for s in ('train','validation') for i in range(4)]),
                     (512,[f'validation{i}_{j}' for i in range(4) for j in (1,2)])]:
        histories = {}
        for mode,checked in [('dense',True),('fused',True),('dense',False),('fused',False)]:
            path = Lookahead(model,n,quant,scales,mode,checked)
            path.capture_library(policy)
            for label in labels:
                trace = torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
                prompt = trace['prompt'].cuda()
                assert prompt.shape == (1,n)
                ids,cache,logits = native(model,prompt,keep=True)
                assert torch.equal(ids,trace['gen'])
                for forced in ([False,True] if label in ('validation0_0','validation0_1') else [False]):
                    path.request(prompt,forced)
                    key = (label,forced)
                    if checked:
                        history = path.history[:path.ticks].cpu()
                        assert path.cursor.item() == path.ticks
                        if mode == 'dense':
                            histories[key] = history
                        assert torch.equal(history,histories[key])
                        if not forced:
                            assert torch.equal(history[:,:4],trace['slots'])
                    states = histories[key][:,:4].tolist()
                    pos = reads = 0
                    while pos < len(states):
                        route = policy[tuple(states[pos])]
                        pos += len(route)
                        reads += 1
                    assert pos == len(states) == path.ticks and reads == path.reads
                    audit = path.audit(ids,cache,logits)
                    row = dict(trace=label,forced=forced,mode=mode,checked=checked,
                               host_reads=path.reads,expected_reads=reads,**audit)
                    print(row,flush=True)
                    record('results',**row)
                    assert audit['ids_bad']==audit['logit_bad']==audit['kv_bad']==0
                del cache,logits
            del path
            torch.cuda.empty_cache()
            step += 1
            report(phase='audit',step=step,of=8)


if __name__ == '__main__':
    run()
