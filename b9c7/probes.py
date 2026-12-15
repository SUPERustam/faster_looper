from vocab import Vocabulary
from common import base, load, native, record, report
import torch


class ProbeVocabulary(Vocabulary):
    def reset(self, prompt, force):
        self.samples = []
        if self.selector == 'lexical':
            return super().reset(prompt, force)
        calls = 0

        def sample(module, inputs, hidden):
            nonlocal calls
            calls += 1
            keep = calls < 4 if self.selector == 'recurrent' else calls == 4
            if keep:
                count = 16 if self.selector == 'recurrent' else 48
                # Uniform coverage of the final 512 prompt tokens, including the last.
                indices = torch.linspace(hidden.size(1)-512, hidden.size(1)-1,
                                         count, device=hidden.device).round().long()
                self.samples.append(hidden[0].index_select(0, indices))

        hook = self.m.model.norm.register_forward_hook(sample)
        try:
            super().reset(prompt, force)
        finally:
            hook.remove()
        assert calls == 4 and sum(s.size(0) for s in self.samples) == 48

    def prepare(self, prompt, packed):
        if self.selector == 'lexical':
            return super().prepare(prompt, packed)
        states = torch.cat(self.samples)
        scores = self.linear(states, self.m.lm_head.weight)
        priority = scores.float().log_softmax(-1).amax(0)
        # Keep every observed prompt ID. Rank remaining IDs by best log probability
        # across probes; stable sorting uses the smaller ID for ties.
        priority[prompt.flatten()] = torch.inf
        order = torch.argsort(priority, descending=True, stable=True)
        self.index.copy_(order[:self.size].sort().values)
        if packed:
            torch.index_select(self.m.lm_head.weight, 0, self.index, out=self.rows)


@torch.inference_mode()
def run():
    assert torch.cuda.device_count() == 1
    model = load()
    path = ProbeVocabulary(model)
    path.capture_routes()
    arms = [('lexical','full'), ('lexical','packed'), ('final','packed'),
            ('recurrent','mask'), ('recurrent','packed')]
    labels = [f'{s}{i}_0' for s in ('train','validation') for i in range(4)]
    for step,label in enumerate(labels,1):
        trace = torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
        prompt = trace['prompt'].cuda()
        assert prompt.shape == (1,8192)
        ids,cache,logs = native(model,prompt,keep=True)
        assert torch.equal(ids,trace['gen'])
        for forced in ([False, True] if label=='validation0_0' else [False]):
            for selector,mode in arms:
                path.selector = selector
                sequence,traffic = path.replay(prompt,mode,forced)
                if selector == 'recurrent' and mode == 'mask':
                    masked = sequence
                    masked_ids = path.index.clone()
                match = None
                if selector == 'recurrent' and mode == 'packed':
                    match = sequence == masked and torch.equal(masked_ids,path.index)
                probe_weight = model.lm_head.weight.numel()*2 if selector!='lexical' else 0
                audit = path.audit(ids,cache,logs)
                row = dict(trace=label,forced=forced,selector=selector,mode=mode,
                           masked_schedule_match=match,probe_weight_bytes=probe_weight,
                           total_head_bytes=traffic['head_weight_bytes']+probe_weight,**traffic,**audit)
                print(row,flush=True)
                record('results',**row)
                assert audit['ids_bad']==audit['logit_bad']==audit['kv_bad']==0
        del cache,logs
        report(phase='audit',step=step,of=8)

run()
