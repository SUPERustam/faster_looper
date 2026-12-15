from fast import Fast
from common import base, load, native, record, report
import torch


class DifferenceDraft(Fast):
    def __init__(self, model, n):
        super().__init__(model, 1, n)
        self.previous = torch.zeros((2, 1, 49152), device='cuda', dtype=torch.bfloat16)
        self.scale = torch.zeros((), device='cuda')

    def reset(self, prompt, force):
        self.previous.zero_()
        super().reset(prompt, force)

    def draft_ids(self, logits):
        # A row reaches the next pass one tick later with the same token prefix.
        # Discarded rows have p=-1 and cannot contribute a draft to recovery.
        current = logits[1:3].float()
        extrapolated = current + self.scale * (current - self.previous.float())
        self.previous.copy_(logits[:2])
        return torch.cat((logits[:1].argmax(-1), extrapolated.argmax(-1),
                          logits[3:].argmax(-1)))


@torch.inference_mode()
def run():
    assert torch.cuda.device_count() == 1
    model = load()
    path = DifferenceDraft(model, 8192)
    path.capture()
    ticks = {0.: 0, 0.5: 0, 1.: 0}
    chosen = None
    for step in range(8):
        training = step < 4
        if step == 4:
            chosen = min((0.5, 1.), key=lambda scale: (ticks[scale], scale))
            print(dict(train_ticks=ticks, chosen=chosen))
        label = ('train' if training else 'validation') + str(step % 4) + '_0'
        trace = torch.load(base/'traces'/(label+'.pt'), mmap=True, weights_only=True)
        prompt = trace['prompt'].cuda()
        assert prompt.shape == (1,8192)
        ids, cache, logs = native(model, prompt, keep=True)
        assert torch.equal(ids, trace['gen'])
        scales = list(ticks) if training else [0., chosen]
        for forced in ([False, True] if step == 4 else [False]):
            for scale in scales:
                path.scale.fill_(scale)
                path(prompt, force=forced)
                result = path.audit(ids, cache, logs)
                row = dict(trace=label, scale=scale, forced=forced, **result)
                record('results', **row)
                print(row, flush=True)
                assert result['ids_bad']==result['logit_bad']==result['kv_bad']==0
                if training:
                    ticks[scale] += result['ticks']
        del cache, logs
        report(phase='audit',step=step+1,of=8)

run()
