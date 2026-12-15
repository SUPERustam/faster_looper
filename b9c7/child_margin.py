from fast import Fast
from common import base, load, native, record, report
import torch


class ChildMargin(Fast):
    def __init__(self, model):
        super().__init__(model, 1, 8192)
        self.margin = torch.zeros((), device='cuda')
        self.deferred = torch.zeros(2, dtype=torch.long, device='cuda')

    def reset(self, prompt, force):
        self.deferred.zero_()
        super().reset(prompt, force)

    def draft_ids(self, logits):
        scores, winners = logits.max(-1)
        # Match the scheduler's position convention. Only intermediate live parents
        # with an existing child can veto a proposed replacement.
        eligible = (self.p[1:3,None,:] >= 0) & (self.p[1:3,None,:] + 1 == self.p[None,:,:])
        matched = (eligible & (winners[1:3,None,:] == self.tokens[None,:,:])).any(1)
        child_row = torch.where(eligible, self.depth[None,:,:], -1).amax(1)
        child = self.tokens.gather(0, child_row.clamp_min(0))
        child_score = logits[1:3].gather(-1, child.unsqueeze(-1)).squeeze(-1)
        advantage = scores[1:3].float() - child_score.float()
        defer = (child_row >= 0) & ~matched & (advantage < self.margin)
        self.deferred.add_(defer[:,0])
        return torch.cat((winners[:1], torch.where(defer, child, winners[1:3]), winners[3:]))


@torch.inference_mode()
def run():
    assert torch.cuda.device_count() == 1
    model = load()
    path = ChildMargin(model)
    path.capture()
    ticks = {0.: 0, 0.5: 0, 2.: 0}
    chosen = None
    for step in range(8):
        training = step < 4
        if step == 4:
            chosen = min((0.5, 2.), key=lambda margin: (ticks[margin], margin))
            print(dict(train_ticks=ticks, chosen=chosen))
        label = ('train' if training else 'validation') + str(step % 4) + '_0'
        trace = torch.load(base/'traces'/(label+'.pt'), mmap=True, weights_only=True)
        prompt = trace['prompt'].cuda()
        assert prompt.shape == (1,8192)
        ids, cache, logs = native(model, prompt, keep=True)
        assert torch.equal(ids, trace['gen'])
        margins = list(ticks) if training else [0., chosen, float('inf')]
        for forced in ([False, True] if step == 4 else [False]):
            for margin in margins:
                path.margin.fill_(margin)
                path(prompt, force=forced)
                result = path.audit(ids, cache, logs)
                row = dict(trace=label, margin=margin if margin!=float('inf') else 'always',
                           forced=forced, deferred=path.deferred.tolist(), **result)
                record('results', **row)
                print(row, flush=True)
                assert result['ids_bad']==result['logit_bad']==result['kv_bad']==0
                if training:
                    ticks[margin] += result['ticks']
        del cache, logs
        report(phase='audit',step=step+1,of=8)

run()
