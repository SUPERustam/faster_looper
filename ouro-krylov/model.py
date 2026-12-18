"""Native Ouro states, one differentiable loop and suffix likelihoods."""

import copy

import torch
from prepare import ROOT
from transformers import AutoConfig, AutoModelForCausalLM


def load_model():
    path = ROOT / "model"
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cfg.total_ut_steps = 4
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            config=cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
        .requires_grad_(False)
    )
    return model, copy.deepcopy(model.model).float().eval()


def candidate_batches(docs):
    rows = [(r["doc_id"], c, ctx, t) for r in docs for c, (ctx, t) in enumerate(r["tokens"])]
    return sorted(rows, key=lambda r: (-len(r[2] + r[3]), r[2] + r[3]))


def make_batch(batch):
    seqs = [torch.tensor((c + t)[:-1]) for _, _, c, t in batch]
    ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0).cuda()
    ends = torch.tensor(list(map(len, seqs)), device="cuda")
    suffix = torch.tensor([len(t) for _, _, _, t in batch], device="cuda")
    pos = torch.arange(ids.shape[1], device="cuda")
    valid = pos < ends[:, None]
    return ids, valid[:, :, None], valid & (pos >= (ends - suffix)[:, None])


def get_states(model, ids, need_kwargs):
    params = {}

    def capture(layer, args, kw):
        if kw["current_ut"] == 1:
            fixed = dict(kw, past_key_value=None, use_cache=False, current_ut=2)
            fixed["position_embeddings"] = tuple(t.float() for t in kw["position_embeddings"])
            mask = kw["attention_mask"]
            if mask is not None:
                assert mask.shape[0] == 1
                if mask.is_floating_point():
                    fixed["attention_mask"] = mask.float()
            assert fixed["position_embeddings"][0].shape[0] == 1
            params[layer.attention_type] = fixed

    layers = {layer.attention_type: layer for layer in model.model.layers}
    handles = (
        [layer.register_forward_pre_hook(capture, with_kwargs=True) for layer in layers.values()]
        if need_kwargs
        else []
    )
    try:
        _, states, _ = model.model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    return states, params


def set_depth(model, d):
    model.model.total_ut_steps = model.config.total_ut_steps = d


def one_pass(backbone, h, kwargs):
    for layer in backbone.layers:
        h = layer(h, **kwargs[layer.attention_type])
    return backbone.norm(h)


def likelihoods(head, h, targets, lens):
    logits = head(h.to(head.weight.dtype))
    chosen = logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    return torch.stack([v.sum() for v in chosen.split(lens)]).float()
