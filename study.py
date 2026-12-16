"""Private Kaggle entry point. All model execution stays on the notebook GPU."""
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download

import data
from check import check_projection, check_model
from ouro import CODE_BLOBS, MODEL_REVISION, forward, load_model
from pilot import DATA_DIR, prefill, timed_replay, write_csv, write_json

MODEL = Path('/tmp/Ouro-1.4B')
DEVICE = 'cuda:0'


def profile(model, ids):
    """Use event pairs only in this separate diagnostic replay."""
    cache = prefill(model, ids[:, :512])
    events = []
    handles = []
    def marker(module, inputs, *output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)
    for layer in model.model.layers:
        for module in (layer.mlp.gate_proj, layer.mlp.up_proj):
            handles.extend([module.register_forward_pre_hook(marker), module.register_forward_hook(marker)])
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(512, 520):
            forward(model, ids[:, i:i+1], cache)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start)*1000
    finally:
        for handle in handles:
            handle.remove()
    assert len(events) == 8*24*4*2*2
    ms = [a.elapsed_time(b) for a,b in zip(events[::2], events[1::2])]
    write_json(Path('profile.json'), dict(total_ms=elapsed, calls_ms=ms,
                                         later_share=sum(v for i,v in enumerate(ms) if i%192>=48)/elapsed))


def timing(model, tokenizer, variants):
    tokens = []
    for article in data.articles(DATA_DIR, 'test'):
        tokens.extend(tokenizer.encode(article, add_special_tokens=False))
        if len(tokens) >= 8256:
            break
    rows, raw = [], []
    for case, (batch, context) in enumerate([(1,512), (1,8192), (4,512)]):
        ids = torch.tensor(tokens[:batch*(context+64)], device=DEVICE).reshape(batch,-1)
        for repeat in range(-5,20):
            for name, factory in (variants if repeat%2==0 else variants[::-1]):
                with factory() as patch:
                    pre, times, peak = timed_replay(model, ids, context, 64, 4, patch, DEVICE)
                if repeat >= 0:
                    raw.append(dict(arm=name, batch=batch, context=context, repeat=repeat,
                                    prefill_ms=pre, token_ms=times, peak_mib=peak))
            print(f'REPLAY {case*25+repeat+6}', flush=True)
        for name,_ in variants:
            samples = [r for r in raw if (r['arm'],r['batch'],r['context'])==(name,batch,context)]
            t = np.array([r['token_ms'] for r in samples])
            rows.append(dict(arm=name,batch=batch,context=context,median_ms_per_step=np.median(t),
                             p95_ms_per_step=np.quantile(t,.95),tokens_per_second=batch*1000/t.mean(),
                             median_prefill_ms=np.median([r['prefill_ms'] for r in samples]),
                             peak_mib=max(r['peak_mib'] for r in samples)))
        print('MEASURED', rows[-1], flush=True)
        write_csv(Path('timing.csv'),rows)
        write_json(Path('timing-raw.json'),raw)
    profile(model, ids[:1])
    from charts import baseline
    baseline()


@torch.inference_mode()
def main():
    from contextlib import nullcontext
    assert torch.cuda.is_available(), 'Kaggle GPU required'
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.manual_seed(7)
    torch.set_float32_matmul_precision('highest')
    write_json(Path('environment.json'),dict(gpu=torch.cuda.get_device_name(), dtype=str(dtype),
               torch=torch.__version__, transformers=transformers.__version__, revision=MODEL_REVISION,
               data=data.REVISION, seed=7, prefill_chunk=512))
    check_projection()
    snapshot_download('ByteDance/Ouro-1.4B',revision=MODEL_REVISION,local_dir=MODEL,
                      allow_patterns=[*CODE_BLOBS,'model.safetensors'])
    data.fetch(DATA_DIR,data.HUB_ENDPOINT)
    check_model(MODEL,DEVICE,dtype)
    torch.cuda.empty_cache()
    model,tokenizer = load_model(MODEL,DEVICE,dtype)
    timing(model,tokenizer,[('dense', nullcontext)])


if __name__ == '__main__':
    main()
