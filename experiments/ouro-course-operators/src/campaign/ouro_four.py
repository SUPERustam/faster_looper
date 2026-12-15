"""One interface for a fixed 32-step four-pass service on a dedicated H100.

Use the pinned checkpoint loader. The model must be dedicated to this
decoder because packing changes parameter storage, preserving all values.
Construct, warm and call on one stream. Serialize requests per model.
"""
import torch
from fast_ouro import load_model
from cascade import Frontier
from partial_restore import Restoring

SUPPORTED=((1,512),(1,8192),(4,512))

@torch.inference_mode()
def build(model,batch,prefix,*,warm=True):
    """prefix excludes the seed. Always generate 32 greedy tokens."""
    if (batch,prefix) not in SUPPORTED:
        raise ValueError(f'Expected (batch,prefix) in {SUPPORTED}')
    engine=(Frontier if batch==1 else Restoring)(model,batch,prefix+32)
    if warm:engine.warm(prefix,32)
    return engine

def Hybrid(model,batch,capacity):
    """Benchmark constructor. The harness explicitly charges warm separately."""
    return build(model,batch,capacity-32,warm=False)

@torch.inference_mode()
def final_scores(engine):
    """Caller-owned copy. A bare engine.last_logits view expires on replay."""
    return engine.last_logits.clone()
