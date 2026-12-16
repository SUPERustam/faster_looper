"""Measure normalized FFN input changes on dense, teacher-forced decode."""
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cosine_similarity


COUNTS = dict(calibration=32, validation=16, test=16)
CONTEXT, STEPS = 128, 64


def change(states):
    anchor = states[..., :1, :]
    later = states[..., 1:, :]
    relative = (later - anchor).norm(dim=-1) / anchor.norm(dim=-1).clamp_min(1e-12)
    return relative, cosine_similarity(later, anchor, dim=-1)


def measure(model, tokenizer):
    import data
    from ouro import DecodeIntervention
    from pilot import DATA_DIR, prefill, write_csv

    prompts = data.samples(DATA_DIR, tokenizer, COUNTS, CONTEXT + STEPS + 1, 7)
    layers = tuple(range(len(model.model.layers)))
    device = model.model.embed_tokens.weight.device
    rows = []
    done = 0
    with DecodeIntervention(model, layers, trace=True) as patch:
        for split, articles in prompts.items():
            for article in articles:
                ids = torch.tensor([article['ids']], device=device)
                cache = prefill(model, ids[:, :CONTEXT])
                changes, cosines = [], []
                for pos in range(CONTEXT, CONTEXT + STEPS):
                    _, states = patch.decode(ids[:, pos:pos+1], cache)
                    a, b = change(states[:, 0].float())
                    changes.append(a)
                    cosines.append(b)
                a = torch.stack(changes).cpu().numpy()
                b = torch.stack(cosines).cpu().numpy()
                for layer in layers:
                    for index in range(3):
                        rows.append(dict(split=split, article=article['article_sha256'], layer=layer,
                                         recurrent_pass=index+2, tokens=STEPS,
                                         median_rel=float(np.median(a[:,layer,index])),
                                         p95_rel=float(np.quantile(a[:,layer,index],.95)),
                                         median_cos=float(np.median(b[:,layer,index]))))
                done += 1
                print(f'REPLAY {done}', flush=True)
    write_csv(Path('activation.csv'), rows)
    plot(rows)


def plot(rows):
    import matplotlib.pyplot as plt
    from orx_figstyle import TEXT, save, use_style
    use_style()
    held = [row for row in rows if row['split']=='test']
    fig, axes = plt.subplots(1,2,figsize=(TEXT,3.15),layout='constrained')
    for ax, field, label, palette in zip(axes, ('median_rel','median_cos'),
                                         ('Relative change', 'Cosine similarity'), ('viridis','cividis')):
        matrix = [[np.median([r[field] for r in held if (r['layer'],r['recurrent_pass'])==(layer,p)])
                   for p in range(2,5)] for layer in range(24)]
        im = ax.imshow(matrix, origin='upper', aspect='auto', cmap=palette)
        ax.set(xlabel='Recurrent pass', xticks=[0,1,2], xticklabels=['2','3','4'])
        fig.colorbar(im, ax=ax, label=label)
    axes[0].set_ylabel('Physical layer (zero-based)')
    axes[1].set_yticks([])
    save(fig,'activation')


if __name__=='__main__':
    import csv
    with Path('activation.csv').open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ('layer','recurrent_pass'):
            row[key] = int(row[key])
        for key in ('median_rel','median_cos'):
            row[key] = float(row[key])
    plot(rows)
