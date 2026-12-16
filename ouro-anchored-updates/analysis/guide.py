"""Regenerate the illustrated field guide with Graphviz and Python."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT

chapters = [
("Dense decoding","Where could reuse save time?",
"One cached token|Shared stack × 4|Pass 4 logits",
"Inside each layer|Gate & up|SwiGLU → down",
"Each pass revisits the same 24 layers. A normalized vector of width 2,048 enters two projections of width 5,632. Only their weights repeat. Their inputs depend on earlier computation.",
"Replay identical token IDs with a fresh dense prefill. Synchronize each decode step. In a separate eight-token replay, mark both projections using CUDA events and count the calls.",
"Compare median and tail latency across contexts. Estimate the eligible time fraction $f$ from passes 2–4. Even free corrections could save only that fraction under an additive time model. Hooks can inflate the profile, so use the clean replay for timing.",
"Decode latency by workload and a separate breakdown of eligible projection time."),
("Activation evolution","Does one token move far between passes?",
"Same token & layer|x₁  x₂  x₃  x₄|Aligned states",
"Keep x₁ fixed|x(t) − x₁|Length & angle",
"Two vectors can point in nearly the same direction while having quite different lengths. The correction must account for both effects.",
"Capture post-attention normalized FFN inputs at each physical layer. For every token, compute $\\|x_t-x_1\\|/\\|x_1\\|$ and cosine similarity. Aggregate by layer and pass before pooling.",
"Read each heatmap column as one pass. A dark band across a layer suggests a repeatable change. Inspect the distribution across prompts to see whether a few outliers created it. Small magnitude alone says little about rank.",
"Layer-by-pass relative change, cosine distributions and trajectories in a shared two-dimensional basis."),
("Residual spectrum","Can one small basis explain changes across many prompts?",
"Stack inputs X|Second moment|Ordered directions",
"Stack deltas ΔX|Second moment|Compare held out",
"A single token supplies only three differences. Fitting that token alone would give an artificially low rank. A reusable basis must explain new tokens.",
"Pool passes 2–4 within each layer. Diagonalize the uncentered FP32 moment $Z^T Z/n$ for direct and residual inputs separately. Order eigenvalues from largest to smallest. Divide each cumulative sum by the total.",
"Find ranks reaching 90%, 95% and 99% energy. Compare held-out projection error at matched ranks. A fast energy rise can still hide a direction amplified by the weight matrix.",
"Energy versus rank, per-layer effective rank and held-out error curves."),
("Exact correction","What does the anchor itself cost?",
"First pass x₁|Store x₁ and Wx₁|Reuse Wx₁",
"Later input x(t)|W(x(t) − x₁)|Add to Wx₁",
"Linearity gives $Wx_t=Wx_1+W(x_t-x_1)$. The correction has the original width. This isolates the cost of storing, subtracting and adding before any rank reduction.",
"Save the input and both preactivations per layer for this decode call. Apply the original matrices to the difference. Add before the nonlinear gate. Discard the anchor after the final selected pass.",
"Check FP32 recovery, then measure rounding in deployment precision. Compare paired token times with dense computation. A slowdown quantifies overhead that a compressed correction must recover.",
"Projection error distribution and paired latency differences."),
("Anchor only","How much does the later change matter?",
"First pass|Store gate & up|Exact anchor",
"Later passes|Read stored pair|SwiGLU → down",
"Setting the correction rank to zero gives $\\hat y_t=Wx_1$. The later input no longer affects these projections. Attention and the residual stream still evolve.",
"Reuse both preactivations for the same layer and batch row. Start with pass four. Compare final logits on identical prefixes while each variant maintains its own KV cache.",
"Inspect the worst layers and top-1 disagreement. If adding a correction fails to improve on reuse, the factors have yet to justify their cost.",
"Error heatmap, final-logit KL and latency against dense decoding."),
("Direct low rank","What can conventional compression achieve?",
"Calibration X|Fit basis B|Precompute WB",
"Current x(t)|Bᵀx(t)  ·  rank r|Apply WB",
"Project the current input into a small subspace and expand it directly into gate and up outputs. The approximation is $WBB^T x_t$.",
"Fit a single basis per layer using uncentered inputs. Keep pass one dense. Use the same factors, dtype and scheduling conventions as the anchored comparison.",
"Read the smallest rank that meets an error threshold. This control determines how much improvement could come from ordinary activation compression.",
"Direct projection error, perplexity and latency versus rank."),
("Anchored low rank","Is the change easier to compress?",
"First pass x₁|Cache Wx₁|Exact anchor",
"Delta x(t) − x₁|Bᵀ then WB|Add to anchor",
"The decomposition $Wx_1+WBB^T(x_t-x_1)$ keeps even those components of the first input that lie outside the fitted subspace. Only new changes outside it are lost.",
"Fit B on first-pass differences. Compute coefficients once per layer and share them between gate and up. Add the correction before SwiGLU. Keep prefill dense.",
"At the same projection error, divide the required direct rank by the anchored rank. Values above one indicate a rank advantage. Check that the saved work survives anchor traffic and extra launches.",
"Matched error curves, required-rank ratios and time versus quality."),
("Projection weighting","Which discarded directions matter to W?",
"Samples z|Moment C|Whiten support",
"Weight W|Truncate WC½|Undo whitening",
"Input variance can underestimate output importance. A low-energy direction with high gain under W may dominate the error.",
"Minimize $\\|(W-A)C^{1/2}\\|_F^2$ at fixed rank. Truncate the weighted map, then invert the square root on retained directions. Drop eigenvalues at or below one millionth of the maximum for both arms.",
"Compare ordinary and weighted fits on identical held-out tokens. Report actual retained rank when the covariance cutoff binds. Compare errors after full rollout to detect amplification.",
"Input versus output error and weighted versus ordinary rank curves."),
("Pass sensitivity","When should corrections be applied?",
"Pass 1 dense|Pass 2 or 3|Pass 4 readout",
"Same rank|Change schedule|Compare logits",
"An early perturbation can affect subsequent recurrent states. A later one has fewer opportunities to propagate.",
"Hold rank and targeted layers fixed. Test pass four, two and three individually. Then evaluate all nonempty combinations using validation prompts and independent caches.",
"Compare the combined error to the individual errors. Interactions can make a schedule perform differently from the sum of its parts.",
"Pass schedule diagram, KL and paired time differences."),
("Layer allocation","Where is another rank increment most useful?",
"Validation error|Gain per cost|Allocate ranks",
"Uniform ranks|Same budget|Compare rollout",
"One width can overspend on insensitive layers. Approximation errors measured in isolation provide a first estimate of where additional directions help.",
"Starting at rank zero, assign the next available increment with the largest reduction in validation squared projection error per added multiply. Stop at the uniform allocation budget. Break ties by layer index.",
"Compare actual time and quality against the uniform reference. Many small matrix shapes can change latency even with equal arithmetic counts.",
"Layer ranks, marginal gains and matched-budget outcomes."),
("End-to-end evaluation","Does the method help real decoding?",
"Identical prefixes|Paired replays|Latency & memory",
"Free generation|Score answers|Quality & length",
"A lower local rank is useful when it preserves behavior through all subsequent layers and improves wall-clock time.",
"Freeze the selected configuration before opening the test panel. Compare dense, direct, anchor-only and corrected variants. Separately report a genuine reduced-depth control and compatible low-bit control if available.",
"Look for a 10% reduction in median latency with a paired interval supporting improvement. Report p95 and throughput. Flag relative perplexity increases above 1% or GSM8K accuracy losses above two percentage points.",
"Quality–latency frontier, timing intervals, memory and paired generation examples.")
]

def diagram(folder, paths):
    lines=['digraph { graph [bgcolor="white",rankdir=LR,ranksep=.34,nodesep=.18,pad=.12]; node [fontname="DejaVu Sans",fontsize=11,shape=box,style="rounded,filled",margin=".14,.11",color="#475569",fontcolor="#142338"]; edge [color="#53657A",arrowsize=.65];']
    for i,path in enumerate(paths):
        for j,label in enumerate(path.split('|')):
            color = [['#E9EEF4','#D9EBF8','#D7F2E9'],['#FEEDD1','#F5E2EF','#FEEDD1']][i][j]
            lines.append(f'n{i}{j} [label={json.dumps(label,ensure_ascii=False)},fillcolor="{color}"];')
        lines.append(f'n{i}0 -> n{i}1 -> n{i}2;')
    lines.append('{rank=same; n00; n10;} n00 -> n10 [style=invis];}')
    for ext in ('svg','pdf'):
        subprocess.run(['dot','-T'+ext,'-o',str(folder/f'method.{ext}')],input='\n'.join(lines),text=True,check=True)

def main():
    index=['# Can Ouro reuse the first pass?', '',
    'Follow a single token through four visits to the same stack. The first four chapters establish what changes and what an exact update costs. The remaining chapters test which information can be discarded.', '',
    '[Research note](https://chatgpt.com/share/6b167b77-c460-83ed-92e7-22d682313dd1) · [Pinned model](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) · [Protocol](protocol.md)', '']
    for n,(title,q,a,b,intuition,algorithm,reading,plot) in enumerate(chapters):
        key=f'E{n:02}'
        folder=OUT/'experiments'/key
        folder.mkdir(exist_ok=True,parents=True)
        diagram(folder,[a,b])
        index.append(f'- [{key} · {title}](experiments/{key}/README.md) — {q}')
        file=folder/'README.md'
        prior=file.read_text().partition('## Evidence\n')[2] if file.exists() else ''
        evidence=prior or f'Pending Kaggle measurements. Planned figure — {plot}\n'
        file.write_text(f"""# {key} · {title}

**{q}**

{intuition}

![{a.replace('|',' → ')}. {b.replace('|',' → ')}.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

{algorithm}

## How to interpret the result

{reading}

## Evidence
{evidence}
[Study index](../../README.md) · [Shared protocol](../../protocol.md)
""".replace(evidence,evidence.split('[Study index]')[0].rstrip()+'\n'))
    (OUT/'README.md').write_text('\n'.join(index)+'\n')
    if OUT!=ROOT:
        shutil.copy(HERE/'guide.py', OUT/'guide.py')
        shutil.copy(HERE/'orx_figstyle.py', OUT/'orx_figstyle.py')
        shutil.copy(ROOT/'protocol.md', OUT/'protocol.md')

if __name__=='__main__':
    main()
