# Can Ouro reuse the first pass?

Follow a single token through four visits to the same stack. E01–E04 are skipped. The Tesla T4 chapters and the two-H100 screen are both in this record. [Conclusions](conclusions.md) · [T4 comparison](comparison.csv) · [Commits](commits.md) · [Two-H100 comparison](experiments/E10/README.md)

[Research note](https://chatgpt.com/share/6b167b77-c460-83ed-92e7-22d682313dd1) · [Pinned model](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) · [Protocol](protocol.md)

- [E00 · Dense decoding](experiments/E00/README.md) — Where could reuse save time?
- [E01 · Activation evolution](experiments/E01/README.md) — **Skipped.** Does one token move far between passes?
- [E02 · Residual spectrum](experiments/E02/README.md) — **Skipped.** Can one small basis explain changes across many prompts?
- [E03 · Exact correction](experiments/E03/README.md) — **Skipped.** What does the anchor itself cost?
- [E04 · Anchor only](experiments/E04/README.md) — **Skipped.** How much does the later change matter?
- [E05 · Direct low rank](experiments/E05/README.md) — What can conventional compression achieve?
- [E06 · Anchored low rank](experiments/E06/README.md) — Is the change easier to compress?
- [E07 · Projection weighting](experiments/E07/README.md) — Which discarded directions matter to W?
- [E08 · Pass sensitivity](experiments/E08/README.md) — When should corrections be applied?
- [E09 · Layer allocation](experiments/E09/README.md) — Where is another rank increment most useful?
- [E09b · Mean rank 64](experiments/E09b/README.md) — Does a higher matched budget make the ranks differ?
- [E10 · End-to-end evaluation](experiments/E10/README.md) — Does the method help real decoding?

- [E00b · Chunked prefill](experiments/E00b/README.md) — Can the full prompt fit in memory?
