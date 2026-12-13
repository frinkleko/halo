# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track `opt-nemotron`
- Model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category `data-processing`
- Reference row `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @frinkleko
- Planned public branch `opt-nemotron/data-processing-db5`

## What changed and why

Batch raw text through the fast tokenizer during packed data preparation. Skip character offsets and repeated masks when the bake needs ordered token IDs and sequence lengths. On Hopper the Mamba scan uses head-major layout, linear chunk carry and a guarded wide prefix for diagonal decay.

## Result

Packed-text preparation throughput rose from **2,405.8 to 3,993.5 rows/s (1.6600×)** across five interleaved pairs on 16 cores of an Intel Xeon Gold 6226 CPU-only host. Every reference check passed. [Primary CPU report](evidence/nemotron-combined-db5/cpu/report.txt)

The same combined source also measured **1.19038×** median paired step throughput on one H200 at 4K×1 with EP1 LoRA. All three 200-update pairs matched input data, batch layout and optimizer update counts and passed the pinned loss checks. [Supplementary audit](evidence/nemotron-combined-db5/sft/paired-audit.json)

The supplementary single-H200 SFT sweep covers batch one and the largest commonly fitting batch at each length. It records **1.18140×** noise-adjusted training throughput across twelve points and a clean combined-source cold rerun. [SFT matrix and reproducible command](evidence/nemotron-ep1-sft-h200/README.md)

An earlier independent CPU comparison on the H100 host measured **1.4694×**. [Earlier H100-host receipt](evidence/nemotron-data-processing-h100/report.txt)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Run from a clean checkout on a node with 16 CPU cores available. The slower of the two timed cold commands took 1.9 minutes, including preparation of the public data and tokenizer. [Cold receipts](evidence/nemotron-combined-db5/cpu)

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The primary result covers packed-text preparation on the pinned FineWeb-Edu sample. The single-H200 4K×1 long run's paired absolute differences stayed below 0.005055 in loss and 4.140406 in gradient norm. The training sweep covers EP1 LoRA and records earlier intermittent stock OOMs at two batch limits. [Long-run evidence](evidence/nemotron-combined-db5/README.md) · [Sweep evidence](evidence/nemotron-ep1-sft-h200/README.md#sft-comparison)

[Public writeup and benchmark overview](https://frinkleko-halo-competition-2026.static.hf.space/nemotron.html).

Reused public sources are listed in the manifest. [Source 1](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/nemotron_h/modeling_nemotron_h.py#L311-L363) · [Source 2](https://arxiv.org/abs/2405.21060)

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @frinkleko, 2026-12-01
