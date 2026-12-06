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
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Batch raw text through the fast tokenizer during packed data preparation. Skip character offsets and repeated masks when the bake only needs ordered token IDs and sequence lengths.

## Result

Packed-text preparation throughput rose from **3,811.3 to 5,600.4 rows/s (1.4694×)** on the complete pinned FineWeb-Edu sample. Five interleaved pairs ran on 16 host CPU cores of an H100 node in the public Halo Hopper image. All reference checks passed, with identical ordered token IDs and sequence lengths. [Reference report](evidence/nemotron-data-processing-h100/report.txt)

Two other allocations reproduced the gain with the same source and kit. [Independent receipts](evidence/nemotron-data-processing-db5/README.md)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Run from a clean checkout on a node with 16 CPU cores available. The slower of the two timed cold commands took 1.35 minutes, including preparation of the public data and tokenizer. [Cold receipts](evidence/nemotron-data-processing-h100)

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The result covers packed-text preparation with the Nemotron tokenizer on the pinned FineWeb-Edu sample.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @frinkleko, 2026-12-01
