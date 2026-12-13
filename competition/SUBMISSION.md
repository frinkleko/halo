# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `gemma4-26b-a4b-data-processing-cpu16`
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @frinkleko
- Planned public branch `opt-gemma/data-processing-batched-db5`

## What changed and why

The fast tokenizer encodes raw text in batches and skips character offsets and attention masks when preparing packed rows. The existing packer receives the same ordered token IDs and sequence lengths.

## Result

The complete pinned FineWeb-Edu sample went from **2,823.4 to 4,105.1 rows/s (1.4539×)** across four interleaved pairs on 16 CPU cores of an H100 host. All reference checks passed. The ordered packed IDs and sequence lengths agree in the separate cold replay. [Reference report](evidence/gemma-data-processing-h100/report.txt)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Run in the public Halo Hopper image on a node with 16 CPU cores available. The benchmark executes on the CPU. The slower independently timed cold command completed within 1.52 minutes. [Cold receipts and test results](evidence/gemma-data-processing-h100)

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The result measures the packed raw-text preparation stage for this tokenizer and dataset.

[Public writeup and benchmark overview](https://frinkleko-halo-competition-2026.static.hf.space/gemma.html).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @frinkleko, 2026-12-01
