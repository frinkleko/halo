# Submission

- Track `opt-gpt-oss`
- Model `openai/gpt-oss-20b`
- Category `tokenization`
- Reference row `gpt-oss-20b-tokenization-cpu16`
- Team lead @frinkleko
- Planned public branch `opt-gpt-oss/tokenization-and-weight-sync`

## Change

Screen raw rows in Arrow batches and encode ordered documents in bounded Rust batches. The offline caller requests IDs only, so it no longer builds character offsets. The two-rank NCCL weight push writes the interleaved expert layout into its destination, and singleton packed messages reuse the source bytes.

## Result

With 16 pinned CPUs, the complete tokenization row rose from **3,387,612.6 to 4,970,290.0 text tokens/s** in three paired launches. The sample and batch digests match. The full H200 sync run and exact serving checks cover the same combined source. The older H200 study retains its original source pin and whole-RL measurements. [CPU report](evidence/gptoss-combined-tokenization/report.txt) · [Combined H200 evidence](evidence/gptoss-combined-weight-sync/README.md) · [Earlier H200 evidence](evidence/gptoss-h200-bounded-interleave-reference)

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

The reference row uses the pinned FineWeb-Edu sample. Independent cold commands on a 16-worker CPU node took 123 seconds on stock and 103 seconds on the combined source, with identical ordered batch digests. [Cold receipts](evidence/gptoss-combined-tokenization/cold)

[Public writeup and benchmark overview](https://frinkleko-halo-competition-2026.static.hf.space/gpt-oss.html).

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
