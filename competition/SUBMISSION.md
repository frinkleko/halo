# Submission

- Track `opt-gpt-oss`
- Model `openai/gpt-oss-20b`
- Category `tokenization`
- Reference row `gpt-oss-20b-tokenization-cpu16`
- Team lead @frinkleko

## Change

Screen raw rows in Arrow batches and encode ordered documents in bounded Rust batches. The offline caller requests IDs only, so it no longer builds character offsets. The two-rank NCCL weight push writes the interleaved expert layout into its destination, and singleton packed messages reuse the source bytes.

## Result

The original tokenization branch records the complete CPU row. The combined checkout is awaiting validation. [Original report](evidence/gptoss-tokenization-dec02/report.txt)

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

The reference row uses the pinned FineWeb-Edu sample.

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
