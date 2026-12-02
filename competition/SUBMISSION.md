# Submission

- Track `opt-gpt-oss`
- Model `openai/gpt-oss-20b`
- Category `tokenization`
- Reference row `gpt-oss-20b-tokenization-cpu16`
- Team lead @frinkleko

## Change

Screen raw rows in Arrow batches and encode ordered documents in bounded Rust batches. The offline caller requests IDs only, so it no longer builds character offsets.

## Result

On one H100 host with 16 pinned CPU workers, throughput rose from **3,802,953.7 to 5,361,582.3 text tokens/s** (**1.4098×**). All five pairs passed the input, ordered batch digest, cold launch and whole-launch checks. [Reference report](evidence/gptoss-tokenization-dec02/report.txt)

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

The longer cold command took 81 seconds. The measurement uses the pinned FineWeb-Edu sample.

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
