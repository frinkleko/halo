# Inkling Mini frozen EP2 SwiGLU

`537bf753` applies fused softcapped SwiGLU to the native packed expert activation on top of the row-tiled decoder at `c76c1870`. Halo prewarms both kernel directions before DeepEP dispatch. The implementation keeps the model's 4 and 25 softcaps and reproduces the same forward during checkpoint replay. [Source](../../../halo/distributed/expert_parallel/families/inkling2.py)

## Paired measurements on two H100s

Both arms trained the same pinned UltraChat batches for 25 updates, with a native output head and frozen NVFP4/MXFP8 banks. The comparison measures warmed steady throughput over three interleaved pairs at each point. All six pairs matched the training records and first-update gradient and parameter hashes on both ranks.

| Sequence × batch | Median paired gain over `c76c1870` | Peak allocated memory on each arm |
|---|---:|---:|
| 2,048 × 6 | 1.13640× | 73.09 GiB |
| 8,192 × 1 | 1.13204× | 53.02 GiB |

[2K audit](7656921/2048x6-audit.json) · [8K audit](7656921/8192x1-audit.json) · [Launch records](7656921/launches.tar.gz)

An independent eight-step pair matched the full training records. The production witness registered 384 fused forward calls, 384 recomputes and 384 backwards on each rank. The CPU dispatch test and conventions passed. The loader suite passed with CUDA hidden for its CPU fixtures, and the separate two-rank GPU loader passed ten checks. [Dispatch counters](7656985/dispatch-counters.json) · [Exactness](7656985/witness-audit.json) · [Gate logs](7656985/launches.tar.gz)

## Full comparison to the competition base

Against `db5cca3f2`, the two-H100 comparison gains **1.87783×** across seven shared fitting shapes using the reference kit's noise rule. All 21 pairs are exact. Both sides exceed memory at each of the six next-fit points, including 16K and 32K at batch one. [Complete matrix](production-matrix.json) · [Fit audit](7657331/fit-audit.json)

Four clean 4K×1 launches took **787.7 seconds** including data and model preparation for each launch. Two separately measured 200-step runs at 1K×1 matched all training records and the full first-step gradient and parameter digests. The same production source on two H200s at 16K×1 gained **1.31670×** across three exact pairs at **93.16 GiB** allocated in both arms. [Cold audit](7657359/paired-exactness.json) · [200-update audit](7657338/inkling-body-1024x1-audit.json) · [H200 audit](7657711/inkling-body-16384x1-audit.json)

The first batch-one allocation timed out with a GPU at 345 MHz and up to 93°C under load. The reported batch-one results come from two healthy repeat allocations, with both GPUs at 1,980 MHz median under load and at most 56°C. The original completed timings and timeout remain archived. [Failed allocation](7657318/launches.tar.gz) · [Decoder-only matrix](../inkling-frozen-bank-row-tiles/production-matrix.json)
