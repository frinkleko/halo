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

The `1.68446×` matrix in the [decoder evidence](../inkling-frozen-bank-row-tiles/production-matrix.json) refers to the earlier decoder-only source against `db5cca3f2`. The combined source is undergoing the full comparison to that commit.
