# Frozen expert-bank row tiles on Hopper

Halo decodes packed NVFP4 and MXFP8 weights into BF16 before each frozen expert GEMM. Source `77242951` groups up to 16 rows into one Triton program. It keeps scale selection per row and masks a partial last row tile. The existing geometry used one program per row segment.

The single-H100 probe measured **1.997×–3.978×** on the selected layouts across four full 64-expert banks. All 30 tested format, shape and launch combinations were bitwise equal to the previous decoder in each launch. The in-image production gate passed **803 CPU tests**, **4,148 subtests**, and all GPU decoder checks for both arms. Nine binaries covered full banks and expert slices after warm-up. [Operator receipts](7633228/launches.tar.gz) · [Production gate logs](7633821/launches.tar.gz)

The dual-H100 4K×1 cold run compared the production source with competition base `db5cca3f2`. The same clean shell entry completed in **209.41 → 187.93 seconds**, including canonical data and cold checkpoint and compiler caches. Warmed step throughput in this single pair was **1.8549×**, with **32.943 GiB** peak allocation and exact training records. [Cold audit](7634308/paired-exactness.json)

The first incremental run used fused SwiGLU on both arms and exactly matched all three 25-update pairs per point. Raw medians were **1.2383×** at 1K×1 and **1.1268×** at 4K×1. One 1K pair dropped to **0.9541×**. One GPU reached **90°C** and dropped to **345 MHz**. [1K audit](7634026/1024x1-audit.json) · [4K audit](7634026/4096x1-audit.json) · [Thermal audit](7634026/thermal-audit.json)

The healthy repeat yielded **0.9981×** at 1K×1 and **1.08298×** at 4K×1. Every one of the six pairs matched the exact training checks. On top of the new decoder and fused SwiGLU, the experimental weight reuse added **0.73%** at 4K×3. [Healthy 1K](7635268/1024x1-audit.json) · [Healthy 4K](7635268/4096x1-audit.json) · [Reuse comparison](7635509/4096x3-audit.json)

The production SFT matrix covers seven common fitting shapes on two H100s with the native output head and activation. Across three 25-update pairs per point it measured **1.68446×** geometric mean of paired medians. An independent pair matched all 200 updates at 1K×1. The six tested fit boundaries reported explicit CUDA OOM on both arms in every pair. [Matrix](production-matrix.json) · [Long proof](7635798/1024x1-audit.json) · [Fit audit](7634948/fit-audit.json)

The same production code ran three exact 25-update pairs at 16K×1 on two H200s. It achieved **1.19089×** against the organizer baseline and allocated **93.16 GiB** on each arm. This extends the tested context length on H200. [H200 audit](7643794/16384x1-audit.json)

The external fused SwiGLU probe adds **1.13512×** at 2K×6 and **1.13340×** at 8K×1 on two H100s. Both arms run the production row-tiled decoder. All six 25-update pairs match bit for bit, with peak allocations at **73.09 GiB** and **53.02 GiB** for the two shapes. [2K audit](7643768/2048x6-audit.json) · [8K audit](7643768/8192x1-audit.json)

The 32K compatibility test ran three exact 16-update pairs on two H100s, with the bounded head and checkpoint replay storage in both arms. The new decoder fit at **65.14 GiB allocated** and **70.39 GiB reserved**. The paired rates ranged from **0.9801×** to **1.1372×** with a **1.01778×** median. Treat this as capacity and correctness evidence. [32K audit](7644009/32768x1-audit.json) · [Telemetry](7644009/thermal-audit.json)
