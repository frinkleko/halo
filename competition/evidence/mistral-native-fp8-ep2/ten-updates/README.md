# Mistral staged checkpoints through ten SFT updates

ICE `7595600` compared stock `db5cca3f2` and the native FP8 loader at source `da408d2f` on two H200s. Both arms used one 1K-cap UltraChat sample per rank, deterministic EP2, BF16 materialization, and attention LoRA. A prime in each arm preceded three interleaved ten-update pairs. Checkpoint preparation and the pinned data download ran before the timed trainer processes. [Plan](plan.json)

| Clock | Stock median | Native FP8 median | Median paired speedup |
|---|---:|---:|---:|
| Trainer process through ten updates | 124.22 s | 81.41 s | 1.5283× |
| Worker start through first synchronized update | 106.23 s | 64.29 s | 1.6525× |
| Steady throughput in updates 6–10 | 1,212.08 tokens/s/GPU | 1,214.65 tokens/s/GPU | 1.0021× |

All eight launches matched the recorded batch and layout digests, loss and gradient-norm traces, sample and token counts, and optimizer participation. Both arms allocated a peak of 118.757 GiB. The separate first-update proof compares full adapter gradients and post-update weights. These results delimit the improvement to startup in this workload. [Ten-update audit](ten-update-audit.json) · [First-update proof](../first-update/README.md) · [Receipt hashes](sha256.txt)
