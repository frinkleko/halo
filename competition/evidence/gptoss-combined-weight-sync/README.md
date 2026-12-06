# GPT-OSS combined-source weight pushes

ICE `7590224` compared `811b2d43876bb865fa495f326f32557cb0ee15fd` with official stock `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. It used two H200s for EP2 training and a third H200 for a fresh vLLM server on each launch. The checkout carries both the independently tested CPU tokenization patch and the NCCL optimization. [Pinned launch plan](plan.json)

The unchanged `gpt-oss-20b-weight-sync-ep2` scorer reported **1.1471×** across three same-allocation pairs. Steady push medians were **0.762833 → 0.664981 s**. All workload, reward, log-probability gap and generation-length checks passed. A fresh-server check preserved all **2,025** unchanged served log-probabilities bitwise, including both restoration controls. [Stock reference report](report.txt) · [Exactness gate](candidate-exact-verdict.json)

| Median diagnostic | Stock | Combined source |
|---|---:|---:|
| Initial trainer model load | 4.148 s | 7.656 s |
| First push | 0.938 s | 0.862 s |
| Trainer process wall including setup | 195 s | 173 s |
| Steady RL samples/s/GPU | 0.3902 | 0.4481 |
| Mean generated length during the measured window | 416.35 | 371.19 |
| Estimated generated tokens/s/GPU | 162.46 | 166.35 |
| Peak trainer-rank NVML memory | 115,322 MiB | 111,244 MiB |

The earlier source measured **1.1498×** on another allocation with lower whole-RL sample and token rates. The whole-RL diagnostics depend on rollout length and serving conditions. The scored weight-push metric isolates the operation under the kit. The primary submission row remains CPU tokenization. [Per-launch diagnostics](phase-and-memory-audit.json) · [Earlier allocation](../gptoss-h200-bounded-interleave-reference/phase-and-memory-audit.json) · [Receipt hashes](sha256.txt)
