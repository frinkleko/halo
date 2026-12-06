# GPT-OSS 20B H200 weight-sync reference

ICE `7514348` ran the public Halo reference row on three H200s using two EP ranks and one freshly started vLLM for each arm. Stock `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and candidate `75fb93235eced95f1541d090cf568b7dbded4c1e` ran three stock-then-candidate pairs in the same allocation with the unchanged kit. Every pair improved and the stock report scored **1.1498×**. The median push at steps 3–20 fell **0.758900 → 0.660052 s**. The four stock workload and correctness checks passed, with a 3.77% measured noise margin. [Stock report](report.txt) · [Unrounded paired results](result.json) · [Plan](plan.json) · [Raw logs and NVML samples](raw-launches.tar.gz)

The independent fresh-server gate forwarded 411 tensors and returned bit-identical log-probabilities at all 2,025 checked positions after the unchanged push. It passed the scaled-weight and actual-step controls, both restorations, and the post-close response check. The separate production operator comparison measures the bounded-layout contribution against the prior broadcast implementation. [Exact verdict](candidate-exact-verdict.json) · [Prior implementation control](../gptoss-h200-bounded-interleave/README.md)

| Other endpoint, median across three launches | Stock | Candidate |
|---|---:|---:|
| First push, s | 0.9573 | 0.8796 |
| Model loading, s | 4.181 | 7.669 |
| Whole-RL samples/s/GPU, steps 3–20 | 0.3095 | 0.2646 |
| Mean generated tokens per sample | 397.04 | 458.26 |
| Estimated generated tokens/s/GPU | 120.40 | 118.59 |
| Max trainer-rank NVML peak, MiB | 113,286 | 114,758 |

The rollout GPU reached 92°C and a median 585 MHz over samples with at least 60% utilization. The two trainer GPUs maintained a 1,980 MHz median at busy samples. The official score covers steady weight pushes. The startup, whole-RL and NVML endpoints are retained separately. [Per-launch and thermal audit](phase-and-memory-audit.json)
