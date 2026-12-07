# Muse Glimmer H200 training evidence

The official row compared `fa5f8ac1f966284675a5d4133ee988001f391dc2` with `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. It scored 1.0458× over nine common points. The candidate completed three 25-step runs at 32K×1, with 119.618 GiB peak allocated in each run. All three stock runs exhausted CUDA memory. The official run used the unchanged reference kit. [Score and individual points](7592716/report.txt) · [Raw run result](7592716/result.json) · [Archived launches](7592716/launch-receipts.tar.zst)

The independent 4K×1 reproduction took 202 seconds on stock and 205 seconds on the candidate. Canonical order, labels and token counts matched. The 200-step follow-up passed all 21 checks. [Reproduction and long-run verdict](7597421/proof-verdict.json)

An earlier 16K×1 test triggered the production tiled loss by capping the candidate allocator at 75%. One nondeterministic cross-arm gradient comparison measured 1.863% relative L2, above its preset 1.384% bound. Native repeats differed by 1.119% and capped repeats by 1.781%. Both cross-arm loss traces passed the numeric limits. [Earlier gradient failure](7596394/numerics-audit.json)

Two independent native and tiled computations from identical real 16K logits matched the scalar loss and complete BF16 logit gradient byte for byte. Two deterministic native launches and two deterministic capped production launches then matched full preclip adapter gradient hashes across all 728 tensors. All four runs matched five recorded losses and gradient norms. Peak allocated memory fell from 111.745 GiB to 90.080 GiB in this separate forced-pressure diagnostic. The deterministic test supplies numerical evidence for the production branch under pressure. [Same-logits capture](7600526/baseline-metrics.json) · [Independent capture](7600526/candidate-metrics.json) · [Deterministic training](7604370/numerics-audit.json)

The original deterministic launcher stopped before training when it fetched a private commit from the public remote. The rerun staged the private baseline as a Git bundle. [Initial launcher receipt](7604275/slurm.out) · [Verified rerun](7604370/slurm.out)

Ruff, conventions and the Muse Glimmer CPU family tests passed in the released image. Pytest recorded 806 passes, 10 optional tokenizer-cache skips and 4,157 passing subtests. The H200 loss and model dispatch checks passed. [CPU gates](7605702/gates.tsv) · [GPU gates](7592357/operator-and-model-gate.log.gz)
