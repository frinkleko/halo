# Mistral Small 4 tiled causal loss evidence

Both arms use the native static-FP8 Mistral release at `a11f36bebf709121056b1dbcc943d1c6afbe494d` and EP2 attention LoRA. The logs and plan in each archive record the job commands and image digest. The workload uses the first 512 pinned UltraChat conversations and stock document packing.

- H200 job `7529841` compares `89a2ca4e` to `0b1df894` over three 8K pairs. Median allocated peak fell **77.91 → 76.24 GiB**. The raw paired throughput ratios were **0.709×, 1.033× and 1.018×**. All data and optimizer records agree and all stock loss checks passed. Gradient norms vary within both arms. The isolated 8K Liger test matched the loss and BF16 logits gradients bitwise.
- H100 job `7543379` confirms the initial code across four independent 10-step 8K runs. H100 job `7545530` validates the same kernel through the explicit opt-in in `194ce3c4`, with two 10-step 8K runs at **76.24 GiB**. Both opt-in runs match the H200 control's batch and update records and first-step loss exactly. The same-allocation stock full-logit route in the earlier H100 diagnostic failed at the 4 GiB FP32 upcast.
- The CPU gate for `0b1df894` found a layer import violation. `194ce3c4` removes it and passed Ruff, the import checks and 817 CPU tests. A GPT-OSS gradient cosine assertion failed on both `db5cca3f` and `194ce3c4` in the same allocation. Both logs are archived.

Set `HALO_MISTRAL_TILED_LIGER_CE=1` for both trainer ranks to exercise the production path. The YAML paths in the recorded job point to its staged public checkpoint and data. Full SFT ranking uses the official matrix or a complete custom evaluation, which these fixed-point diagnostics leave pending.
