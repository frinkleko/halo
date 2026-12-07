# Gemma DPO bounded-head probe

This external probe projects only completion rows for `google/gemma-4-26B-A4B-it` text DPO with rank-64 attention LoRA. It applies the stock softcap and scoring to those rows, then forms the full BF16 logits gradient during backward and runs the original-shape hidden-gradient GEMM. The custom workload uses batch four preference pairs and the pinned 56-pair Tulu-3 train prefix. Its canonical SHA-256 is `1651e59a0cba30fbd6a7dff0a6be3361f810b4558bff544ac2a291be4930e963`.

| ICE job | Scope | Verified result |
| --- | --- | --- |
| [7611575](receipts/7611575/audit.json) | One H200, three pairs of eight updates | All 24 paired updates matched input and hidden-gradient hashes, RNG, loss, and all 230 raw and clipped adapter-gradient and update hashes. Median peak allocated **114.487 → 71.491 GiB**, reserved **115.422 → 72.141 GiB**. |
| [7611888](receipts/7611888/audit.json) | One H100, eight-update fit test | Stock ran out of memory in all three launches at a 13.68 GiB allocation. All three probe launches completed, peaking at **71.491 GiB allocated** and at most **72.141 GiB reserved**. H100 and H200 gradient and update hashes differ. |
| [7612305](receipts/7612305/audit.json) | One H200, three pairs of 14 updates, stock recorder | All 56 canonical pairs and all recorded losses, DPO signals, and optimizer counts agree in every pair. Steps 6–14 measured **1.0665×** median paired throughput, with **1.0330×–1.2379×** range. Wall time summed over all 14 updates measured **1.0704×** median paired speedup. Timed peak allocated was **114.487 → 71.491 GiB** in all three pairs. |

Each `receipts/<job>` directory holds the original plan, source and image pins, a standalone audit, and compressed launch receipts. The archives contain the stock recorder JSON, attempt JSON, and launch output. H100 archives include the raw CUDA OOM logs. The external DPO probe sources under `assets/<job>` were recovered from the corresponding ICE stages and verified against their recorded SHA-256 digests. Shared scripts and the recipe are in `assets/common`.

For an internal replay, stage the job-specific probe and the shared Python and YAML assets together as `/assets` in the pinned Hopper image. Use the checked-in job plan with clean Halo trees at `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and local probe source `5e6daa6233fb5372a8f1ce188edbfb93ea083783`. The plans fetch model revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` and rebuild the canonical data before each paired allocation. The CPU data-processing row is the primary Gemma result.
