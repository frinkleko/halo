# Inkling Mini frozen expert decoding on H100

Every comparison holds the published Inkling Mini checkpoint, two-rank EP, frozen quantized banks, attention LoRA and canonical UltraChat inputs fixed. The `--no-trace` mode launches the stock trainer and recorder. It reads the same configuration on both arms except for the output directory and, in the cold check, the path to the independently generated canonical input. The canonical SHA-256 and per-rank batch digests match.

The seven timed points have three interleaved pairs per point. Losses, gradient norms, labeled data and optimizer participation match in all pairs. The point scale is training tokens per second per GPU in updates 6–8. Compare the per-pair ratios and absolute peak memory in the independent audits. [Summary](matrix-audit.json) · [1K and 8K](7512581/paired-exactness.json) · [2K](7513127/paired-exactness.json) · [4K](7497834/paired-exactness.json) · [Short largest batches](7604404/paired-exactness.json)

The adjacent larger batches and long-context limits have separate CUDA OOM receipts. Both versions fail at all six limits in three attempts per arm. [Repeated fit checks](7604576/paired-exactness.json) · [Initial fit screen](7514416/paired-audit.json)

The cold command uses the same stock trainer entry point. It prepares inputs and starts each version with fresh caches. Its eight recorded training updates match exactly. [Cold reproduction](7605822/paired-exactness.json) · [CPU conventions and lint](7497870/gates.tsv) · [CUDA operator checks](7497681/summary.json)
