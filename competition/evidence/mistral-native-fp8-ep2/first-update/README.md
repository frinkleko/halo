# Mistral checkpoint through the first SFT update

ICE `7591135` measured unmodified `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and the native FP8 source at `3028f1fdc5ac256f5fb8a522a04a1de6cb4dab9a`. Both arms use the same pinned Mistral Small 4 119B release, two H200s with EP2, deterministic attention LoRA, a 1K context cap and one canonical UltraChat sample per rank. They stage the release and its stock BF16 conversion before timing. [Plan](plan.json)

Across three interleaved pairs, median worker time through the first synchronized optimizer update went from **104.25 to 61.75 seconds**. The median of the paired speedups was **1.7244×**. Whole trainer process medians including `torchrun` were **112.07 and 68.42 seconds**, and peak allocated memory was **118.046 GiB** on both arms. The paired timed runs use warmed compiler caches. [Paired report](summary.json)

The untimed stock A/A check and native FP8 arm matched the exact batch and layout digests, loss, and byte hashes for the full local gradients and pre- and post-update values of all 360 stepped adapter tensors per rank. The timed launches matched the proof's first loss, gradient norm, data, and optimizer participation. [First-update audit](first-update-audit.json) · [Raw receipt hashes](sha256.txt)

This supplement measures startup through a real update. The track's primary row measures the checkpoint load. The archived plan provides both the proof and timing recipes through the same pinned public Halo image.
