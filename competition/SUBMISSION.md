# Submission

- Track `opt-mistral`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Category `weight-sync`
- Team lead @frinkleko

## Change

Read the Mistral static FP8 weights and inverse scales in the same expert range. Decode each bank directly into its BF16 destination without staging an FP32 bank.

## Result

Full checkpoint load on two H200s dropped from **59.05 to 32.81 seconds**, a **1.8000×** median paired speedup across three interleaved pairs. Each rank's complete parameter SHA-256 and the tokenizer digest match the shipped BF16 conversion. [Scores](evidence/mistral-native-fp8-ep2/summary.json)

An independent three-pair load measurement on the same production source reached **1.7002×**. Both full parameter digests and the tokenizer digest matched again. [Independent comparison](evidence/mistral-native-fp8-ep2/reproduction/confirm-7590581/reproduction-audit.json)

A second three-pair job timed the load through the first synchronized text logits, starting with the staged checkpoint. The launch medians were **84.27 and 39.53 seconds**, with a **2.132×** median paired speedup. Both ranks produced identical tokenizer, prompt and full logit digests in every pair. One pair with fresh DeepEP caches took **95.36 and 58.53 seconds**. [First-output audit](evidence/mistral-native-fp8-ep2/first-forward/first-forward-audit.json)

With staged checkpoints on two H200s, the first synchronized SFT optimizer update took **104.25 and 61.75 seconds** at the arm medians, with a **1.7244×** median paired speedup. The deterministic EP2 attention-LoRA proof matched all local adapter gradients and updated values byte for byte. [First SFT update](evidence/mistral-native-fp8-ep2/first-update/README.md)

Three independent ten-update pairs measured a **1.5283×** trainer-process speedup from staged checkpoints, with arm medians of **124.22 and 81.41 seconds**. The recorded traces matched. The steady window measured **1.0021×**. [Ten SFT updates](evidence/mistral-native-fp8-ep2/ten-updates/README.md)

## Reproduction

In the Hopper image, stage the benchmark script at a path outside both checkouts. Download the shards named by the pinned public index once and prepare the stock BF16 source with Halo's offline converter. Set `MISTRAL_LOAD_PROBE` to the staged script and `MISTRAL_LOAD_CHECKPOINT` to the BF16 directory on stock or the FP8 directory on the candidate. The full clean-cache run reproduced four loads in **29 minutes**, including setup and conversion. [Clean-cache plan and receipts](evidence/mistral-native-fp8-ep2/reproduction)

The helper runs the same download, stock conversion and four-load order on two H200s. It completed in **28 minutes 50 seconds** from fresh scratch. Mount both clean checkouts and an absolute node-local scratch directory with at least 450 GiB free. [Shared command receipt](evidence/mistral-native-fp8-ep2/reproduction/confirm-7590581/reproduction-audit.json)

```bash
bash competition/evidence/mistral-native-fp8-ep2/reproduction/reproduce.sh "$STOCK_CHECKOUT" "$PWD" "$HALO_SCRATCH"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
