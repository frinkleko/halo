# Submission

- Track `opt-mistral`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Category `weight-sync`
- Team lead @frinkleko
- Planned public branch `opt-mistral/native-static-fp8`

## Change

Read the Mistral static FP8 weights and inverse scales in the same expert range. Decode each bank directly into its BF16 destination without staging an FP32 bank. The public proposal described native rank-local decoding. [Halo issue #282](https://github.com/whitecircle/halo/issues/282)

## Result

Full checkpoint load on two H200s dropped from **59.05 to 32.81 seconds**, a **1.8000×** median paired speedup across three interleaved pairs. Each rank's complete parameter SHA-256 and the tokenizer digest match the shipped BF16 conversion. [Scores](evidence/mistral-native-fp8-ep2/summary.json)

An independent three-pair load measurement on the same production source reached **1.7002×**. Both full parameter digests and the tokenizer digest matched again. [Independent comparison](evidence/mistral-native-fp8-ep2/reproduction/confirm-7590581/reproduction-audit.json)

A second three-pair job timed the load through the first synchronized text logits, starting with the staged checkpoint. The launch medians were **84.27 and 39.53 seconds**, with a **2.132×** median paired speedup. Both ranks produced identical tokenizer, prompt and full logit digests in every pair. One pair with fresh DeepEP caches took **95.36 and 58.53 seconds**. [First-output audit](evidence/mistral-native-fp8-ep2/first-forward/first-forward-audit.json)

With staged checkpoints on two H200s, the first synchronized SFT optimizer update took **104.25 and 61.75 seconds** at the arm medians, with a **1.7244×** median paired speedup. The deterministic EP2 attention-LoRA proof matched all local adapter gradients and updated values byte for byte. [First SFT update](evidence/mistral-native-fp8-ep2/first-update/README.md)

Three independent ten-update pairs measured a **1.5283×** trainer-process speedup from staged checkpoints, with arm medians of **124.22 and 81.41 seconds**. The recorded traces matched. The steady window measured **1.0021×**. [Ten SFT updates](evidence/mistral-native-fp8-ep2/ten-updates/README.md)

## Reproduction

Use the Halo 1.3.0 Hopper image on one node with two H200s, 32 host CPUs, 180 GiB host RAM and 450 GiB free on node-local scratch. Stage both checkpoint formats once, then run the manifest's command from each clean checkout. The helper selects the format from the checked-out commit. [Replay commands](evidence/mistral-native-fp8-ep2/reproduction/README.md)

The literal command passed a four-launch cold replay with one public download and one stock BF16 conversion. It took **23m57.41s** through the last load and **24m35s** including allocation setup. The earlier shared cold proof took **28m50s**. [Literal command receipt](evidence/mistral-native-fp8-ep2/reproduction/confirm-7658517/reproduction-contract-audit.json) · [Earlier shared receipt](evidence/mistral-native-fp8-ep2/reproduction/confirm-7590581/reproduction-audit.json)

```bash
bash "$MISTRAL_REPLAY_SCRIPT" --measure "$MISTRAL_REPLAY_STATE"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
