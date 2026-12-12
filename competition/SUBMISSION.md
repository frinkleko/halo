# Submission

- Track `opt-mistral`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Category `weight-sync`
- Team lead @frinkleko
- Planned public branch `opt-mistral/native-static-fp8`

## Change

Read the Mistral static FP8 weights and inverse scales in the same expert range. Decode each bank directly into its BF16 destination with a Triton kernel that uses FP32 registers for the scale multiplication. The proposal in Halo issue #282 describes native rank-local decoding. The related upstream PR uses per-expert eager decoding. [Public proposal](https://github.com/whitecircle/halo/issues/282) · [Related upstream implementation](https://github.com/whitecircle/halo/pull/419)

## Result

Full checkpoint load on two H200s dropped from **59.05 to 32.81 seconds**, a **1.8000×** median paired speedup across three interleaved pairs. Each rank's complete parameter SHA-256 and the tokenizer digest match the shipped BF16 conversion. [Scores](evidence/mistral-native-fp8-ep2/summary.json)

An independent three-pair load measurement on the same production source reached **1.7002×** with identical full parameter and tokenizer digests. Separate staged-checkpoint time to the first synchronized SFT update improved **1.7244×**, with exact adapter gradients and updates. Time through trainer exit after ten updates improved **1.5283×** with matching traces, and steady throughput measured **1.0021×**. The first-output receipt covers short text prompts and verifies full logit digests. [Independent load and hashes](evidence/mistral-native-fp8-ep2/reproduction/confirm-7590581/reproduction-audit.json) · [First logits](evidence/mistral-native-fp8-ep2/first-forward/first-forward-audit.json) · [First SFT update](evidence/mistral-native-fp8-ep2/first-update/README.md) · [Ten SFT updates](evidence/mistral-native-fp8-ep2/ten-updates/README.md)

## Reproduction

Use the Halo 1.3.0 Hopper image on one node with two H200s and follow the paired replay setup. Stage both checkpoint formats once, then run the manifest's command from each clean checkout. The helper selects the format from the checked-out commit. [Replay commands and separate hash verification](evidence/mistral-native-fp8-ep2/reproduction/README.md)

The literal command passed a four-launch cold replay with one public download and one stock BF16 conversion. It took **1437.41 s** through the last load and **1475 s** including allocation setup. The primary result times the loader after staging. The separate hash verification covers both ranks' complete parameters and the tokenizer vocabulary. [Literal cold replay](evidence/mistral-native-fp8-ep2/reproduction/confirm-7658517/reproduction-contract-audit.json) · [Parameter proof](evidence/mistral-native-fp8-ep2/reproduction/confirm-7590581/reproduction-audit.json)

```bash
bash "$MISTRAL_REPLAY_SCRIPT" --measure "$MISTRAL_REPLAY_STATE"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
