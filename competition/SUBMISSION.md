# Submission

- Track `opt-mistral`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Category `weight-sync`
- Team lead @frinkleko
- Planned public branch `opt-mistral/native-static-fp8`

## Change

Read the Mistral static FP8 weights and inverse scales in the same expert range. Decode each bank directly into its BF16 destination with a Triton kernel that uses FP32 registers for the scale multiplication. The proposal in Halo issue #282 describes native rank-local decoding. The related upstream PR uses per-expert eager decoding. [Public proposal](https://github.com/whitecircle/halo/issues/282) · [Related upstream implementation](https://github.com/whitecircle/halo/pull/419)

## Result

Full checkpoint load on two H200s measured **57.96355 → 28.94195 s** at the arm medians and a **2.0027×** median paired gain across three interleaved pairs. Both arms materialize ordinary BF16. Each rank's full parameter SHA-256 and tokenizer vocabulary digest match stock. The clock covers the synchronized loader after the checkpoint formats are staged. [Paired load and hash audit](evidence/mistral-native-fp8-ep2/reproduction/integrated-runtime-audit.json)

The opt-in training mode keeps routed expert banks in static E4M3 and uses row tiles of Liger cross-entropy to bound FP32 loss workspace. The same runtime tree completed three 119B packed 8K attention-LoRA runs of ten updates on two H100s, using approximately **76.24 GiB** per GPU. The capacity receipts preserve the paired throughput regressions from related experiments. The historical first-logits and early-training measurements retain their original runtime pins. [Capacity recipe and receipts](evidence/mistral-tiled-liger-ce/README.md) · [Liger cross-entropy 0.8.4](https://github.com/linkedin/Liger-Kernel/blob/v0.8.4/src/liger_kernel/ops/cross_entropy.py) · [Historical measurements](evidence/mistral-native-fp8-ep2/reproduction/README.md#historical-measurements)

## Reproduction

Use the Halo 1.3.0 Hopper image on one node with two H200s and follow the paired replay setup. Stage both checkpoint formats once, then run the manifest's command from each clean checkout. The helper selects the format from the checked-out commit. [Replay commands and separate hash verification](evidence/mistral-native-fp8-ep2/reproduction/README.md)

The packed runtime completed the literal four-launch cold replay in **1723.471 s**, or **1763 s** including allocation setup. The first stock command completed **1526.187 s** after empty-cache staging began. [Literal cold audit](evidence/mistral-native-fp8-ep2/reproduction/integrated-runtime-audit.json) · [Cold receipts](evidence/mistral-native-fp8-ep2/reproduction/confirm-7710918/pilot-receipts.tar.gz)

```bash
bash "$MISTRAL_REPLAY_SCRIPT" --measure "$MISTRAL_REPLAY_STATE"
```

[Public writeup and benchmark overview](https://frinkleko-halo-competition-2026.static.hf.space/mistral.html).

Reused public sources are listed in the manifest. [Source 1](https://github.com/whitecircle/halo/issues/282) · [Source 2](https://github.com/linkedin/Liger-Kernel/blob/v0.8.4/src/liger_kernel/ops/cross_entropy.py)

[Redacted development trajectory archive](evidence/overall-trajectories.tar.gz).

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
