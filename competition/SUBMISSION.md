# Submission

- Track `opt-mistral`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Category `weight-sync`
- Team lead @frinkleko

## Change

Read the Mistral static FP8 weights and inverse scales in the same expert range. Decode each bank directly into its BF16 destination without staging an FP32 bank.

## Result

Full checkpoint load on two H200s dropped from **59.05 to 32.81 seconds**, a **1.8000×** median paired speedup across three interleaved pairs. Each rank's complete parameter SHA-256 and the tokenizer digest match the shipped BF16 conversion. [Scores](evidence/mistral-native-fp8-ep2/summary.json)

## Reproduction

Use the pinned release and run the attached same-allocation load plan in the Hopper image. The plan stages the BF16 conversion for stock, checks the full tensor digests and preserves the six measured launches. [Plan and scripts](evidence/mistral-native-fp8-ep2)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
