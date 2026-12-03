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

In the Hopper image, stage the benchmark script at a path outside both checkouts. Download the shards named by the pinned public index once and prepare the stock BF16 source with Halo's offline converter. Set `MISTRAL_LOAD_PROBE` to the staged script and `MISTRAL_LOAD_CHECKPOINT` to the BF16 directory on stock or the FP8 directory on the candidate. The full clean-cache run reproduced four loads in **29 minutes**, including setup and conversion. [Clean-cache plan and receipts](evidence/mistral-native-fp8-ep2/reproduction)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
