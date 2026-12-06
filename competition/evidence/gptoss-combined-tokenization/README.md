# GPT-OSS tokenization in the combined checkout

ICE 7588898 measured the complete CPU tokenization row with three same-allocation pairs. On 16 pinned CPUs the combined commit `9b142144` reached 1.4672× against `db5cca3f`. Every repeat preserved input and batch digests and passed the stock cold-launch and whole-launch checks. [Stock report](report.txt)

The two-rank NCCL gather and singleton transport source match the separately measured weight-sync tree. The supplemental report retains its own source pin, the complete served-logprob oracle and the whole-RL throughput regression. [Weight-sync evidence](../gptoss-h200-bounded-interleave-reference)

Ruff and all 27 targeted data tests passed. The candidate CPU convention run passed 765 tests with four skips and one GPT-OSS pinned-routing gradient cosine failure on the key-projection bias. A prior pinned-image stock run shows the same assertion and displayed gradient values. [Combined conventions](conventions-head.txt) · [Stock conventions](conventions-stock.txt)
