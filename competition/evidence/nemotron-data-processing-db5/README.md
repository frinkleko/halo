# Nemotron Lightning data processing across hosts

ICE `7512531` independently reproduced the CPU-only official `nemotron-3.5-lightning-data-processing-cpu16` row on an H100 host. Its three pairs scored 3,884.2 → 5,900.4 rows/s (**1.5191×**). Each arm used 16 pinned CPU workers and one discarded warm-up. Input, batch digest, cold-launch and whole-launch checks all passed. [Official report](h100-host/report.txt)

Separate clean checkouts and empty scratch roots finished the stock `measure` command in 79 s for the baseline and 71 s for the candidate. They produced the same batch digest and pinned sample and kit hashes. Ruff passed. The released-image conventions gate reported 766 passes, four tokenizer-cache skips and 4,148 passing subtests. [Cold baseline](h100-host/measure-base.json) · [Cold candidate](h100-host/measure-head.json)

Independent CPU allocation `7507243` scored 3,708.6 → 6,152.0 rows/s (**1.6588×**) with five pairs. All 23 changed rejection-sentinel tests passed. The first H100-host attempt `7507572` stopped during Micromamba setup when the shared home registry hit its quota. Its batch log is in the staging-failure archive. [CPU allocation report](cpu-allocation/report.txt)

Both successful runs measured `234ec4cd` on the untouched `db5cca3f` kit. The [primary H100 result](../nemotron-data-processing-h100/report.txt) has five measured pairs and supplies the submission manifest.
