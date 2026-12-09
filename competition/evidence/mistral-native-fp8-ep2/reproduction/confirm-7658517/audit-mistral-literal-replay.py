#!/usr/bin/env python3
"""Check and report the cold Mistral manifest replay receipt."""

import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
HEAD = "210baf9610caf8cbf1f318881fee288bc0fb0d7d"
MODEL = "mistralai/Mistral-Small-4-119B-2603"
REVISION = "a11f36bebf709121056b1dbcc943d1c6afbe494d"
ORDER = ("baseline", "candidate", "candidate", "baseline")


def audit(root):
    pins = dict(
        line.split("=", 1) for line in (root / "pins.txt").read_text().splitlines()
    )
    entries = [
        json.loads(line) for line in (root / "attempts.jsonl").read_text().splitlines()
    ]
    if (pins["baseline"], pins["candidate"]) != (BASE, HEAD):
        raise ValueError("Cold receipt source pins differ from the audited replay")
    if len(entries) != 5 or any(row["status"] != "pass" for row in entries):
        raise ValueError(
            "Expected one successful preparation and four successful load commands"
        )
    prepare, *loads = entries
    if prepare["phase"] != "prepare" or tuple(row["arm"] for row in loads) != ORDER:
        raise ValueError("Replay order differs from prepare, stock, head, head, stock")
    staged = prepare["metrics"]
    if (staged["id"], staged["revision"]) != (MODEL, REVISION) or not staged[
        "indexed_only"
    ]:
        raise ValueError("Staging used unexpected inputs")
    measurements = []
    paired_loads = {1: {}, 2: {}}
    tokens = set()
    for row in loads:
        metrics = row["metrics"]
        kind = "bf16" if row["arm"] == "baseline" else "fp8"
        logfile = (root / row["log"]).read_text()
        if row["phase"] != "measure" or f"/{kind}/config.json" not in logfile:
            raise ValueError(f"{row['log']} does not show the expected {kind} input")
        if (
            (metrics["source"], metrics["revision"]) != (MODEL, REVISION)
            or not metrics["requested_page_eviction"]
            or len(metrics["ranks"]) != 2
            or max(rank["seconds"] for rank in metrics["ranks"])
            != metrics["max_rank_seconds"]
        ):
            raise ValueError(f"Incomplete or inconsistent load receipt: {row['log']}")
        tokens.update(rank["tokenizer"] for rank in metrics["ranks"])
        load_s = metrics["max_rank_seconds"]
        paired_loads[row["block"]][row["arm"]] = load_s
        measurements.append(
            {
                "arm": row["arm"],
                "block": row["block"],
                "input_format": kind,
                "command_wall_s": row["wall_s"],
                "load_s": load_s,
            }
        )
    if len(tokens) != 1:
        raise ValueError("Tokenizer digests differ between ranks or load commands")

    with (root / "slurm.txt").open() as handle:
        allocation = next(csv.DictReader(handle, delimiter="|"))
    if (
        allocation["State"] != "COMPLETED"
        or "gres/gpu:h200=2" not in allocation["AllocTRES"]
    ):
        raise ValueError("The audited two-H200 allocation did not complete")
    hours, minutes, seconds = map(int, allocation["Elapsed"].split(":"))
    allocation_wall = hours * 3600 + minutes * 60 + seconds
    replay_wall = (
        datetime.fromisoformat(loads[-1]["ended_at"])
        - datetime.fromisoformat(prepare["started_at"])
    ).total_seconds()
    speedups = [pair["baseline"] / pair["candidate"] for pair in paired_loads.values()]
    return dict(
        job=allocation["JobID"],
        source_pins=pins,
        checkpoint=staged,
        prepare_runner_wall_s=prepare["wall_s"],
        load_commands=measurements,
        cold_prepare_through_four_loads_wall_s=replay_wall,
        allocation_wall_s=allocation_wall,
        replay_budget_remaining_s=1800 - replay_wall,
        allocation_budget_remaining_s=1800 - allocation_wall,
        two_pair_cold_speedups=speedups,
        two_pair_cold_median=statistics.median(speedups),
        tokenizer_sha256=tokens.pop(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.receipt), indent=2, allow_nan=False))
