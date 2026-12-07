"""Audit paired training recordings and fit limits from the Inkling EP2 probe."""

import argparse
import json
import re
import statistics
from pathlib import Path

EXACT_FIELDS = (
    "num_steps", "world_size", "data_parallel_size", "measured_from_step", "losses", "grad_norms",
    "tokens_per_step_list", "samples_per_step_list", "batch_digests", "layout_digests",
    "stepped_parameters", "parameter_steps", "signals", "order_verification", "data_verification",
)
ARMS = ("baseline", "candidate")
RATE = "steady_tokens_per_second_per_gpu"


def load(path):
    return json.loads(path.read_text())


def semantic_config(directory):
    lines = []
    for line in (directory / "config.yaml").read_text().splitlines():
        if line.startswith("output_dir:"):
            continue
        if line.startswith("dataset:"):
            line = re.sub(r"/inkling-ep2-cold-[a-zA-Z0-9]{8}/data/", "/inkling-ep2-cold/data/", line)
        lines.append(line)
    return lines


def compare_pair(directories):
    attempts = [load(path / "attempt.json") if (path / "attempt.json").is_file() else {} for path in directories]
    status = {arm: item.get("status", "missing") for arm, item in zip(ARMS, attempts)}
    if set(status.values()) != {"pass"}:
        return {"status": "incomplete", "attempt_status": status}

    base, head = [attempt["metrics"] for attempt in attempts]
    same_inputs = (all(base[key] == head[key] for key in ("canonical_sha256", "model", "sequence", "steps"))
                   and base.get("batch") == head.get("batch")
                   and semantic_config(directories[0]) == semantic_config(directories[1]))
    pair = {
        "same_inputs": same_inputs,
        "fit": [item.get("fit_status", "fits" if RATE in item else "unknown") for item in (base, head)],
        "launch_wall_s": [attempt["wall_s"] for attempt in attempts],
    }
    if pair["fit"] != ["fits", "fits"]:
        return pair | {"status": "fit-only" if same_inputs else "mismatch"}

    stock, candidate = [load(path / "recording.json") for path in directories]
    exact = {key: stock[key] == candidate[key] for key in EXACT_FIELDS}
    passed = same_inputs and all(exact.values()) and stock["data_verification"]["result"] == "exact match"
    return pair | {
        "status": "exact" if passed else "mismatch",
        "exact_fields": exact,
        "throughput_tokens_s_gpu": [base[RATE], head[RATE]],
        "raw_throughput_ratio": head[RATE] / base[RATE],
        "peak_allocated_gib": [item["peak_mem_allocated_gib"] for item in (stock, candidate)],
        "peak_reserved_gib": [item["peak_mem_reserved_gib"] for item in (stock, candidate)],
    }


def audit(receipt):
    plan = load(receipt / "plan.json")
    points = {}
    for spec in plan["workloads"]:
        name = spec["name"]
        pairs = [compare_pair([receipt / f"measure-{name}-{block:02d}-{arm}" for arm in ARMS])
                 for block in range(1, spec.get("blocks", plan["blocks"]) + 1)]
        ratios = [pair["raw_throughput_ratio"] for pair in pairs if pair["status"] == "exact"]
        points[name.rsplit("-", 1)[-1]] = {
            "pairs": pairs,
            "median_exact_paired_speedup": statistics.median(ratios) if len(ratios) == len(pairs) else None,
            "three_exact_timed_pairs": len(ratios) >= 3 and len(ratios) == len(pairs),
            "three_pairs_confirm_both_oom": len(pairs) >= 3 and all(
                pair["status"] == "fit-only" and pair["fit"] == ["does not fit", "does not fit"] for pair in pairs
            ),
        }
    return {"job": receipt.name, "scope": "custom quantized Inkling Mini EP2 LoRA", "points": points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.receipt), indent=2, allow_nan=False))
