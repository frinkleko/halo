#!/usr/bin/env python3
"""Build and compare the native Gemma 4 Hopper EP2 DPO workload."""

import argparse
import importlib.util
import json
import math
import os
import runpy
import statistics
import subprocess
import sys
from pathlib import Path

REFERENCE_ROW = "gemma4-26b-a4b-dpo-lora-ep8"
CUSTOM_ROW = "gemma4-26b-a4b-dpo-hopper-ep2"
SIGNALS = ("logps/chosen", "logps/rejected", "logits/chosen", "logits/rejected", "entropy", "mean_token_accuracy")


def build(config_path, data_dir, metrics_path, ranks):
    import yaml

    from scripts.benchmarks.reference.preference_data import write_dpo_length
    from scripts.benchmarks.reference.rows import load_rows

    config = yaml.safe_load(config_path.read_text())
    row = dict(load_rows()[REFERENCE_ROW], id=CUSTOM_ROW)
    batch = config["per_device_train_batch_size"]
    count = ranks * batch * config["max_steps"]
    sha = write_dpo_length(row, config, config["max_length"], data_dir, data_parallel_size=ranks, count=count)
    metadata = json.loads((data_dir / "build.json").read_text())
    if metadata["sha256"] != sha:
        raise ValueError("The canonical DPO receipt disagrees with its build record")
    records = [json.loads(line) for line in (data_dir / "canonical.jsonl").read_text().splitlines()]
    pairs = list(zip(records[0::2], records[1::2], strict=True))
    assert all(a["row"] == b["row"] for a, b in pairs)
    density = []
    for rank in range(ranks):
        shard = pairs[rank::ranks]
        for first in range(0, len(shard), batch):
            sequences = [seq for pair in shard[first:first + batch] for seq in pair]
            labels = [seq["labels"][1:] for seq in sequences]
            numerator = sum(value != -100 for label in labels for value in label)
            denominator = len(labels) * max(map(len, labels))
            density.append((numerator, denominator))
    metadata["scored_density"] = {
        "weighted": sum(a for a, _ in density) / sum(b for _, b in density),
        "range": [min(a / b for a, b in density), max(a / b for a, b in density)],
        "rank_batches": len(density),
    }
    metrics_path.write_text(json.dumps(metadata, indent=2) + "\n")


def measure(config_path, data_dir, result_dir, require_bounded, ranks):
    metrics_path = result_dir / "metrics.json"
    env = os.environ | {
        "REF_OUT": str(metrics_path),
        "REF_CANON": str(data_dir / "canonical.jsonl"),
        "REF_SIGNALS": ",".join(SIGNALS),
    }
    launcher = [sys.executable] if ranks == 1 else ["torchrun", "--standalone", f"--nproc_per_node={ranks}"]
    command = [
        *launcher,
        __file__,
        "_record",
        str(result_dir),
        "scripts/training/preference/dpo.py",
        str(config_path),
        f"--output_dir={result_dir / 'trainer'}",
    ]
    log = result_dir / "training.stdout"
    with log.open("w") as output:
        child = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT)
    stdout = log.read_text()
    if child.returncode:
        print(stdout[-14500:], file=sys.stderr)
        child.check_returncode()
    result = json.loads(metrics_path.read_text())
    if result["num_steps"] != 14 or result["data_parallel_size"] != ranks:
        raise ValueError(f"DPO must complete 14 steps across {ranks} data-parallel ranks")
    if result["data_verification"]["result"] != "exact match":
        raise ValueError(f"Canonical token and label mismatch: {result['data_verification']}")
    for key, series in {"loss": result["losses"], "grad_norm": result["grad_norms"], **result["signals"]}.items():
        if len(series) != 14 or not all(value is not None and math.isfinite(value) for value in series):
            raise ValueError(f"Missing or non-finite training values for {key}")
    result["bounded_active"] = "Gemma 4 DPO is projecting completion tokens in bounded row tiles" in stdout
    if result["bounded_active"] != require_bounded:
        raise ValueError(f"Wrong Gemma DPO path: bounded_active={result['bounded_active']}")
    counts = [int(path.read_text()) for path in sorted(result_dir.glob("bounded-rank-*.txt"))]
    if len(counts) != ranks or len(set(counts)) != 1 or bool(counts[0]) != require_bounded:
        raise ValueError(f"Missing or inconsistent bounded scoring counts across ranks: {counts}")
    result["bounded_steps_per_rank"] = counts
    metrics_path.write_text(json.dumps(result, indent=2) + "\n")


def _record(result_dir, trainer_arguments):
    count = 0
    if importlib.util.find_spec("halo.trainers.preference.gemma_dpo_head") is not None:
        from halo.trainers.preference.gemma_dpo_head import GemmaDPOHeadMixin

        original = GemmaDPOHeadMixin._score_gemma_completion

        def count_policy(self, projected, positions, targets, diagnostics, **kwargs):
            nonlocal count
            if diagnostics:
                count += 1
            return original(self, projected, positions, targets, diagnostics, **kwargs)

        GemmaDPOHeadMixin._score_gemma_completion = count_policy
    script = "scripts/benchmarks/reference/recording.py"
    sys.argv = [script, *trainer_arguments]
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        rank = os.environ.get("RANK", "0")
        (result_dir / f"bounded-rank-{rank}.txt").write_text(str(count) + "\n")


def audit(directory):
    runs = [json.loads(line) for line in (directory / "attempts.jsonl").read_text().splitlines()]
    arms = [[r["metrics"] for r in runs if r["phase"] == "measure" and r["status"] == "pass" and r["arm"] == arm]
            for arm in ("baseline", "candidate")]
    baseline, candidate = arms
    if len(baseline) != 3 or len(candidate) != 3:
        raise ValueError("Require all three paired Gemma launches")
    keys = ("batch_digests", "tokens_per_step_list", "samples_per_step_list", "config_sha256", "order_verification")
    inputs = {key: all(run[key] == baseline[0][key] for run in baseline + candidate) for key in keys}
    rows = {}
    for field in (*SIGNALS, "losses", "grad_norms"):
        before, after = [[r["signals"][field] if field in SIGNALS else r[field] for r in arm] for arm in arms]
        means = [[statistics.mean(values) for values in arm] for arm in (before, after)]
        rows[field] = {"baseline_means": means[0], "candidate_means": means[1],
                       "max_pairwise_step_delta": max(abs(x - y) for a, b in zip(before, after, strict=True)
                                                     for x, y in zip(a, b, strict=True))}
    accepted = {}
    # Use the checked-out reference kit's SIGNAL_FLOOR and SIGNAL_SPREADS for the row's two log-prob signals.
    for field in ("logps/chosen", "logps/rejected"):
        before = rows[field]["baseline_means"]
        margin = max(0.0125 * abs(statistics.median(before)), 3 * (max(before) - min(before)))
        low, high = min(before) - margin, max(before) + margin
        accepted[field] = {"band": [low, high], "pass": all(low <= value <= high
                          for value in rows[field]["candidate_means"])}
    throughput = [[r["tokens_per_second_per_gpu"] for r in arm] for arm in arms]
    output = {"identical_inputs": inputs, "diagnostics": rows, "reference_signal_bands": accepted,
              "peak_allocated_gib": [[r["peak_mem_allocated_gib"] for r in arm] for arm in arms],
              "throughput_tokens_sec_gpu": throughput,
              "median_pair_speedup": statistics.median(b/a for a, b in zip(*throughput, strict=True)),
              "active_path_confirmed": not any(r["bounded_active"] for r in baseline)
              and all(r["bounded_active"] for r in candidate)}
    (directory / "custom-gemma-dpo-audit.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    if not all(inputs.values()) or not output["active_path_confirmed"] or not all(x["pass"] for x in accepted.values()):
        raise ValueError("Gemma DPO paired inputs, activation, or reference signal bands failed")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_record":
        _record(Path(sys.argv[2]), sys.argv[3:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "measure"):
        action = actions.add_parser(name)
        action.add_argument("config", type=Path)
        action.add_argument("data", type=Path)
        action.add_argument("result", type=Path)
        action.add_argument("--ranks", type=int, default=2)
        if name == "measure":
            action.add_argument("--require-bounded", action="store_true")
    actions.add_parser("audit").add_argument("result", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.config, args.data, args.result, args.ranks)
    elif args.action == "measure":
        measure(args.config, args.data, args.result, args.require_bounded, args.ranks)
    else:
        audit(args.result)


if __name__ == "__main__":
    main()
