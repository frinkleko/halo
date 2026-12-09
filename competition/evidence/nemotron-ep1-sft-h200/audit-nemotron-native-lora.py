"""Audit paired Lightning LoRA receipts offline using the pinned loss-check implementation."""

import __future__
import argparse
import ast
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Sequence

BASE = "65a4fa0bb0c45a475ff615d0eca736588af18eef"
POINTS = (4096, 8192)
ARMS = ("baseline", "candidate")
PAIR_FIELDS = (
    "batch_digests",
    "layout_digests",
    "tokens_per_step_list",
    "samples_per_step_list",
    "canonical_sha256",
    "semantic_config_sha256",
    "order_verification",
    "data_verification",
)
METRICS = (
    "tokens_per_second_per_gpu",
    "whole_child_wall_s",
    "time_to_first_step_s",
    "peak_mem_allocated_gib",
    "peak_mem_reserved_gib",
)


def stock_loss_checks(repository, base=BASE):
    source = subprocess.check_output(
        [
            "git",
            "-C",
            str(repository),
            "show",
            f"{base}:scripts/benchmarks/reference/judging.py",
        ],
        text=True,
    )
    constants = {
        "STEP1_LOSS_FLOOR",
        "LOSS_SERIES_FLOOR",
        "LOSS_BAND_FROM_STEP",
        "LOSS_BAND_LATE_SPREADS",
        "LOSS_MEAN_FLOOR",
        "LOSS_MEAN_SE_K",
        "LOSS_MEAN_SPREADS",
        "LOSS_SPREAD_FACTOR",
    }
    functions = {
        "_relative_band",
        "_has_finite_window",
        "check_step1_loss",
        "check_series",
        "check_window_mean",
        "check_loss_band",
        "check_loss_mean",
    }
    body = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in node.targets
        ):
            body.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            body.append(node)
    scope = {"math": math, "statistics": statistics, "Sequence": Sequence}
    exec(
        compile(
            ast.Module(body=body, type_ignores=[]),
            "<pinned Halo loss checks>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return scope


def audit_max_batch(directory, length, rows):
    capacities = {}
    observations = {}
    first_run = rows["baseline"][0]
    for arm in ARMS:
        root = directory / f"correctness-nemotron-native-max-fit-{length}-00-{arm}"
        report = json.loads((root / "metrics.json").read_text())
        maximum = report["largest_fitting_batch"]
        probes = {probe["batch"]: probe for probe in report["attempts"]}
        if len(probes) != len(report["attempts"]) or report["sequence"] != length:
            raise ValueError(f"{arm}: duplicate probes or incorrect sequence length")
        if maximum > 1 and probes.get(maximum, {}).get("outcome") != "fits":
            raise ValueError(f"{arm}: missing completed proof at batch {maximum}")
        if probes.get(maximum + 1, {}).get("outcome") != "does not fit" or not report["next_batch_cuda_oom"]:
            raise ValueError(f"{arm}: failed to prove the out-of-memory boundary at batch {maximum + 1}")
        for batch, probe in probes.items():
            attempt = root / f"batch-{batch}"
            status = json.loads((attempt / "launch-status.json").read_text())
            if status["outcome"] != probe["outcome"]:
                raise ValueError(f"{arm}: batch {batch} differs between the launch and search receipts")
            if probe["outcome"] == "fits":
                metrics = json.loads((attempt / "metrics.json").read_text())
                if (
                    batch > maximum
                    or metrics["batch"] != batch
                    or metrics["num_steps"] != first_run["num_steps"]
                    or metrics["canonical_sha256"] != first_run["canonical_sha256"]
                    or metrics["valid_training"] != 1
                ):
                    raise ValueError(f"{arm}: batch {batch} does not prove the recorded fit")
            elif probe["outcome"] == "does not fit":
                log = (attempt / "training.log").read_text(errors="replace").lower()
                if "cuda out of memory" not in log and "cuda error: out of memory" not in log:
                    raise ValueError(f"{arm}: batch {batch} failed without an explicit CUDA OOM")
            else:
                raise ValueError(f"{arm}: unexpected probe result for batch {batch}")
        capacities[arm] = maximum
        observations[arm] = report["attempts"]

    common = min(capacities.values())
    for arm in ARMS:
        for record in rows[arm]:
            if record["largest_common_batch"] != common or record["batch"] != common or record["valid_training"] != 1:
                raise ValueError(f"{arm}: a timed launch differs from the discovered fitting batch {common}")
            if any(record[field] != first_run[field] for field in ("num_steps", "parameter_steps", "stepped_parameters")):
                raise ValueError(f"{arm}: a timed launch changed optimizer-step counters")
    return {
        "largest_fitting_batch": capacities,
        "largest_common_batch": common,
        "next_batch_cuda_oom": True,
        "audited_probes": observations,
    }


def audit(directory, checks, points=POINTS, batch_label="1"):
    inventory = directory / "hardware.csv"
    scope = "Nemotron Lightning native EP1 LoRA"
    if inventory.is_file():
        devices = inventory.read_text().splitlines()
        if len(devices) != 1:
            raise ValueError(f"Expected one GPU in {inventory}, found {len(devices)}")
        device = devices[0].split(",", 1)[0].strip()
        scope += f" on one {device}"
    result = {"scope": scope, "points": {}}
    for length in points:
        rows = {
            arm: [
                json.loads(
                    (
                        directory
                        / f"measure-nemotron-lightning-native-lora-{length}x{batch_label}-{block:02}-{arm}"
                        / "metrics.json"
                    ).read_text()
                )
                for block in (1, 2, 3)
            ]
            for arm in ARMS
        }
        base, head = (rows[arm] for arm in ARMS)
        steps = base[0]["num_steps"]
        for run in base + head:
            if run["num_steps"] != steps or len(run["losses"]) != steps or len(run["grad_norms"]) != steps:
                raise ValueError(f"{length}: inconsistent number of training updates and samples")
            for field in ("parameter_steps", "stepped_parameters"):
                if run.get(field) != base[0].get(field):
                    raise ValueError(f"{length}: repeat differs on {field}")
        for field in PAIR_FIELDS:
            if any(item[field] != base[0][field] for item in base + head):
                raise ValueError(f"{length}: repeat differs on {field}")
        if batch_label not in ("1", "max"):
            for item in base + head:
                if item["batch"] != int(batch_label) or item["valid_training"] != 1:
                    raise ValueError(f"{length}: repeat differs from the stated fixed batch {batch_label}")
                if any(item[field] != base[0][field] for field in ("num_steps", "parameter_steps", "stepped_parameters")):
                    raise ValueError(f"{length}: the fixed-batch launch changed optimizer-step counters")
        base_losses = [item["losses"] for item in base]
        head_losses = [item["losses"] for item in head]
        if "check_loss_band" in checks:
            stepwise = [checks["check_loss_band"](base_losses, run, None) for run in head_losses]
            mean = [checks["check_loss_mean"](base_losses, head_losses)]
        else:
            stepwise = [
                checks["check_series"](
                    base_losses,
                    run,
                    checks["LOSS_BAND_FROM_STEP"],
                    checks["LOSS_SERIES_FLOOR"],
                )
                for run in head_losses
            ]
            mean = [
                checks["check_window_mean"](
                    base_losses,
                    run,
                    checks["LOSS_BAND_FROM_STEP"],
                    checks["LOSS_MEAN_FLOOR"],
                )
                for run in head_losses
            ]
        verdicts = {
            "step1": checks["check_step1_loss"](
                [run[0] for run in base_losses], [run[0] for run in head_losses]
            ),
            "stepwise": stepwise,
            "mean": mean,
        }
        if not (
            verdicts["step1"]["pass"]
            and all(item["pass"] for item in verdicts["stepwise"] + verdicts["mean"])
        ):
            raise ValueError(f"{length}: loss check failed {verdicts}")
        ratios = [h[METRICS[0]] / b[METRICS[0]] for b, h in zip(base, head)]
        result["points"][length] = {
            "unchanged_batch_and_layout_fields": PAIR_FIELDS,
            "canonical_sha256": base[0]["canonical_sha256"],
            "semantic_config_sha256": base[0]["semantic_config_sha256"],
            "loss_checks": verdicts,
            "max_paired_loss_absolute_difference": max(
                abs(a - b)
                for b0, h0 in zip(base, head)
                for a, b in zip(b0["losses"], h0["losses"])
            ),
            "max_paired_grad_norm_absolute_difference": max(
                abs(a - b)
                for b0, h0 in zip(base, head)
                for a, b in zip(b0["grad_norms"], h0["grad_norms"])
            ),
            "rates_by_pair": [
                [b0[METRICS[0]], h0[METRICS[0]]]
                for b0, h0 in zip(base, head)
            ],
            "paired_throughput_speedup": {
                "median": statistics.median(ratios),
                "pairs": ratios,
            },
            "metrics_medians_by_arm": {
                arm: {
                    metric: statistics.median(item[metric] for item in runs)
                    for metric in METRICS
                }
                for arm, runs in rows.items()
            },
        }
        if batch_label == "max":
            result["points"][length]["capacity"] = audit_max_batch(directory, length, rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("../halo-private"))
    parser.add_argument(
        "--base", help="Commit supplying the stock loss checks (default: receipt baseline)"
    )
    parser.add_argument("--point", type=int, action="append", help="Sequence length")
    parser.add_argument("--batch-label", default="1", help="Positive fixed batch size or the max-fit label")
    args = parser.parse_args()
    if args.batch_label != "max" and not (args.batch_label.isdecimal() and int(args.batch_label) > 0):
        parser.error("--batch-label needs a positive integer or max")
    pins = args.directory / "pins.txt"
    pinned_baseline = next(
        (line.partition("=")[2] for line in pins.read_text().splitlines() if line.startswith("baseline=")), None
    ) if pins.is_file() else None
    baseline = args.base or pinned_baseline or BASE
    result = audit(args.directory, stock_loss_checks(args.repo, baseline), args.point or POINTS, args.batch_label)
    result["loss_checks_baseline"] = subprocess.check_output(
        ["git", "-C", str(args.repo), "rev-parse", "--verify", f"{baseline}^{{commit}}"], text=True
    ).strip()
    (args.directory / "paired-audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
