"""Audit the Qwen3.5 native LoRA pairs using the exact baseline's loss/noise checks."""

import argparse
import ast
import csv
import datetime as dt
import json
import math
import re
import statistics
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
WORKLOAD = "qwen35-4b-native-lora"
IDENTITY_KEYS = (
    "semantic_config_sha256",
    "canonical_sha256",
    "batch_digests",
    "layout_digests",
    "tokens_per_step_list",
    "samples_per_step_list",
    "order_verification",
    "data_verification",
    "stepped_parameters",
    "parameter_steps",
    "measured_from_step",
    "steady_tokens",
    "versions",
    "gpu_name",
)
TIMING_KEYS = (
    "tokens_per_second_per_gpu",
    "steady_wall_s",
    "whole_child_wall_s",
    "time_to_first_step_s",
    "peak_mem_allocated_gib",
    "peak_mem_reserved_gib",
)
LOCAL_ZONE = ZoneInfo("America/New_York")
UTC = dt.UTC
TRAIN_START = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) >>\s+Total optimization steps")


def read_gpu_samples(directory):
    logs = list(directory.glob("gpu-*-samples.csv"))
    if len(logs) != 1:
        return []
    samples = []
    with logs[0].open(newline="") as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            timestamp = dt.datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=LOCAL_ZONE)
            try:
                signals = {
                    k: float(row[v].split()[0])
                    for k, v in {
                        "utilization": "utilization.gpu [%]",
                        "sm_mhz": "clocks.current.sm [MHz]",
                        "temp_c": "temperature.gpu",
                        "power_w": "power.draw [W]",
                    }.items()
                }
            except ValueError:
                continue
            samples.append((timestamp.astimezone(UTC), signals))
    return samples


def estimated_window_telemetry(training, metrics, first_step, gpu_samples):
    start = TRAIN_START.search(training)
    if not start or not gpu_samples:
        return None
    # Transformers logs in UTC in the image and nvidia-smi records the node's wall clock.
    trainer_start = dt.datetime.strptime(start[1], "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=UTC)
    times = metrics["step_times_s"]
    begin = trainer_start + dt.timedelta(seconds=sum(times[: first_step - 1]))
    end = trainer_start + dt.timedelta(seconds=sum(times))
    active = [data for time, data in gpu_samples if begin <= time <= end and data["utilization"] > 50]
    if not active:
        return None
    return {
        "samples_over_50pct_gpu_util": len(active),
        "estimated_utc_interval": [begin.isoformat(), end.isoformat()],
        "sm_mhz_median": statistics.median(x["sm_mhz"] for x in active),
        "temperature_c_median": statistics.median(x["temp_c"] for x in active),
        "temperature_c_max": max(x["temp_c"] for x in active),
        "power_w_median": statistics.median(x["power_w"] for x in active),
    }


def pinned_checks(repo):
    code = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{BASE}:scripts/benchmarks/reference/judging.py"], text=True
    )
    constants = {
        "STEP1_LOSS_FLOOR",
        "LOSS_SERIES_FLOOR",
        "LOSS_SPREAD_FACTOR",
        "LOSS_BAND_FROM_STEP",
        "LOSS_BAND_LATE_SPREADS",
        "LOSS_MEAN_FLOOR",
        "LOSS_MEAN_SE_K",
        "NOISE_MARGIN",
        "NOISE_DEVIATIONS",
        "SIGNAL_FLOOR",
        "SIGNAL_SPREADS",
    }
    functions = {
        "_relative_band",
        "_has_finite_window",
        "check_step1_loss",
        "check_loss_band",
        "check_loss_mean",
        "repeat_deviation",
        "noise_margin",
        "is_within_noise",
        "check_signal_mean",
    }
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for item in ast.parse(code).body:
        is_constant = isinstance(item, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants for target in item.targets
        )
        is_check = isinstance(item, ast.FunctionDef) and item.name in functions
        if is_constant or is_check:
            body.append(item)
    scope = {"math": math, "statistics": statistics}
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), f"<{BASE} judging.py>", "exec"),
        scope,
    )
    return scope


def audit_point(
    directory,
    length,
    batch_label,
    checks,
    required_head_marker,
    pairs,
    metric,
    gpu_samples,
    prefix_directory,
    capacity_screen,
    require_fresh_cache=False,
):
    records = {arm: [] for arm in ("baseline", "candidate")}
    telemetry = {arm: [] for arm in records}
    for arm, runs in records.items():
        for block in range(1, pairs + 1):
            attempt = directory / f"measure-{WORKLOAD}-{length}x{batch_label}-{block:02}-{arm}"
            training = (attempt / "training.log").read_text()
            if "chunk_bwd_kernel_dqkwg" not in training:
                raise ValueError(f"{attempt.name} did not announce the Hopper FLA fallback")
            if arm == "candidate" and required_head_marker and required_head_marker not in training:
                raise ValueError(f"{attempt.name} did not record {required_head_marker!r}")
            data = json.loads((attempt / "metrics.json").read_text())
            if require_fresh_cache and data.get("fresh_compiler_cache") is not True:
                raise ValueError(f"{attempt.name} did not isolate its compiler caches")
            runs.append(data)
            start_step = (
                data["screen_measured_from_step"] if metric.startswith("screen_") else data["measured_from_step"]
            )
            telemetry[arm].append(estimated_window_telemetry(training, data, start_step, gpu_samples))
    base, head = records.values()
    batches = {item.get("batch", 1) for item in base + head}
    if len(batches) != 1 or (batch_label != "max" and batches != {int(batch_label)}):
        raise ValueError(f"{length}x{batch_label}: actual batch differs across launches: {batches}")
    (batch,) = batches
    for key in IDENTITY_KEYS:
        if any(item[key] != base[0][key] for item in base + head):
            raise ValueError(f"{length}x{batch_label}: mismatched {key}")
    if metric == "screen_tokens_per_second_per_gpu":
        window_start = base[0]["screen_measured_from_step"]
        if any(item["screen_measured_from_step"] != window_start for item in base + head):
            raise ValueError(f"{length}x{batch_label}: mismatched timing windows")
    else:
        window_start = base[0]["measured_from_step"]
    prefix_rows = None
    if prefix_directory is not None:
        path = prefix_directory / f"measure-{WORKLOAD}-{length}x{batch_label}-01-baseline" / "metrics.json"
        previous = json.loads(path.read_text())
        prefix_rows = previous["num_steps"]
        for key in ("batch_digests", "layout_digests"):
            if base[0][key]["0"][:prefix_rows] != previous[key]["0"]:
                raise ValueError(f"{length}x{batch_label}: first {prefix_rows} {key} differ from the prior allocation")
    base_loss, head_loss = ([run["losses"] for run in arm] for arm in (base, head))
    verdicts = {
        "step1": checks["check_step1_loss"]([x[0] for x in base_loss], [x[0] for x in head_loss]),
        "stepwise": [checks["check_loss_band"](base_loss, curve, None) for curve in head_loss],
    }
    if capacity_screen and pairs < checks["LOSS_MEAN_SE_K"][0][0]:
        first = checks["LOSS_BAND_FROM_STEP"] - 1
        verdicts["mean"] = {
            "evaluated": False,
            "reason": "The reference mean-loss check requires at least three measured launches per side.",
            "base_mean": statistics.fmean(statistics.fmean(curve[first:]) for curve in base_loss),
            "head_mean": statistics.fmean(statistics.fmean(curve[first:]) for curve in head_loss),
        }
    else:
        verdicts["mean"] = checks["check_loss_mean"](base_loss, head_loss)
    if not (
        verdicts["step1"]["pass"]
        and verdicts["mean"].get("pass", capacity_screen)
        and all(x["pass"] for x in verdicts["stepwise"])
    ):
        raise ValueError(f"{length}x{batch_label} loss checks: {verdicts}")
    rates = {arm: [run[metric] for run in values] for arm, values in records.items()}
    base_rates, head_rates = rates.values()
    pairs = list(zip(base, head, strict=True))

    def max_step_delta(key):
        if any(len(left[key]) != len(right[key]) for left, right in pairs):
            raise ValueError(f"{length}x{batch_label}: lengths differ for {key}")
        return max(abs(a - b) for left, right in pairs for a, b in zip(left[key], right[key], strict=True))

    return {
        "gpu_name": base[0]["gpu_name"],
        "batch": batch,
        "capacity_screen": capacity_screen,
        "canonical_sha256": base[0]["canonical_sha256"],
        "matched_fields": IDENTITY_KEYS,
        "metric": metric,
        "measured_from_step": window_start,
        "matched_prior_prefix_rows": prefix_rows,
        "estimated_active_gpu_telemetry": telemetry,
        "loss_checks": verdicts,
        "first_losses": {arm: [run["losses"][0] for run in values] for arm, values in records.items()},
        "max_paired_loss_delta": max_step_delta("losses"),
        "max_paired_grad_norm_delta": max_step_delta("grad_norms"),
        "rates": rates,
        "median_paired_speedup": statistics.median(h / b for b, h in zip(base_rates, head_rates, strict=True)),
        "stock_noise_margin": checks["noise_margin"](base_rates, head_rates),
        "within_stock_noise": checks["is_within_noise"](base_rates, head_rates),
        "median_metrics": {
            arm: {metric: statistics.median(run[metric] for run in values) for metric in TIMING_KEYS}
            for arm, values in records.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("../halo-private"))
    parser.add_argument("--required-head-marker", default="")
    points_arg = parser.add_mutually_exclusive_group()
    points_arg.add_argument("--seq", type=int, choices=(1024, 2048, 4096, 8192, 16384, 32768), action="append")
    points_arg.add_argument("--point", action="append", help="a measured key such as 1024x4 or 16384xmax")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--capacity-screen", action="store_true")
    parser.add_argument("--matched-prefix-directory", type=Path)
    parser.add_argument("--require-fresh-compiler-cache", action="store_true")
    parser.add_argument(
        "--metric", choices=(TIMING_KEYS[0], "screen_tokens_per_second_per_gpu"), default=TIMING_KEYS[0]
    )
    args = parser.parse_args()
    checks = pinned_checks(args.repo)
    minimum_pairs = 2 if args.capacity_screen else checks["LOSS_MEAN_SE_K"][0][0]
    if args.pairs < minimum_pairs:
        parser.error(f"This audit requires at least {minimum_pairs} completed pairs")
    gpu_samples = read_gpu_samples(args.directory)
    if args.point:
        shapes = []
        for key in args.point:
            match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*|max)", key)
            if match is None:
                parser.error(f"invalid point: {key}")
            shapes.append((key, int(match[1]), match[2]))
    else:
        shapes = [(length, length, "1") for length in args.seq or (4096, 8192)]
    points = {
        key: audit_point(
            args.directory,
            length,
            label,
            checks,
            args.required_head_marker,
            args.pairs,
            args.metric,
            gpu_samples,
            args.matched_prefix_directory,
            args.capacity_screen,
            args.require_fresh_compiler_cache,
        )
        for key, length, label in shapes
    }
    (gpu,) = {point["gpu_name"] for point in points.values()}
    report = {"scope": f"Qwen3.5-4B custom native LoRA, one {gpu}", "points": points}
    (args.directory / "paired-audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
