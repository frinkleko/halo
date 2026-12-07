#!/usr/bin/env python3
"""Run prepared workloads serially on one allocation and keep every attempt."""

import argparse
import datetime as dt
import json
import math
import os
import re
import signal
import statistics
import subprocess
import time
from pathlib import Path

ARMS = ("baseline", "candidate")
FACTORIAL_ARMS = ("baseline", "first", "second", "candidate")
PARSERS = {"exit", "halo-bench", "halo-test", "json"}


def is_instrumented(spec):
    return spec.get("instrumented", "--comm_profile" in spec["argv"])


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def quantile(values, fraction):
    index = (len(values) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def summarize(values):
    values = sorted(values)
    median = statistics.median(values)
    return {
        "samples": len(values),
        "median": median,
        "mad": statistics.median(abs(value - median) for value in values),
        "min": values[0],
        "p95": quantile(values, 0.95),
        "max": values[-1],
    }


def attempt_metrics(parser, log, directory, ranks):
    if parser == "exit":
        return {}
    if parser == "json":
        with (directory / "metrics.json").open() as handle:
            result = json.load(handle)
        if not isinstance(result, dict):
            raise ValueError("metrics.json must hold an object")
        json.dumps(result, allow_nan=False)
        return result
    marker = "__HALO_BENCH__ " if parser == "halo-bench" else "__HALO_TEST_RESULT__ "
    with log.open(errors="replace") as handle:
        rows = [
            json.loads(line.split(marker, 1)[1]) for line in handle if marker in line
        ]
    if parser == "halo-test":
        if (
            len(rows) != 1
            or rows[0].get("status") != "pass"
            or not rows[0].get("checks")
        ):
            raise ValueError("Expected one passing Halo test record with checks")
        if not all(value is True for value in rows[0]["checks"].values()):
            raise ValueError("A Halo correctness check failed")
        return rows[0]
    if sorted(row["rank"] for row in rows) != list(range(ranks)):
        raise ValueError(
            f"Expected exactly one Halo benchmark record for each of {ranks} ranks"
        )
    if (
        any(row["world_size"] != ranks for row in rows)
        or len({row["key"] for row in rows}) != 1
    ):
        raise ValueError("Halo ranks disagree on workload or world size")
    if len({row["command"] for row in rows}) != 1:
        raise ValueError("Halo ranks disagree on command")
    by_rank = [row["metrics"] for row in sorted(rows, key=lambda row: row["rank"])]
    return {
        **by_rank[0],
        "benchmark_key": rows[0]["key"],
        "slowest_rank_cluster_tokens_per_second": min(
            row["cluster_tokens_per_second"] for row in by_rank
        ),
        "max_rank_peak_allocated_gib": max(row["peak_allocated_gb"] for row in by_rank),
        "max_rank_training_peak_allocated_gib": max(
            row["training_peak_allocated_gb"] for row in by_rank
        ),
        "by_rank": by_rank,
    }


def metric_at(metrics, key):
    for component in key.split("."):
        metrics = metrics[component]
    if type(metrics) not in (int, float) or not math.isfinite(metrics):
        raise ValueError(f"Metric {key} must be finite and numeric")
    return metrics


def plan_arms(plan):
    return FACTORIAL_ARMS if "factorial" in plan else ARMS


def paired_summary(rows, workloads, default_blocks, arms=ARMS):
    summary = {}
    for workload in workloads:
        key = workload["metric"]
        attempts = [
            row
            for row in rows
            if row["name"] == workload["name"] and row["phase"] == "measure"
        ]
        cells = [row for row in attempts if row["status"] == "pass"]
        all_blocks = set(range(1, workload.get("blocks", default_blocks) + 1))
        by_arm = {
            arm: {
                row["block"]: metric_at(row["metrics"], key)
                for row in cells
                if row["arm"] == arm
            }
            for arm in arms
        }
        base = by_arm["baseline"]
        blocks = sorted(set.intersection(*(set(by_arm[arm]) for arm in arms)))
        ratios = {}
        for arm in arms[1:]:
            ratios[arm] = {
                str(block): by_arm[arm][block] / base[block]
                if workload["direction"] == "higher"
                else base[block] / by_arm[arm][block]
                for block in blocks
            }
        speedups = ratios["candidate"]
        summary[workload["name"]] = {
            "metric": key,
            "direction": workload["direction"],
            "paired_blocks": speedups,
            "failed_or_incomplete_blocks": sorted(all_blocks - set(blocks)),
            "speedup": summarize(speedups.values()) if speedups else None,
            **{
                arm: summarize(values.values())
                for arm, values in by_arm.items()
                if values
            },
        }
        if arms == FACTORIAL_ARMS:
            interaction = {
                block: speedup / (ratios["first"][block] * ratios["second"][block])
                for block, speedup in speedups.items()
            }
            summary[workload["name"]]["factorial"] = {
                "speedups_by_arm": ratios,
                "interaction_by_block": interaction,
                "interaction": summarize(interaction.values()) if interaction else None,
            }
        if workload.get("regressions"):
            by_attempt = {(row["arm"], row["block"]): row["metrics"] for row in cells}
            failures = []
            for arm in arms[1:]:
                for block in sorted(base.keys() & by_arm[arm].keys()):
                    for metric, limits in workload["regressions"].items():
                        before = metric_at(by_attempt[("baseline", block)], metric)
                        after = metric_at(by_attempt[(arm, block)], metric)
                        if before <= 0 or not limits.get(
                            "min", 0
                        ) <= after / before <= limits.get("max", math.inf):
                            failures.append(
                                {
                                    "arm": arm,
                                    "block": block,
                                    "metric": metric,
                                    "baseline": before,
                                    "candidate": after,
                                    "allowed_ratio": limits,
                                }
                            )
            summary[workload["name"]]["regression_failures"] = failures
    return summary


def schedule(plan):
    arms = plan_arms(plan)
    for spec in plan.get("prepare", []):
        yield spec, "baseline", None, "prepare"
    for spec in plan.get("correctness", []):
        for arm in arms:
            yield spec, arm, None, "correctness"
    for spec in plan["workloads"]:
        if spec.get("prime", False):
            for arm in arms:
                yield spec, arm, None, "prime"
        for block in range(1, spec.get("blocks", plan["blocks"]) + 1):
            if arms == FACTORIAL_ARMS:
                order = [arms[(offset + block - 1) % 4] for offset in (0, 1, 3, 2)]
            else:
                order = arms if block % 2 else arms[::-1]
            for arm in order:
                yield spec, arm, block, "measure"


def validate_plan(plan):
    if "factorial" in plan:
        refs = plan["factorial"]
        if (
            not isinstance(refs, dict)
            or set(refs) != {"first", "second"}
            or any(not re.fullmatch(r"[0-9a-f]{40}", ref) for ref in refs.values())
        ):
            raise ValueError("factorial requires pinned first and second commit IDs")
    specs = [*plan.get("prepare", []), *plan.get("correctness", []), *plan["workloads"]]
    names = [spec["name"] for spec in specs]
    if len(names) != len(set(names)) or any(
        not re.fullmatch(r"[\w.-]+", name) for name in names
    ):
        raise ValueError("Every command needs a unique filename-safe name")
    if not plan["workloads"] or type(plan["blocks"]) is not int or plan["blocks"] < 1:
        raise ValueError("Set positive blocks and at least one workload")
    for spec in specs:
        if (
            spec.get("parser", "exit") not in PARSERS
            or not spec["argv"]
            or not all(isinstance(arg, str) and arg for arg in spec["argv"])
        ):
            raise ValueError(f"Invalid parser or argv for {spec['name']}")
        if spec["argv"][:2] == ["python", "-c"]:
            compile(spec["argv"][2], spec["name"], "exec")
        for key in ("timeout_s", "ranks", "blocks"):
            if key in spec and (type(spec[key]) is not int or spec[key] < 1):
                raise ValueError(
                    f"{spec['name']} requires a positive integer for {key}"
                )
        for arm, overrides in spec.get("arm_overrides", {}).items():
            if arm not in plan_arms(plan) or overrides.keys() - {"append_argv", "env"}:
                raise ValueError(f"Invalid arm overrides for {spec['name']}")
            if not all(
                isinstance(value, str) and value
                for value in overrides.get("append_argv", [])
            ):
                raise ValueError(
                    f"{spec['name']} requires nonempty string argv entries"
                )
        for key, tolerance in spec.get("parity", {}).items():
            if spec not in plan.get("correctness", []) or spec.get("parser") != "json":
                raise ValueError(
                    "Parity applies to correctness commands that write metrics.json"
                )
            if (
                not key
                or tolerance.keys() - {"atol", "rtol"}
                or not all(
                    type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for value in tolerance.values()
                )
            ):
                raise ValueError(f"Invalid tolerance for {key}")
    for spec in plan["workloads"]:
        if spec["direction"] not in {"higher", "lower"} or not spec["metric"]:
            raise ValueError(f"{spec['name']} requires a metric and direction")
    for spec in specs:
        for key in ("bounds", "regressions"):
            for name, bound in spec.get(key, {}).items():
                if (
                    not name
                    or not bound
                    or bound.keys() - {"min", "max"}
                    or any(
                        type(value) not in (int, float)
                        or not math.isfinite(value)
                        or (key == "regressions" and value < 0)
                        for value in bound.values()
                    )
                    or bound.get("min", -math.inf) > bound.get("max", math.inf)
                ):
                    raise ValueError(f"Invalid {key} for {name}")


def check_metric_bounds(spec, metrics):
    for name, bound in spec.get("bounds", {}).items():
        value = metric_at(metrics, name)
        if not bound.get("min", -math.inf) <= value <= bound.get("max", math.inf):
            raise ValueError(f"Metric {name} was {value}, outside {bound}")


def run_command(spec, arm, block, phase, root, repo, cache):
    label = f"{phase}-{spec['name']}-{block or 0:02d}-{arm}"
    directory = root / label
    directory.mkdir()
    log = directory / "stdout.log"
    substitutions = {
        "${RESULT_DIR}": str(directory),
        "${PILOT_ROOT}": str(repo.parent.parent),
    }
    argv = []
    overrides = spec.get("arm_overrides", {}).get(arm, {})
    for argument in [*spec["argv"], *overrides.get("append_argv", [])]:
        for token, value in substitutions.items():
            argument = argument.replace(token, value)
        argv.append(argument)
    arm_cache = cache / arm
    arm_cache.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": str(repo),
        "TRITON_CACHE_DIR": str(arm_cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(arm_cache / "inductor"),
        "XDG_CACHE_HOME": str(arm_cache / "xdg"),
        "HALO_TEST_TMPDIR": str(arm_cache / "halo-tests"),
        **spec.get("env", {}),
        **overrides.get("env", {}),
    }
    row = {
        "name": spec["name"],
        "phase": phase,
        "arm": arm,
        "block": block,
        "argv": argv,
        "cwd": str(repo),
        "started_at": now(),
        "log": str(log.relative_to(root)),
        "status": "failed",
    }
    print(label, row["started_at"], flush=True)
    started = time.monotonic()
    try:
        with log.open("w") as handle:
            proc = subprocess.Popen(
                argv,
                cwd=repo,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=spec.get("timeout_s", 600))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
            child_wall_s = time.monotonic() - started
            if proc.returncode:
                raise RuntimeError(f"Command exited {proc.returncode}")
        row["metrics"] = attempt_metrics(
            spec.get("parser", "exit"), log, directory, spec.get("ranks", 1)
        )
        json.dumps(row["metrics"], allow_nan=False)
        if phase in {"prime", "measure"}:
            if spec["metric"] == "wall_s":
                row["metrics"]["wall_s"] = child_wall_s
            if metric_at(row["metrics"], spec["metric"]) <= 0:
                raise ValueError("Ratio metrics must be strictly positive")
            for metric in spec.get("regressions", {}):
                if metric_at(row["metrics"], metric) < 0:
                    raise ValueError(f"Ratio metric {metric} must be nonnegative")
        check_metric_bounds(spec, row["metrics"])
        row["status"] = "pass"
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.TimeoutExpired,
    ) as error:
        row["error"] = str(error)
        row["timed_out"] = isinstance(error, subprocess.TimeoutExpired)
        row.pop("metrics", None)
    row["ended_at"] = now()
    row["wall_s"] = time.monotonic() - started
    write_json(directory / "attempt.json", row)
    print(label, row["status"], f"{row['wall_s']:.2f}s", flush=True)
    return row


def correctness_parity(spec, base, candidate):
    result = {}
    for key, tolerance in spec.get("parity", {}).items():
        first, second = metric_at(base, key), metric_at(candidate, key)
        bound = tolerance.get("atol", 0.0) + abs(first) * tolerance.get("rtol", 0.0)
        error = abs(first - second)
        result[key] = {
            "baseline": first,
            "candidate": second,
            "absolute_error": error,
            "limit": bound,
            "pass": error <= bound,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--pilot-root", type=Path, default=Path("/pilot"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    arms = plan_arms(plan)
    repos = {
        "baseline": args.baseline,
        "candidate": args.candidate,
        **plan.get("factorial", {}),
    }
    source_root = args.pilot_root / "arms"
    worktrees = {
        arm: source_root / arm
        if (source_root / arm).is_dir()
        else source_root / repos[arm]
        for arm in arms
    }
    rows = []
    parity = {}
    references = {}
    passed = True
    for spec, arm, block, phase in schedule(plan):
        row = run_command(
            spec,
            arm,
            block,
            phase,
            args.results,
            worktrees[arm],
            args.pilot_root / "cache" / "arms",
        )
        rows.append(row)
        with (args.results / "attempts.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        if row["status"] != "pass":
            passed = False
            if phase != "measure" or row.get("timed_out"):
                break
        if phase == "correctness" and arm == "baseline":
            references[spec["name"]] = row["metrics"]
        if phase == "correctness" and arm != "baseline" and spec.get("parity"):
            try:
                verdicts = correctness_parity(
                    spec, references[spec["name"]], row["metrics"]
                )
            except (ValueError, KeyError, TypeError) as error:
                verdicts = {"metrics": {"error": str(error), "pass": False}}
            key = f"{spec['name']}/{arm}" if arms == FACTORIAL_ARMS else spec["name"]
            parity[key] = verdicts
            if not all(value["pass"] for value in verdicts.values()):
                passed = False
                break
    workloads = paired_summary(rows, plan["workloads"], plan["blocks"], arms)
    passed = passed and not any(
        row.get("regression_failures") for row in workloads.values()
    )
    summary = {
        "commits": repos,
        "status": "pass" if passed else "failed",
        "attempts": len(rows),
        "parity": parity,
        "workloads": workloads,
    }
    write_json(args.results / "summary.json", summary)
    return int(summary["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
