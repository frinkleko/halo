"""Rebuild the supplementary single-H200 SFT table from archived ICE receipts."""

import __future__

import argparse
import ast
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
SCAN = "212dcb17e3fc5f2344d639a5ec072f122c895c37"
COMBINED = "8dfefd91ced72c78122eac536f2d42858b8a75c4"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
DATA_CHANGES = {
    "halo/data/pipeline/text_rows.py",
    "halo/data/preprocessed/preparation.py",
    "halo/data/preprocessed/tokenization.py",
}
POINTS = (
    (1024, 1, "7528829"),
    (1024, 106, "7647159"),
    (2048, 1, "7528829"),
    (2048, 54, "7548564"),
    (4096, 1, "7522277"),
    (4096, 27, "7549114"),
    (8192, 1, "7522277"),
    (8192, 14, "7648981"),
    (16384, 1, "7522277"),
    (16384, 6, "7545842"),
    (32768, 1, "7522277"),
    (32768, 3, "7544353"),
)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True)


def runtime_files(listing):
    return {path: blob for blob, path in (line.split("\t", 1) for line in listing.splitlines())}


def scoring(repo):
    """Load the pinned noise and speed functions without training dependencies."""
    source = git(repo, "show", f"{BASE}:scripts/benchmarks/reference/judging.py")
    functions = {"repeat_deviation", "noise_margin", "is_within_noise", "speedup", "geometric_mean"}
    constants = {"MIN_REPEATS", "NOISE_MARGIN", "NOISE_DEVIATIONS"}
    body = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and node.name in functions
        or isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets)
    ]
    scope = {"math": math, "statistics": statistics}
    exec(
        compile(
            ast.Module(body=body, type_ignores=[]),
            "<pinned Halo scoring>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return scope


def read_point(root, score, sequence, batch, job):
    directory = root / job
    pins = dict(line.split("=", 1) for line in (directory / "pins.txt").read_text().splitlines())
    expected_candidate = COMBINED if job in {"7647159", "7648981"} else SCAN
    if pins["baseline"] != BASE or pins["candidate"] != expected_candidate or pins["image"] != IMAGE:
        raise ValueError(f"{job}: unexpected runtime pins")
    inventory = (directory / "hardware.csv").read_text().splitlines()
    if len(inventory) != 1 or inventory[0].split(",")[0] != "NVIDIA H200":
        raise ValueError(f"{job}: expected one NVIDIA H200")
    attempts = [json.loads(line) for line in (directory / "attempts.jsonl").read_text().splitlines()]
    prepared = [launch for launch in attempts if launch["phase"] == "prepare"]
    if len(prepared) != 1 or prepared[0]["arm"] != "baseline" or prepared[0]["status"] != "pass":
        raise ValueError(f"{job}: expected canonical preparation by stock")
    plan = json.loads((directory / "plan.json").read_text())
    prefix = f"nemotron-lightning-native-lora-{sequence}x"
    (workload,) = [entry for entry in plan["workloads"] if entry["name"].startswith(prefix)]
    first, second = [], []
    for block in (1, 2, 3):
        for arm, receipts in (("baseline", first), ("candidate", second)):
            (launch,) = [
                entry
                for entry in attempts
                if entry["phase"] == "measure"
                and entry["name"] == workload["name"]
                and entry["arm"] == arm
                and entry["block"] == block
            ]
            metric = launch.get("metrics", {})
            if (
                launch["status"] != "pass"
                or metric.get("batch", 1) != batch
                or metric.get("num_steps") != 16
                or metric.get("tokens_per_step_list") != [sequence * batch] * 16
            ):
                raise ValueError(f"{job}: incomplete or mismatched launch at {sequence}×{batch}, {arm}, pair {block}")
            receipts.append(metric["tokens_per_second_per_gpu"])
    audit = json.loads((directory / "paired-audit.json").read_text())["points"][str(sequence)]
    checks = audit["loss_checks"]
    if not (checks["step1"]["pass"] and all(check["pass"] for check in checks["stepwise"] + checks["mean"])):
        raise ValueError(f"{job}: archived loss verdict failed")
    if audit["rates_by_pair"] != [[first[index], second[index]] for index in range(3)]:
        raise ValueError(f"{job}: audited and recorded token rates differ")
    return {
        "sequence": sequence,
        "batch": batch,
        "job": job,
        "warmup_before_timing": bool(workload.get("prime")),
        "candidate_commit": expected_candidate,
        "canonical_sha256": audit["canonical_sha256"],
        "throughput_by_pair": audit["rates_by_pair"],
        "raw_speedup": statistics.median(second) / statistics.median(first),
        "noise_margin": score["noise_margin"](first, second),
        "adjusted_speedup": score["speedup"](first, second),
        "peak_allocated_gib_by_arm": {
            arm: metrics["peak_mem_allocated_gib"] for arm, metrics in audit["metrics_medians_by_arm"].items()
        },
        "loss_checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    package = Path(__file__).resolve().parent
    parser.add_argument("--repo", default=".", type=Path)
    parser.add_argument("--receipts", default=package / "receipts", type=Path)
    args = parser.parse_args()
    scan = runtime_files((package / "scan-runtime-git-tree.txt").read_text())
    combined = runtime_files(git(args.repo, "ls-tree", "-r", "--full-tree", COMBINED, "--", "halo", "scripts"))
    changed = {path for path in scan.keys() | combined.keys() if scan.get(path) != combined.get(path)}
    if changed != DATA_CHANGES:
        raise ValueError(f"The two measured sources have unexpected runtime differences: {sorted(changed)}")
    score = scoring(args.repo)
    points = [read_point(args.receipts, score, *row) for row in POINTS]
    assessment = {
        "scope": "Supplementary single-H200 Nemotron Lightning EP1 LoRA SFT",
        "base_commit": BASE,
        "candidate_training_runtime_difference": sorted(changed),
        "image": IMAGE,
        "num_pairs_per_point": 3,
        "adjusted_geometric_mean_speedup": score["geometric_mean"]([point["adjusted_speedup"] for point in points]),
        "raw_geometric_mean_speedup": score["geometric_mean"]([point["raw_speedup"] for point in points]),
        "points": points,
    }
    sys.stdout.write(json.dumps(assessment, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
