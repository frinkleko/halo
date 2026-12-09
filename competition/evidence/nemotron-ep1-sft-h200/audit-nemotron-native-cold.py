"""Audit the four independent Lightning cold launches against the tested 16K fixture."""

import argparse
import hashlib
import json
import math
import runpy
import statistics
from pathlib import Path

BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
PATH_FIELDS = ("dataset", "model_name_or_path", "output_dir")


def normalized_config(path):
    """Remove only the per-launch scratch paths before comparing trainer recipes."""
    return "\n".join(line for line in path.read_text().splitlines() if line.split(":", 1)[0] not in PATH_FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cold", type=Path)
    parser.add_argument("warm", type=Path)
    parser.add_argument("--repo", default=Path("../halo-private"), type=Path)
    args = parser.parse_args()

    audit = runpy.run_path(str(Path(__file__).with_name("audit-nemotron-native-lora.py")))
    checks = audit["stock_loss_checks"](args.repo, base=BASE)
    exact_fields = (
        *(field for field in audit["PAIR_FIELDS"] if field != "semantic_config_sha256"),
        "parameter_steps",
        "stepped_parameters",
        "world_size",
        "measured_from_step",
        "num_steps",
    )
    reference_paths = sorted(args.warm.glob("measure-*-16384x1-*-baseline/metrics.json"))
    reference = [json.loads(path.read_text()) for path in reference_paths]
    if len(reference) != 3:
        raise ValueError("Cold validation needs the three warm stock launches at 16K×1")
    reference_losses = [item["losses"] for item in reference]
    reference_preparation = json.loads(next(args.warm.glob("prepare-*/metrics.json")).read_text())
    normalized = normalized_config(reference_paths[0].with_name("config.yaml"))
    if any(normalized_config(path.with_name("config.yaml")) != normalized for path in reference_paths):
        raise ValueError("The 16K stock trainer recipes differ")

    canonical = reference[0]["canonical_sha256"]
    arms = {"baseline": [], "candidate": []}
    launch_roots = set()
    for arm in arms:
        paths = sorted(args.cold.glob(f"measure-*-{arm}/metrics.json"))
        if len(paths) != 2:
            raise ValueError(f"Expected two cold launches on {arm}, got {len(paths)}")
        for path in paths:
            metrics = json.loads(path.read_text())
            preparation = json.loads(path.with_name("preparation.json").read_text())
            launch_roots.add(preparation["model_path"])
            pinned_fields = ("model", "model_shards_bytes", "config_template_sha256", "dataset")
            if preparation["canonical_sha256"]["16384"] != canonical or any(
                preparation[key] != reference_preparation[key] for key in pinned_fields
            ):
                raise ValueError(f"{path.parent.name}: preparation differs from the warm fixture")
            if normalized_config(path.with_name("config.yaml")) != normalized or any(
                metrics[key] != prior[key] for key in exact_fields for prior in reference
            ):
                raise ValueError(f"{path.parent.name}: trainer recipe or recorded data differs")
            if metrics["valid_training"] != 1 or not 0 < metrics["cold_wall_s"] < 420:
                raise ValueError(f"{path.parent.name}: cold launch failed or exceeded seven minutes")
            if any(not math.isfinite(value) for key in ("losses", "grad_norms", "step_times_s") for value in metrics[key]):
                raise ValueError(f"{path.parent.name}: nonfinite training statistic")
            loss_checks = {
                "step1_loss": checks["check_step1_loss"]([row[0] for row in reference_losses], [metrics["losses"][0]]),
                "stepwise_loss": checks["check_loss_band"](reference_losses, metrics["losses"], None),
            }
            if not all(check["pass"] for check in loss_checks.values()):
                raise ValueError(f"{path.parent.name}: a pinned loss check failed: {loss_checks}")
            arms[arm].append({
                "launch": path.parent.name,
                "cold_wall_s": metrics["cold_wall_s"],
                "child_wall_s": metrics["whole_child_wall_s"],
                "tok_s_gpu": metrics["tokens_per_second_per_gpu"],
                "peak_gib": metrics["peak_mem_allocated_gib"],
                "model_fetch_s": preparation["model_seconds"],
                "data_build_s": preparation["data_seconds"],
                **loss_checks,
            })

    if len(launch_roots) != 4:
        raise ValueError("Each of the four cold launches must use its own model directory")
    pairs = list(zip(arms["baseline"], arms["candidate"]))
    report = {
        "validation_reference": f"{args.warm.name} 16384x1, three stock repeats",
        "canonical_sha256": canonical,
        "exact_fields": exact_fields,
        "excluded_scratch_path_fields": PATH_FIELDS,
        "normalized_config_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
        "unique_scratch_roots": len(launch_roots),
        "arms": {
            arm: {"launches": rows, "median_cold_wall_s": statistics.median(row["cold_wall_s"] for row in rows)}
            for arm, rows in arms.items()
        },
        "paired_cold_speedups": [base["cold_wall_s"] / head["cold_wall_s"] for base, head in pairs],
        "paired_steady_speedups": [head["tok_s_gpu"] / base["tok_s_gpu"] for base, head in pairs],
        "passed": True,
    }
    (args.cold / "cold-proof-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("paired_cold_speedups", "paired_steady_speedups", "passed")}))


if __name__ == "__main__":
    main()
