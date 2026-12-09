"""Search native Lightning SFT capacity and measure the common largest batch."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.benchmarks.reference.launching import DOES_NOT_FIT, FITS, search_max_batch

WORKLOAD = "nemotron-native-max-fit"


def launch(root, config, output, sequence, batch):
    script = Path(__file__).with_name("nemotron-native-lora.py")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(script), "measure", str(root), str(config), str(output), "--seq", str(sequence)]
    with (output.parent / "launcher.log").open("w") as log:
        status = subprocess.run([*command, "--batch", str(batch)], stdout=log, stderr=subprocess.STDOUT, check=False)
    record = output.parent / "launch-status.json"
    if not record.is_file():
        raise RuntimeError((output.parent / "launcher.log").read_text()[-3500:])
    outcome = json.loads(record.read_text())["outcome"]
    if status.returncode == 0 and outcome == FITS and output.is_file():
        return outcome
    if outcome == DOES_NOT_FIT:
        trace = (output.parent / "training.log").read_text(errors="replace").lower()
        if "cuda out of memory" in trace or "cuda error: out of memory" in trace:
            return outcome
    raise RuntimeError((output.parent / "launcher.log").read_text()[-3500:])


def discover(args):
    attempts = []
    outcomes = {}

    def fits(batch):
        if batch in outcomes:
            return outcomes[batch] == FITS
        target = args.output.parent / f"batch-{batch}" / "metrics.json"
        outcome = launch(args.root, args.config, target, args.sequence, batch)
        outcomes[batch] = outcome
        record = {"batch": batch, "outcome": outcome, "receipt": str(target.parent.name)}
        if outcome == FITS:
            metrics = json.loads(target.read_text())
            record["peak_allocated_gib"] = metrics["peak_mem_allocated_gib"]
            record["peak_reserved_gib"] = metrics["peak_mem_reserved_gib"]
        attempts.append(record)
        return outcome == FITS

    # A starting guess saves low-batch warm-ups. Fall back to two if it fails.
    max_probes = 2 * args.cap.bit_length()
    maximum = search_max_batch(fits, max_probes=max_probes, limit=args.cap, start=args.start)
    if not maximum and args.start > 2:
        maximum = search_max_batch(fits, max_probes=max_probes, limit=args.cap, start=2)
    maximum = maximum or 1
    next_oom = outcomes.get(maximum + 1) == DOES_NOT_FIT
    result = {
        "sequence": args.sequence,
        "largest_fitting_batch": maximum,
        "next_batch_cuda_oom": next_oom,
        "discovery_cap": args.cap,
        "previous_batch_one_job": args.batch_one_job,
        "search_start": args.start,
        "attempts": attempts,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not next_oom:
        raise ValueError(f"Search did not prove the failing boundary at batch {maximum + 1}: {attempts}")


def measure(args):
    receipts = args.output.parent.parent
    limits = {
        side: json.loads((receipts / f"correctness-{WORKLOAD}-{args.sequence}-00-{side}/metrics.json").read_text())
        for side in ("baseline", "candidate")
    }
    common = min(item["largest_fitting_batch"] for item in limits.values())
    if common == 1:
        raise ValueError("The common maximum is the previously measured batch-one point")
    if launch(args.root, args.config, args.output, args.sequence, common) != FITS:
        raise ValueError(f"The paired batch {common} stopped fitting after discovery")
    metrics = json.loads(args.output.read_text())
    metrics["largest_common_batch"] = common
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("discover", "measure"))
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sequence", type=int)
    parser.add_argument("--cap", type=int, default=8)
    parser.add_argument("--start", type=int, default=2)
    parser.add_argument("--batch-one-job", default="7522277")
    args = parser.parse_args()
    if not 2 <= args.start <= args.cap:
        parser.error("the starting batch must be between two and the search cap")
    if args.mode == "discover":
        discover(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
