"""Compare every fitted bounded Mini update with the same-allocation exact adapter."""

import argparse
import json
import runpy
import statistics
import sys
from pathlib import Path

UPDATES = 25
BASELINE = "8e497aeb"
DATA_AND_TRAINING = (
    "batch_digests", "layout_digests", "data_verification", "order_verification", "canonical_sha256",
    "losses", "grad_norms", "signals", "tokens_per_step_list", "samples_per_step_list", "stepped_parameters",
    "parameter_steps",
)
FIRST_UPDATE = (
    "head_input_sha256", "head_input_gradient_sha256", "optimizer_gradient_sha256", "optimizer_parameter_sha256",
    "local_gradients",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--repeats", type=int, choices=(3,), required=True)
    args = parser.parse_args(sys.argv[2:])
    results = args.output.parent.parent
    pins = dict(line.split("=", 1) for line in (results / "pins.txt").read_text().splitlines())
    if not pins["baseline"].startswith(BASELINE) or pins["candidate"] == pins["baseline"]:
        raise RuntimeError("Expected the latest private Inkling milestone and a separate production head source")
    witness = Path(__file__).with_name("inkling-ep2-production-bounded-witness.py")
    runpy.run_path(str(witness))["main"]()
    report = json.loads(args.output.read_text())
    ref = json.loads((results / "prepare-inkling-production-reference-16k-00-baseline" / "metrics.json").read_text())
    if ref["fit_status"] != "fits" or ref["steps"] != UPDATES or any(
        rank["mode"] != "exact-liger" or rank["head_calls"] != UPDATES for rank in ref["ranks"]
    ):
        raise RuntimeError("The same-allocation external reference did not exercise the exact head")
    native_ooms, exact = 0, []
    speeds = []
    for repeat, pair in enumerate(report["pairs"], 1):
        native_ooms += pair["baseline"]["fit"] == "oom"
        if pair["candidate"]["fit"] != "fits" or pair["candidate"]["completed_updates"] != UPDATES:
            continue
        path = results / f"measure-{args.workload}-{repeat:02d}-candidate"
        candidate = json.loads((path / "metrics.json").read_text())
        ranks = candidate["bounded_liger_by_rank"]
        valid_dispatch = len(ranks) == 2 and all(
            rank["forward"] == rank["backward"] == UPDATES and rank["kernels_warmed"] == rank["kernels_final"]
            for rank in ranks
        )
        training = {key: candidate[key] == ref[key] for key in DATA_AND_TRAINING}
        gradients = [
            {key: left[key] == right[key] for key in FIRST_UPDATE}
            for left, right in zip(candidate["ranks"], ref["ranks"], strict=True)
        ]
        exact.append(valid_dispatch and all(training.values()) and all(all(rank.values()) for rank in gradients))
        speeds.append(candidate["steady_tokens_per_second_per_gpu"])
        pair["production_validation"] = {"dispatch": valid_dispatch, "training": training, "first_updates": gradients}
    report.update(
        native_cuda_ooms=native_ooms,
        exact_bounded_25_update_fits=sum(exact),
        production_tokens_per_second_per_gpu=speeds,
        production_median_tokens_per_second_per_gpu=statistics.median(speeds) if speeds else None,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if native_ooms != args.repeats or sum(exact) != args.repeats:
        raise RuntimeError("The production candidate did not establish three exact 16K fits beyond the native boundary")


if __name__ == "__main__":
    if sys.argv[1:2] != ["audit-fit"]:
        raise SystemExit("Run audit-fit to verify the production measurements")
    main()
