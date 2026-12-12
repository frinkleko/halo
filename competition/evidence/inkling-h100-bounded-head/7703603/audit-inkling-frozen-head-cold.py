"""Verify four independent cold Mini capacity replays and their wall budget."""

import argparse
import json
import runpy
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--sequence", type=int, choices=(16384, 32768), default=16384)
    args = parser.parse_args()
    source = args.output.parent.parent
    exact = runpy.run_path(str(Path(__file__).with_name("audit-inkling-ep2-production-bounded.py")))
    attempts, scores, canonical, signatures = [], [], set(), []
    for repeat in (1, 2):
        for arm in ("baseline", "candidate"):
            path = source / f"measure-{args.workload}-{repeat:02d}-{arm}"
            result = json.loads((path / "metrics.json").read_text())
            attempt = json.loads((path / "attempt.json").read_text())
            if result["sequence"] != args.sequence or result["batch"] != 1 or result["steps"] != 25:
                raise RuntimeError(f"Expected four 25-update replays at {args.sequence}×1")
            attempts.append({"arm": arm, "wall_s": attempt["wall_s"], "fit": result["fit_status"]})
            canonical.add(result["canonical_sha256"])
            if arm == "baseline":
                scores.append(
                    result["fit_status"] == "does not fit"
                    and any("CUDA out of memory" in line for line in result.get("failure_excerpt", ()))
                )
            elif result["fit_status"] == "fits":
                recording = json.loads((path / "recording.json").read_text())
                keys = tuple(key for key in exact["DATA_AND_TRAINING"] if key != "canonical_sha256")
                signatures.append({key: recording[key] for key in keys})
                attempts[-1]["peak_allocated_gib"] = result["peak_mem_allocated_gib"]
                scores.append(recording["num_steps"] == 25)
            else:
                scores.append(False)
    wall_s = sum(row["wall_s"] for row in attempts)
    reproducible = len(signatures) == 2 and signatures[0] == signatures[1] and len(canonical) == 1
    report = {
        "cold_replays": attempts,
        "same_candidate_training": reproducible,
        "verified_replays": sum(scores),
        "sum_wall_s": wall_s,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not reproducible or sum(scores) != 4 or wall_s > 1800:
        raise RuntimeError(f"The cold {args.sequence} replay did not reproduce both capacity outcomes within budget")


if __name__ == "__main__":
    main()
