"""Check the first batch above the previously measured stock fit for one context length."""

import argparse
import json
import runpy
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sequence", type=int)
    parser.add_argument("batch", type=int)
    parser.add_argument("--steps", type=int, choices=(6, 32), default=6)
    args = parser.parse_args()

    measure = runpy.run_path(str(Path(__file__).with_name("qwen35-native-lora.py")))["measure"]
    metrics = args.output.with_name("training-metrics.json")
    fits = measure(args.root, args.config, metrics, args.sequence, 6, None, args.batch, probe_steps=args.steps)
    launch = json.loads(args.output.with_name("launch-status.json").read_text())
    result = {"sequence": args.sequence, "batch": args.batch, "steps_requested": args.steps, "fits": fits, **launch}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
