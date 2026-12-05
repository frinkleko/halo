"""Run a candidate-only Glimmer capacity check with the stock recorder."""

import argparse
import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

from scripts.benchmarks.reference.launching import launch_env, render_config
from scripts.benchmarks.reference.rows import Point, load_rows

ROW = "muse-glimmer-30b-sft-lora-1gpu"
SEQUENCE = 32768
STEPS = 3
TILE = 1024


def record(recorder, entry, config, dispatch):
    assets = Path(__file__).resolve().parent
    loss = runpy.run_path(str(assets / "muse-glimmer-stock-ce-tiles.py"))
    ignore_index = loss["IGNORE_INDEX"]
    tiled = loss["TiledTorchLoss"].apply
    calls = []

    def bounded_loss(logits, labels, vocab_size, num_items_in_batch=None, ignore_index=ignore_index, shift_labels=None,
                     **kwargs):
        if (
            not logits.is_cuda or logits.dtype != torch.bfloat16 or not logits.is_contiguous()
            or logits.shape[-1] != vocab_size or ignore_index != loss["IGNORE_INDEX"]
        ):
            raise RuntimeError(f"Unexpected Glimmer logits {logits.shape}, {logits.dtype}, {logits.stride()}, "
                               f"{logits.device}, vocabulary {vocab_size}, ignore index {ignore_index}")
        if shift_labels is None:
            shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
        targets = shift_labels.reshape(-1).to(logits.device)
        denominator = None if num_items_in_batch is None else torch.as_tensor(num_items_in_batch, device=logits.device)
        flat_logits = logits.view(-1, vocab_size)
        if targets.numel() != flat_logits.shape[0] or (denominator is not None and denominator.numel() != 1):
            raise RuntimeError("Glimmer capacity check requires aligned labels and a scalar denominator")
        calls.append({"shape": list(logits.shape), "vocab": vocab_size, "tile_rows": TILE,
                      "reduction": "mean" if denominator is None else "sum"})
        return tiled(flat_logits, targets, denominator, TILE)

    sys.argv = [str(recorder), str(entry), str(config)]
    try:
        with patch.object(MuseGlimmerForConditionalGeneration, "loss_function", staticmethod(bounded_loss)):
            runpy.run_path(str(recorder), run_name="__main__")
    finally:
        dispatch.write_text(json.dumps(calls, indent=2) + "\n")


def measure(root, output):
    row = load_rows()[ROW]
    launch_dir = output.parent / "run"
    launch_dir.mkdir()
    values = launch_env(root, row, Point(SEQUENCE, 1), STEPS, launch_dir)
    config = launch_dir / "config.yaml"
    config.write_text(render_config(Path(row["config"]).read_text(), values))
    dispatch = launch_dir / "tiled-ce-dispatch.json"
    canonical_path = Path(values["REF_CANON"])
    with canonical_path.open("rb") as canonical:
        canonical_sha = hashlib.file_digest(canonical, "sha256").hexdigest()
    command = [sys.executable, __file__, "record", "scripts/benchmarks/reference/recording.py", row["script"],
               str(config), str(dispatch)]
    with (launch_dir / "training.log").open("w") as log:
        subprocess.run(command, env=os.environ | row["env"] | values, stdout=log, stderr=subprocess.STDOUT, check=True)

    recording = json.loads(Path(values["REF_OUT"]).read_text())
    calls = json.loads(dispatch.read_text())
    if (
        recording["num_steps"] != STEPS
        or len(calls) != STEPS
        or any(call["shape"][-2] != SEQUENCE or call["reduction"] != "mean" for call in calls)
        or recording["data_verification"]["result"] != "exact match"
        or recording["order_verification"]["canonical_rows_by_rank"] != {"0": list(range(STEPS))}
        or len(recording["losses"]) != STEPS
        or len(recording["grad_norms"]) != STEPS
        or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in recording["losses"] + recording["grad_norms"])
        or any(value <= 0 for value in recording["stepped_parameters"]["0"])
        or recording["parameter_steps"]["0"] != [1] * STEPS
    ):
        raise RuntimeError("The capacity smoke must complete three finite canonical updates with verified CE dispatch")
    metrics = {key: recording[key] for key in ("peak_mem_allocated_gib", "peak_mem_reserved_gib", "step_times_s",
                                              "losses", "grad_norms", "stepped_parameters")}
    metrics.update(steps=STEPS, tiled_ce_calls=len(calls), canonical_data_sha256=canonical_sha)
    output.write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    run = modes.add_parser("measure")
    run.add_argument("root", type=Path)
    run.add_argument("output", type=Path)
    launch = modes.add_parser("record")
    launch.add_argument("recorder", type=Path)
    launch.add_argument("entry", type=Path)
    launch.add_argument("config", type=Path)
    launch.add_argument("dispatch", type=Path)
    args = parser.parse_args()
    if args.command == "measure":
        measure(args.root, args.output)
    else:
        record(args.recorder, args.entry, args.config, args.dispatch)


if __name__ == "__main__":
    main()
