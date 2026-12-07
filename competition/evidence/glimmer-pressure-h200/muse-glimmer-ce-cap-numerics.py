"""Compare real Glimmer updates with native and allocator-triggered production CE."""

import argparse
import hashlib
import json
import math
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from accelerate import Accelerator
from safetensors.torch import save_file

from scripts.benchmarks.reference.launching import launch_env, render_config
from scripts.benchmarks.reference.rows import Point, load_rows

ROW = "muse-glimmer-30b-sft-lora-1gpu"
SEQUENCE = 16384
STEPS = 5
TILE_LOG = re.compile(
    r"Muse Glimmer uses (\d+)-row Torch cross-entropy tiles with (\d+) CUDA bytes available"
    r" for (\d+) logits at vocabulary width (\d+)"
)
MATCH_FIELDS = (
    "canonical_data_sha256", "batch_digests", "layout_digests", "data_verification",
    "order_verification", "parameter_steps", "stepped_parameters", "tokens_per_step_list",
    "samples_per_step_list", "initial_parameters_sha256", "captured_gradient_count",
    "captured_gradient_elements",
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(args):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This numeric diagnostic needs one CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    if args.fraction != 1.0:
        torch.cuda.memory.set_per_process_memory_fraction(args.fraction, device)
    fraction = torch.cuda.memory.get_per_process_memory_fraction(device)
    if abs(fraction - args.fraction) > 1e-9:
        raise RuntimeError("Unexpected effective PyTorch allocator cap")
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    original = Accelerator.clip_grad_norm_
    first = {}

    def observe(accelerator, parameters, max_norm, norm_type=2):
        if first:
            return original(accelerator, parameters, max_norm, norm_type)
        ordered = list(parameters)
        digest = hashlib.sha256()
        gradients = {}
        for index, param in enumerate(ordered):
            if not param.requires_grad:
                continue
            tensor = param.detach().cpu().contiguous()
            digest.update(json.dumps((index, list(tensor.shape), str(tensor.dtype))).encode())
            digest.update(memoryview(tensor.view(-1).view(torch.uint8).numpy()))
            if param.grad is not None:
                gradients[f"{index:04d}"] = param.grad.detach().cpu().contiguous()
        if not gradients:
            raise RuntimeError("First measured optimizer update has no gradients")
        norm = original(accelerator, ordered, max_norm, norm_type)
        save_file(gradients, args.vector)
        first.update(
            initial_parameters_sha256=digest.hexdigest(),
            captured_gradient_count=len(gradients),
            captured_gradient_elements=sum(g.numel() for g in gradients.values()),
            vector_sha256=digest_file(args.vector),
            first_preclip_norm=float(norm),
            fraction=fraction,
            device_total_bytes=total_bytes,
        )
        if args.deterministic:
            first["determinism"] = {
                "torch_algorithms": torch.are_deterministic_algorithms_enabled(),
                "torch_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                "flash_attention": os.environ.get("FLASH_ATTENTION_DETERMINISTIC"),
            }
        write_json(args.capture, first)
        return norm

    recorder = "scripts/benchmarks/reference/recording.py"
    sys.argv = [recorder, args.entry, str(args.config)]
    if args.deterministic:
        sys.argv.append("--full_determinism=true")
    with patch.object(Accelerator, "clip_grad_norm_", observe):
        runpy.run_path(recorder, run_name="__main__")


def measure(args):
    row = load_rows()[ROW]
    run = args.output.parent / "run"
    run.mkdir()
    values = launch_env(args.root, row, Point(SEQUENCE, 1), STEPS, run)
    config = run / "config.yaml"
    config.write_text(render_config(Path(row["config"]).read_text(), values))
    vectors = args.root / "vectors"
    vectors.mkdir(exist_ok=True)
    capture = run / "gradient-capture.json"
    command = [
        sys.executable, __file__, "record", str(config), row["script"],
        str(vectors / f"{args.label}.safetensors"), str(capture), str(args.fraction),
    ]
    if args.deterministic:
        command.append("--deterministic")
    training = run / "training.log"
    with training.open("w") as stream:
        subprocess.run(command, env=os.environ | row["env"] | values, stdout=stream, stderr=subprocess.STDOUT, check=True)
    recording = read_json(Path(values["REF_OUT"]))
    first = read_json(capture)
    dispatch = TILE_LOG.search(training.read_text())
    if (
        bool(dispatch) != (args.fraction < 1.0)
        or recording["num_steps"] != STEPS
        or recording["data_verification"]["result"] != "exact match"
        or recording["order_verification"]["canonical_rows_by_rank"] != {"0": list(range(STEPS))}
        or any(len(recording[key]) != STEPS for key in ("losses", "grad_norms"))
        or not all(math.isfinite(value) for value in recording["losses"] + recording["grad_norms"])
        or recording["parameter_steps"]["0"] != [1] * STEPS
        or recording["stepped_parameters"]["0"] != [728] * STEPS
        or first["captured_gradient_count"] != 728
        or (args.deterministic and first["determinism"] != {
            "torch_algorithms": True, "torch_warn_only": False, "flash_attention": "1",
        })
    ):
        raise RuntimeError("Diagnostic did not complete canonical updates, capture gradients and exercise the stated pressure path")
    result = {key: recording[key] for key in (
        "losses", "grad_norms", "peak_mem_allocated_gib", "peak_mem_reserved_gib", "batch_digests", "layout_digests",
        "data_verification", "order_verification", "parameter_steps", "stepped_parameters",
        "tokens_per_step_list", "samples_per_step_list",
    )}
    result.update(first, canonical_data_sha256=digest_file(Path(values["REF_CANON"])), steps=STEPS, label=args.label)
    if dispatch:
        tiles, available, logits, vocab = map(int, dispatch.groups())
        full = 3 * logits * 4
        bounded = logits * 2 + tiles * vocab * 4 * 4
        if logits != SEQUENCE * vocab or not bounded <= available < full:
            raise RuntimeError("The production tile dispatch did not follow its byte budget")
        result["first_dispatch"] = {
            "tile_rows": tiles, "headroom_bytes": available, "estimated_full_workspace_bytes": full,
            "estimated_bounded_workspace_bytes": bounded,
        }
    write_json(args.output, result)
    if args.assess_pairs:
        assess(args.root, args.output.with_name("numerics-audit.json"), args.deterministic)


def assess(root, output, deterministic):
    result_root = output.parent.parent
    runs = {}
    for index in (1, 2):
        for arm, label in (("baseline", "native"), ("candidate", "capped")):
            label = f"{label}-{index}"
            runs[label] = read_json(result_root / f"correctness-glimmer-cap-{index}-00-{arm}" / "metrics.json")
    control = runs["native-1"]
    exact_fields = {field: all(item[field] == control[field] for item in runs.values()) for field in MATCH_FIELDS}
    all_first_losses_exact = all(item["losses"][0] == control["losses"][0] for item in runs.values())
    summarize = runpy.run_path(str(Path(__file__).with_name("muse_glimmer_pointwise_diagnostic.py")))["summarize_pair"]
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    pairs = [("native-1", "native-2"), ("capped-1", "capped-2")]
    pairs.extend((f"native-{index}", f"capped-{index}") for index in (1, 2))
    vectors = root / "vectors"
    gradient = {}
    losses = {}
    for left, right in pairs:
        sources = vectors / f"{left}.safetensors", vectors / f"{right}.safetensors"
        if any(digest_file(source) != runs[name]["vector_sha256"] for source, name in zip(sources, (left, right), strict=True)):
            raise RuntimeError("The gradient vector changed after first-step capture")
        key = f"{left}:{right}"
        gradient[key] = summarize(*sources)
        first, second = runs[left]["losses"], runs[right]["losses"]
        differences = [abs(a - b) / abs(a) for a, b in zip(first, second, strict=True)]
        losses[key] = {
            "first_loss_exact": first[0] == second[0],
            "max_relative_delta": max(differences),
            "mean_loss_relative_delta_from_step_2": abs(sum(second[1:]) / sum(first[1:]) - 1),
            "passes": first[0] == second[0] and max(differences) <= 0.05
            and abs(sum(second[1:]) / sum(first[1:]) - 1) <= 0.005,
        }
    stock_repeat = gradient["native-1:native-2"]
    floor = min(stock_repeat["cosine"], 0.9999494418957433)
    ceiling = max(stock_repeat["relative_l2"], 0.013840870545798108)
    cross = [f"native-{index}:capped-{index}" for index in (1, 2)]
    if deterministic:
        gradient_pass = all(pair["different_values"] == 0 for pair in gradient.values())
        loss_pass = all(item["losses"] == control["losses"] and item["grad_norms"] == control["grad_norms"]
                        for item in runs.values())
        bound = {"different_values": 0, "loss_and_grad_norm_traces": "exact"}
    else:
        gradient_pass = all(gradient[name]["cosine"] >= floor and gradient[name]["relative_l2"] <= ceiling for name in cross)
        loss_pass = all(losses[name]["passes"] for name in cross)
        bound = {"cosine_floor": floor, "relative_l2_ceiling": ceiling,
                 "source": "Same-allocation 16K×1 control repeat and earlier Glimmer stock-derived thresholds in ICE 7548394."}
    passed = all(exact_fields.values()) and all_first_losses_exact and gradient_pass and loss_pass
    write_json(output, {
        "scope": "One H200. Two uncapped native controls and two capped production tile runs on canonical 16K×1. Numeric diagnostic.",
        "deterministic": deterministic,
        "exact_fields": exact_fields, "runs": runs, "loss_pairs": losses, "gradient_pairs": gradient,
        "gradient_bound": bound,
        "status": "pass" if passed else "fail", "steps": STEPS,
    })
    if not passed:
        raise RuntimeError("Control parity, loss, or first-gradient diagnostic failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("measure")
    run.add_argument("root", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("label")
    run.add_argument("fraction", type=float)
    run.add_argument("--assess-pairs", action="store_true")
    run.add_argument("--deterministic", action="store_true")
    run.set_defaults(function=measure)
    capture = actions.add_parser("record")
    capture.add_argument("config", type=Path)
    capture.add_argument("entry")
    capture.add_argument("vector", type=Path)
    capture.add_argument("capture", type=Path)
    capture.add_argument("fraction", type=float)
    capture.add_argument("--deterministic", action="store_true")
    capture.set_defaults(function=record)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
