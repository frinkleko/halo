"""Time or verify the first Mistral SFT update with the stock Halo recorder."""

import argparse
import hashlib
import json
import math
import os
import re
import runpy
import subprocess
import sys
import time
from pathlib import Path

RECORDER = "scripts/benchmarks/reference/recording.py"
TRAINER = "scripts/training/sft.py"
RANKS = ("0", "1")
STEPPED_ADAPTER_TENSORS = 360
STEP_FIELDS = (
    "config_sha256",
    "gpu_name",
    "versions",
    "batch_digests",
    "layout_digests",
    "tokens_per_step_list",
    "samples_per_step_list",
    "losses",
    "grad_norms",
    "parameter_steps",
    "stepped_parameters",
)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rank_receipt(recording, rank):
    return recording.with_name(f"first-update-rank-{rank}.json")


def record(halo_args):
    import torch
    from halo.trainers.distributed_trainer import DistributedTrainerMixin
    from torch.distributed.tensor import DTensor
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    model = None
    before, gradients, after = {}, {}, {}
    original_step = DistributedTrainerMixin.training_step

    def remember_model(trainer, wrapped, *args, **kwargs):
        nonlocal model
        model = wrapped
        return original_step(trainer, wrapped, *args, **kwargs)

    def fingerprint(tensor, require_finite=False):
        local = tensor.detach()
        if isinstance(local, DTensor):
            local = local.to_local()
        host = local.cpu().contiguous()
        if require_finite and not torch.isfinite(host).all().item():
            raise RuntimeError("Nonfinite adapter gradient")
        payload = host.reshape(-1).view(torch.uint8).numpy()
        return {"dtype": str(host.dtype), "shape": list(host.shape), "sha256": hashlib.sha256(payload).hexdigest()}

    def named_optimizer_parameters(optimizer):
        if model is None:
            raise RuntimeError("Optimizer stepped before a recorded Mistral training batch")
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        parameters = {}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                name = names.get(id(parameter))
                if name is None or ".lora_" not in name or name in parameters:
                    raise RuntimeError(f"Unexpected or repeated optimizer parameter {name!r}")
                parameters[name] = parameter
        return parameters

    def capture_before(optimizer, _args, _kwargs):
        for name, parameter in named_optimizer_parameters(optimizer).items():
            if name in before:
                raise RuntimeError(f"Adapter {name!r} entered more than one optimizer step")
            before[name] = fingerprint(parameter)
            gradients[name] = None if parameter.grad is None else fingerprint(parameter.grad, require_finite=True)

    def capture_after(optimizer, _args, _kwargs):
        for name, parameter in named_optimizer_parameters(optimizer).items():
            after[name] = fingerprint(parameter)

    DistributedTrainerMixin.training_step = remember_model
    pre = register_optimizer_step_pre_hook(capture_before)
    post = register_optimizer_step_post_hook(capture_after)
    try:
        sys.argv = [RECORDER, *halo_args]
        runpy.run_path(RECORDER, run_name="__main__")
    finally:
        pre.remove()
        post.remove()
        DistributedTrainerMixin.training_step = original_step

    if not before or before.keys() != gradients.keys() or before.keys() != after.keys():
        raise RuntimeError("Incomplete first-step adapter or gradient receipt")
    with_gradient = {name for name, grad in gradients.items() if grad is not None}
    changed = {name for name in before if before[name] != after[name]}
    if not changed or not changed <= with_gradient:
        raise RuntimeError("Expected a real update confined to adapters with gradients")
    rank = os.environ["RANK"]
    write_json(
        rank_receipt(Path(os.environ["REF_OUT"]), rank),
        {
            "rank": rank,
            "before": before,
            "gradients": gradients,
            "after": after,
            "stepped": len(with_gradient),
            "changed": len(changed),
        },
    )


def verify_commit(recorded_commit, expected, result_root):
    if recorded_commit == expected:
        return
    # ICE exports each verified Git ref without a .git directory.
    tree = Path.cwd()
    if recorded_commit is None and tree.parent.name == "arms" and tree.name in {"baseline", "candidate"}:
        pins = (result_root / "pins.txt").read_text().splitlines()
        if f"{tree.name}={expected}" in pins:
            return
    raise ValueError("The recording does not identify the requested checkout")


def first_step(recording):
    if "H200" not in recording["gpu_name"]:
        raise ValueError("The recording does not identify H200")
    if any(recording[key] != value for key, value in (("num_steps", 1), ("world_size", 2), ("data_parallel_size", 2))):
        raise ValueError("Expected one recorded SFT update on the two-rank EP2 layout")
    for key in ("losses", "grad_norms"):
        values = recording[key]
        if len(values) != 1 or values[0] is None or not math.isfinite(values[0]):
            raise ValueError(f"Missing or nonfinite first-step {key}")
    if recording["samples_per_step_list"] != [2] or recording["tokens_per_step_list"] != [1074]:
        raise ValueError("The first batch differs from the pinned 1K-cap UltraChat fixture")
    for key in ("batch_digests", "layout_digests", "stepped_parameters", "parameter_steps"):
        if set(recording[key]) != set(RANKS) or any(len(items) != 1 for items in recording[key].values()):
            raise ValueError(f"Expected one {key} record per rank")
    if any(
        recording["parameter_steps"][rank] != [1] or recording["stepped_parameters"][rank] != [STEPPED_ADAPTER_TENSORS]
        for rank in RANKS
    ):
        raise ValueError("Expected one optimizer invocation with 360 stepped adapter tensors on each rank")
    seconds = recording["time_to_first_step_s"]
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Missing synchronized time to first update")
    return {key: recording[key] for key in STEP_FIELDS}


def launch(args, directory, *, proof):
    directory.mkdir()
    recording_path = directory / "recording.json"
    command = ["torchrun", "--standalone", "--nproc-per-node=2"]
    if proof:
        command.extend([str(Path(__file__).resolve()), "_record"])
    else:
        command.append(RECORDER)
    command.extend(
        [
            TRAINER,
            str(args.config),
            f"--model_name_or_path={args.checkpoint}",
            "--frozen_quantized_experts=false",
            "--max_steps=1",
            "--full_determinism=true",
            f"--output_dir={directory / 'training'}",
        ]
    )
    start = time.monotonic()
    stdout = directory / "training.stdout"
    with stdout.open("w") as log:
        subprocess.run(
            command,
            env={**os.environ, "REF_OUT": str(recording_path)},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    elapsed = time.monotonic() - start
    recording = read_json(recording_path)
    verify_commit(recording["halo_commit"], args.commit, args.result.parent.parent)
    if "method=lazy_safetensors" not in stdout.read_text():
        raise ValueError("Expected both arms to use the ordinary EP lazy loader")
    signature = first_step(recording)
    metrics = {
        "time_to_first_step_s": recording["time_to_first_step_s"],
        "trainer_process_wall_s": elapsed,
        "peak_mem_allocated_gib": recording["peak_mem_allocated_gib"],
    }
    return metrics, signature


def proof_hashes(directory):
    results = {}
    for rank in RANKS:
        receipt = read_json(rank_receipt(directory / "recording.json", rank))
        with_gradient = sum(grad is not None for grad in receipt["gradients"].values())
        if (
            receipt["rank"] != rank
            or with_gradient != STEPPED_ADAPTER_TENSORS
            or receipt["stepped"] != STEPPED_ADAPTER_TENSORS
            or receipt["changed"] < 1
            or receipt["before"].keys() != receipt["gradients"].keys()
            or receipt["before"].keys() != receipt["after"].keys()
        ):
            raise ValueError(f"Incomplete adapter snapshot for rank {rank}")
        results[rank] = {
            key: hashlib.sha256(json.dumps(receipt[key], sort_keys=True).encode()).hexdigest()
            for key in ("before", "gradients", "after")
        }
    return results


def require_equal(before, after, label):
    different = before.keys() ^ after.keys()
    different.update(key for key in before.keys() & after.keys() if before[key] != after[key])
    if different:
        raise ValueError(f"{label} mismatch in {', '.join(sorted(different))}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_record":
        record(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prove", "time"))
    parser.add_argument("config", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    gate = parser.add_mutually_exclusive_group(required=True)
    gate.add_argument("--stock-aa", action="store_true")
    gate.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit) or args.mode == "time" and args.stock_aa:
        parser.error("Use the complete checkout commit and a proof reference for timing")
    reference = read_json(args.reference) if args.reference else None
    if args.mode == "time":
        if reference["commit"] != args.commit or reference["gate"] not in {"stock-aa", "stock-candidate"}:
            raise ValueError("The timing must use a passed proof of the exact checkout")
    elif reference is not None and reference["gate"] != "stock-aa":
        raise ValueError("The stock A/A gate must pass before the candidate proof")
    first = args.result.parent / "first"
    metrics, signature = launch(args, first, proof=args.mode == "prove")
    result = {"commit": args.commit, "signature": signature, **metrics}
    if args.mode == "prove":
        hashes = proof_hashes(first)
        result["rank_hashes"] = hashes
        if args.stock_aa:
            repeat = args.result.parent / "repeat"
            _, other_signature = launch(args, repeat, proof=True)
            require_equal(signature, other_signature, "Stock A/A training")
            require_equal(hashes, proof_hashes(repeat), "Stock A/A adapter bytes")
        else:
            require_equal(reference["signature"], signature, "Stock/candidate training")
            require_equal(reference["rank_hashes"], hashes, "Stock/candidate adapter bytes")
        result["gate"] = "stock-aa" if args.stock_aa else "stock-candidate"
    else:
        require_equal(reference["signature"], signature, "Proof/timed training")
    write_json(args.result, result)


if __name__ == "__main__":
    main()
