"""Build shared public inputs and measure real Qwen3.5-4B text LoRA using Halo's SFT recorder."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download

from scripts.benchmarks.reference.canonical import TOKENIZER_FILES
from scripts.benchmarks.reference.data import _build_token_rows
from scripts.benchmarks.reference.launching import DOES_NOT_FIT, classify_exit, search_max_batch
from scripts.benchmarks.reference.rows import data_dir, load_rows

DATA_REFERENCE = "qwen3.5-35b-a3b-sft-ep8"
WORKLOAD = "qwen35-4b-native-lora"
DEFAULT_LENGTHS = (4096, 8192)
LENGTHS = (1024, 2048, *DEFAULT_LENGTHS, 16384, 32768)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_template(path):
    config = yaml.safe_load(path.read_text())
    if not (config.get("text_only_model") and config.get("use_peft")):
        raise ValueError("Expected text-only Qwen3.5 LoRA")
    if any(config[key] != 1 for key in ("expert_parallel_size", "gradient_accumulation_steps")):
        raise ValueError("Expected one rank and one microbatch per optimizer step")
    return config


def write_json(path, receipt):
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def prepare(root, config_path, output, gpu, seq, requested_lengths, max_batch_tokens):
    config = load_template(config_path)
    if torch.cuda.device_count() != 1 or gpu not in torch.cuda.get_device_name(0):
        raise ValueError(f"This screen expects one {gpu}")
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 16 * 2**30:
        raise ValueError("Need at least 16 GiB free for the checkpoint and reference data")
    model = {"id": config["model_name_or_path"], "revision": config["model_revision"]}
    started = time.monotonic()
    snapshot = Path(
        snapshot_download(
            model["id"],
            revision=model["revision"],
            local_dir=root / "model",
            token=False,
            allow_patterns=[*TOKENIZER_FILES, "*.safetensors"],
            max_workers=6,
        )
    )
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = {name: (snapshot / name).stat().st_size for name in sorted(set(index["weight_map"].values()))}
    if not shards or min(shards.values()) <= 0:
        raise ValueError("The pinned checkpoint is incomplete")
    model_seconds = time.monotonic() - started
    source = load_rows()[DATA_REFERENCE]
    lengths = requested_lengths or ((seq,) if seq is not None else DEFAULT_LENGTHS)
    build_lengths = tuple(sorted(set(DEFAULT_LENGTHS) | set(lengths)))
    batch_limits = {length: max(1, max_batch_tokens // length) for length in build_lengths}
    row = {
        **source,
        "id": WORKLOAD,
        "model": model,
        "steps": config["max_steps"],
        "nproc": 1,
        "points": [{"seq": length, "batch": batch_limits[length]} for length in build_lengths],
        "max_batch_tokens": max(max_batch_tokens, max(build_lengths)),
    }
    started = time.monotonic()
    digests = _build_token_rows(row, config, root, lengths, data_parallel_size=1)
    receipt = {
        "model": model,
        "gpu_name": torch.cuda.get_device_name(0),
        "model_path": str(snapshot),
        "shards_bytes": shards,
        "model_prepare_s": model_seconds,
        "data_prepare_s": time.monotonic() - started,
        "dataset": row["dataset"],
        "canonical_sha256": digests,
        "batch_limits": {length: batch_limits[length] for length in lengths},
        "config_template_sha256": sha256(config_path),
    }
    write_json(root / "prepare.json", receipt)
    write_json(output, receipt)


def measure(
    root, config_path, output, seq, measure_from, record_wrapper, batch=1, probe_steps=None, fresh_compiler_cache=False
):
    config = load_template(config_path)
    prepared = json.loads((root / "prepare.json").read_text())
    if prepared["config_template_sha256"] != sha256(config_path):
        raise ValueError("The training config changed after preparation")
    data = data_dir(root, WORKLOAD, seq)
    canonical = data / "canonical.jsonl"
    expected_sha = prepared["canonical_sha256"][str(seq)]
    if sha256(canonical) != expected_sha:
        raise ValueError("Canonical data changed after preparation")
    if batch > prepared.get("batch_limits", {}).get(str(seq), 1):
        raise ValueError(f"Batch {batch} exceeds the prepared capacity for {seq} tokens")
    config.update(
        model_name_or_path=prepared["model_path"],
        dataset=str(data / "halo"),
        max_length=seq,
        per_device_train_batch_size=batch,
    )
    if probe_steps is not None:
        config["max_steps"] = probe_steps
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["output_dir"] = str(output.parent / "training")
    run_config = output.parent / "config.yaml"
    run_config.write_text(yaml.safe_dump(config, sort_keys=True))
    recording = output.parent / "recording.json"
    wrapper = [str(record_wrapper)] if record_wrapper is not None else []
    command = [
        sys.executable,
        *wrapper,
        "scripts/benchmarks/reference/recording.py",
        "scripts/training/sft.py",
        str(run_config),
    ]
    env = os.environ | {"REF_CANON": str(canonical), "REF_OUT": str(recording)}
    log = output.parent / "training.log"
    cache_context = (
        tempfile.TemporaryDirectory(prefix="qwen35-compiler-") if fresh_compiler_cache else contextlib.nullcontext()
    )
    with cache_context as cache, log.open("w") as stream:
        if cache is not None:
            for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH"):
                directory = Path(cache) / key.lower()
                directory.mkdir()
                env[key] = str(directory)
        started = time.monotonic()
        process = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        duration = time.monotonic() - started
    log_text = log.read_text()
    classification = classify_exit(process.returncode, log_text)
    write_json(
        output.parent / "launch-status.json",
        {
            "classification": classification,
            "returncode": process.returncode,
            "wall_s": duration,
        },
    )
    if process.returncode:
        if probe_steps is not None and classification == DOES_NOT_FIT:
            return False
        sys.stderr.write(log_text[-6000:] + "\n")
        sys.stderr.flush()
        raise SystemExit(process.returncode)

    receipt = json.loads(recording.read_text())
    steps = config["max_steps"]
    tokens_per_step = seq * batch
    if receipt["num_steps"] != steps or receipt["tokens_per_step_list"] != [tokens_per_step] * steps:
        raise ValueError("The trainer changed the declared token workload")
    if receipt["data_verification"]["result"] != "exact match":
        raise ValueError(f"Canonical input/label mismatch: {receipt['data_verification']}")
    if receipt["order_verification"]["canonical_rows_by_rank"] != {"0": list(range(steps * batch))}:
        raise ValueError(f"Unexpected canonical order: {receipt['order_verification']}")
    diagnostics = (receipt["losses"], receipt["grad_norms"], receipt["step_times_s"])
    if not all(
        len(values) == steps and all(x is not None and math.isfinite(x) for x in values) for values in diagnostics
    ):
        raise ValueError("Incomplete or non-finite step diagnostics")
    updated = receipt["stepped_parameters"]["0"]
    if (
        receipt["parameter_steps"]["0"] != [1] * steps
        or len(updated) != steps
        or any(value <= 0 for value in updated)
        or not any(receipt["grad_norms"])
    ):
        raise ValueError("Expected one nonempty adapter optimizer update per step")
    if receipt["measured_from_step"] != 6 or receipt["steady_tokens"] != (steps - 5) * tokens_per_step:
        raise ValueError("The recorder used another steady-state boundary")
    if not 6 <= measure_from <= steps:
        raise ValueError("The selected timing window must start at the stock boundary or later")
    sample = slice(measure_from - 1, steps)
    screen_rate = sum(receipt["tokens_per_step_list"][sample]) / sum(receipt["step_times_s"][sample])

    receipt.update(
        scope=WORKLOAD,
        sequence=seq,
        batch=batch,
        canonical_sha256=expected_sha,
        semantic_config_sha256=config_sha,
        whole_child_wall_s=duration,
        valid_training=1,
        screen_measured_from_step=measure_from,
        screen_tokens_per_second_per_gpu=screen_rate,
        fresh_compiler_cache=fresh_compiler_cache,
    )
    write_json(output, receipt)
    return True


def probe_max_batches(root, config_path, output, max_probes, steps):
    prepared = json.loads((root / "prepare.json").read_text())
    results = {}
    for seq, limit in sorted((int(seq), limit) for seq, limit in prepared["batch_limits"].items()):
        history = []

        def fits(batch, seq=seq, history=history):
            directory = output.parent / f"{seq}x{batch}"
            directory.mkdir()
            success = measure(root, config_path, directory / "metrics.json", seq, 6, None, batch, steps)
            history.append({"batch": batch, "fits": success, "receipt": str(directory / "launch-status.json")})
            return success

        largest = search_max_batch(fits, max_probes, limit)
        results[seq] = {
            "found": largest,
            "probe_steps": steps,
            "prepared_limit": limit,
            "hit_prepared_limit": largest == limit,
            "probes": history,
        }
        write_json(output, results)
    write_json(root / "max-batches.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "probe-max", "measure"))
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seq", type=int, choices=LENGTHS)
    parser.add_argument("--prepare-lengths", type=int, choices=LENGTHS, nargs="+")
    parser.add_argument("--max-batch-tokens", type=int, default=0)
    parser.add_argument("--batch", default="1")
    parser.add_argument("--max-probes", type=int, default=10)
    parser.add_argument("--probe-steps", type=int, default=6)
    parser.add_argument("--measure-from", type=int, default=6)
    parser.add_argument("--gpu", choices=("H100", "H200"), default="H200")
    parser.add_argument("--record-wrapper", type=Path)
    parser.add_argument("--fresh-compiler-cache", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.config, args.output, args.gpu, args.seq, args.prepare_lengths, args.max_batch_tokens)
    elif args.mode == "probe-max":
        if not 6 <= args.probe_steps <= load_template(args.config)["max_steps"]:
            parser.error("probe steps must include the stock timing window and fit inside the measured schedule")
        probe_max_batches(args.root, args.config, args.output, args.max_probes, args.probe_steps)
    elif args.seq is not None:
        if args.batch == "max":
            selected = json.loads((args.root / "max-batches.json").read_text())
            batch = max(1, selected[str(args.seq)]["found"])
        elif args.batch.isdecimal() and int(args.batch) > 0:
            batch = int(args.batch)
        else:
            parser.error("batch must be a positive integer or max")
        measure(
            args.root,
            args.config,
            args.output,
            args.seq,
            args.measure_from,
            args.record_wrapper,
            batch,
            fresh_compiler_cache=args.fresh_compiler_cache,
        )
    else:
        parser.error("measure requires --seq")


if __name__ == "__main__":
    main()
