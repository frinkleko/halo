"""Record native Lightning SFT or offline GRPO LoRA with the pinned Halo recorder."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from huggingface_hub import snapshot_download
from scripts.benchmarks.reference.canonical import (
    MIN_TRAINED_LABELS,
    SOURCE_CHUNK_ROWS,
    TOKENIZER_FILES,
    build_preprocessing_config,
    build_provenance,
    load_row_tokenizer,
    load_source,
    publish_length,
    save_by_rank,
)
from scripts.benchmarks.reference.data import _build_token_rows
from scripts.benchmarks.reference.launching import classify_exit
from scripts.benchmarks.reference.recording import layout_digest
from scripts.benchmarks.reference.rollouts import write_grpo_offline_length
from scripts.benchmarks.reference.rows import data_dir, load_rows
from transformers import AutoConfig

from halo.data.collators.factory import select_data_collator
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.sources.paths import METADATA_FILE

REFERENCE = "nemotron-3.5-lightning-sft-ep8"
OFFLINE_REFERENCE = "nemotron-3.5-lightning-offline-grpo-ep8"
CUSTOM = "nemotron-3.5-lightning-native-lora-ep1"
OFFLINE_CUSTOM = "nemotron-3.5-lightning-native-offline-grpo-ep1"
LENGTHS = (4096, 8192)
SUPPORTED_LENGTHS = (1024, 2048, 4096, 6144, 8192, 16384, 32768)


def template(path, offline_grpo=False):
    config = yaml.safe_load(path.read_text())
    row = load_rows()[OFFLINE_REFERENCE if offline_grpo else REFERENCE]
    if config["model_name_or_path"] != row["model"]["id"] or config["model_revision"] != row["model"]["revision"]:
        raise ValueError("The native configuration moved the reference model pin")
    batch = row["points"][0]["batch"] if offline_grpo else 1
    if config["expert_parallel_size"] != 1 or config["per_device_train_batch_size"] != batch:
        raise ValueError(f"This workload requires EP1 and the pinned batch size {batch}")
    return config, row


def sha256_rewards(path):
    digest = hashlib.sha256()
    with path.open() as source:
        for record in source:
            rewards = json.loads(record)["rewards"]
            digest.update(json.dumps(rewards, separators=(",", ":")).encode())
            digest.update(b"\n")
    return digest.hexdigest()


def write_packed_artifact(rows, metadata, directory):
    splits = {"train": Dataset.from_list(rows), "test": Dataset.from_list(rows[:1])}
    save_by_rank(splits, 1, directory)
    write_stamped_sidecar(str(directory / METADATA_FILE), metadata)


def build_document_packing(row, config, root, lengths):
    """Bake stock BFD packs with document boundaries and record the expected native layout."""
    source = load_source(row["dataset"])
    source = source.select(range(min(len(source), SOURCE_CHUNK_ROWS)))
    results = {}
    for seq in lengths:
        tokenizer, model_path = load_row_tokenizer(row, config, seq)
        prep = replace(
            build_preprocessing_config(config, model_path, seq),
            pack_sequences=True,
            packing_strategy="bfd",
            num_shards=1,
        )
        baked = preprocess_dataset(source, tokenizer, prep)
        model_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        model_config._attn_implementation = config["attn_implementation"]
        collator = select_data_collator(
            tokenizer,
            train_on_completions_only=False,
            packing=True,
            model_config=model_config,
            emit_varlen_one_document=True,
        )
        rows, canonical, layouts, documents = [], [], [], []
        for example in baked["train"]:
            batch = collator([example])
            labels = batch["labels"][0]
            if int(labels.ne(-100).sum()) < MIN_TRAINED_LABELS:
                continue
            ids = batch["input_ids"][0]
            sizes = example["seq_lengths"]
            if "seq_idx" not in batch or int(batch["seq_idx"].unique().numel()) != len(sizes):
                raise ValueError("The training collator did not materialize packed Mamba document boundaries")
            if ids.numel() != sum(sizes):
                raise ValueError("The packed artifact and collated token count disagree")
            canonical.append(
                {"row": len(rows), "input_ids": ids.tolist(), "labels": labels.tolist(), "seq_lengths": sizes}
            )
            rows.append(example)
            layouts.append(layout_digest(batch))
            documents.append(sizes)
            if len(rows) == config["max_steps"]:
                break
        if len(rows) != config["max_steps"] or max(map(len, documents)) < 2:
            raise ValueError("The stock bake did not produce enough rows with actual packing")
        metadata = replace(baked["metadata"], total_train_examples=len(rows), total_test_examples=1)
        digest = publish_length(
            data_dir(root, row["id"], seq),
            canonical,
            partial(write_packed_artifact, rows, metadata),
            build_provenance(row, seq, 1, len(rows)),
        )
        results[seq] = {"sha256": digest, "layout_digests": layouts, "document_lengths": documents}
    return results


def prepare(root, config_path, output, lengths, *, document_packing=False, offline_grpo=False, batch_cap=1,
            gpu_family="H200"):
    config, row = template(config_path, offline_grpo)
    device = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or gpu_family not in device.name:
        raise ValueError(f"Expected one {gpu_family}, found {device.name}")
    root.mkdir(parents=True, exist_ok=True)
    disk_free = shutil.disk_usage(root).free
    if disk_free < 77 * 1024**3:
        raise ValueError(f"Expected 77 GiB free for node-local model and data, found {disk_free / 1024**3:.2f}")
    began = time.monotonic()
    model = row["model"]
    local_model = root / "model"
    snapshot = Path(
        snapshot_download(
            repo_id=model["id"],
            revision=model["revision"],
            local_dir=local_model,
            token=False,
            max_workers=6,
            allow_patterns=[
                *TOKENIZER_FILES,
                "*.safetensors",
                "model.safetensors.index.json",
            ],
        )
    )
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = {entry: (snapshot / entry).stat().st_size for entry in sorted(set(index["weight_map"].values()))}
    if snapshot.resolve() != local_model.resolve() or not shards or any(size <= 0 for size in shards.values()):
        raise ValueError("The staged model snapshot is incomplete or moved")
    model_seconds = time.monotonic() - began

    began = time.monotonic()
    scope = OFFLINE_CUSTOM if offline_grpo else CUSTOM
    custom = {
        **row,
        "id": scope,
        "steps": config["max_steps"],
        "nproc": 1,
        "max_batch_tokens": max(lengths),
    }
    if batch_cap > 1:
        custom["points"] = [*row["points"], *({"seq": seq, "batch": batch_cap} for seq in lengths)]
    rewards = {}
    packed = {}
    if offline_grpo:
        count = config["max_steps"] * config["per_device_train_batch_size"]
        digests = {}
        for seq in lengths:
            directory = data_dir(root, scope, seq)
            digests[seq] = write_grpo_offline_length(custom, config, seq, directory, 1, count)
            rewards[seq] = sha256_rewards(directory / "canonical.jsonl")
    elif document_packing:
        packed = build_document_packing(custom, config, root, lengths)
        digests = {seq: point["sha256"] for seq, point in packed.items()}
    else:
        digests = _build_token_rows(custom, config, root, lengths, data_parallel_size=1)
    receipt = {
        "scope": scope,
        "gpu": device.name,
        "model": model,
        "model_path": str(snapshot),
        "dataset": row["dataset"],
        "model_shards_bytes": shards,
        "model_seconds": model_seconds,
        "data_seconds": time.monotonic() - began,
        "selected_sequence_lengths": lengths,
        "canonical_sha256": digests,
        "batch_cap": batch_cap,
        "reward_sha256": rewards,
        "packed_rows": packed,
        "config_template_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }
    (root / "prepare.json").write_text(json.dumps(receipt, indent=2) + "\n")
    output.write_text(json.dumps(receipt, indent=2) + "\n")


def measure(root, config_path, output, seq, *, offline_grpo=False, batch=1, steps_limit=None):
    config, _ = template(config_path, offline_grpo)
    scope = OFFLINE_CUSTOM if offline_grpo else CUSTOM
    prepared = json.loads((root / "prepare.json").read_text())
    if (
        prepared["scope"] != scope
        or prepared["config_template_sha256"] != hashlib.sha256(config_path.read_bytes()).hexdigest()
    ):
        raise ValueError("The matched run config changed after preparation")
    directory = data_dir(root, scope, seq)
    canonical = directory / "canonical.jsonl"
    expected_sha = prepared["canonical_sha256"][str(seq)]
    if hashlib.sha256(canonical.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Canonical input bytes changed after preparation")
    if batch < 1 or batch > prepared.get("batch_cap", 1):
        raise ValueError("The requested batch exceeds the prepared native dataset")
    packed = prepared.get("packed_rows", {}).get(str(seq))
    if batch > 1 and (offline_grpo or packed):
        raise ValueError("The batch override applies to native dense SFT only")
    if steps_limit is not None:
        if offline_grpo or packed or not 1 <= steps_limit <= config["max_steps"]:
            raise ValueError("Use a positive prefix of the prepared native dense SFT steps")
        config["max_steps"] = steps_limit
    config.update(
        model_name_or_path=prepared["model_path"],
        output_dir=str(output.parent / "training"),
    )
    if offline_grpo:
        config.update(dataset=str(canonical), max_completion_length=seq)
    else:
        config.update(dataset=str(directory / "halo"), max_length=seq, per_device_train_batch_size=batch)
    config_file = output.parent / "config.yaml"
    config_file.write_text(yaml.safe_dump(config, sort_keys=True))
    recorder_output = output.parent / "recording.json"
    env = os.environ | {"REF_OUT": str(recorder_output)}
    if offline_grpo:
        env.pop("REF_CANON", None)
    else:
        env["REF_CANON"] = str(canonical)
    args = [
        sys.executable,
        "scripts/benchmarks/reference/recording.py",
        "scripts/training/grpo/offline.py" if offline_grpo else "scripts/training/sft.py",
        str(config_file),
    ]
    log = output.parent / "training.log"
    began = time.monotonic()
    with log.open("w") as stream:
        status = subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    duration = time.monotonic() - began
    outcome = classify_exit(status.returncode, log.read_text())
    (output.parent / "launch-status.json").write_text(
        json.dumps(
            {
                "outcome": outcome,
                "returncode": status.returncode,
                "wall_s": duration,
            },
            indent=2,
        )
        + "\n"
    )
    if status.returncode:
        sys.stderr.write(log.read_text()[-4500:] + "\n")
        raise SystemExit(status.returncode)

    receipt = json.loads(recorder_output.read_text())
    steps = config["max_steps"]
    if receipt["num_steps"] != steps:
        raise ValueError("The custom training loop did not complete its declared step count")
    if offline_grpo:
        expected_samples = [config["per_device_train_batch_size"]] * steps
        if receipt["samples_per_step_list"] != expected_samples or not all(receipt["tokens_per_step_list"]):
            raise ValueError("Offline GRPO did not train all declared rollout samples")
        if len(receipt["batch_digests"].get("0", ())) != steps:
            raise ValueError("Offline GRPO did not record every trained token and advantage batch")
        if receipt["parameter_steps"] != {"0": [1] * steps} or not all(receipt["stepped_parameters"]["0"]):
            raise ValueError("Offline GRPO did not apply an adapter optimizer update every step")
        reward_sha = sha256_rewards(canonical)
        if reward_sha != prepared["reward_sha256"][str(seq)]:
            raise ValueError("Pinned offline GRPO reward bytes changed")
        receipt["reward_sha256"] = reward_sha
    else:
        expected_tokens = (
            [sum(documents) for documents in packed["document_lengths"]] if packed else [seq * batch] * steps
        )
        if receipt["tokens_per_step_list"] != expected_tokens:
            raise ValueError("The custom training loop did not take the declared token workload")
        if receipt["data_verification"]["result"] != "exact match":
            raise ValueError(f"Canonical token or label mismatch: {receipt['data_verification']}")
        if receipt["order_verification"]["canonical_rows_by_rank"] != {"0": list(range(steps * batch))}:
            raise ValueError(f"Unexpected row order: {receipt['order_verification']}")
        if packed and receipt["layout_digests"] != {"0": packed["layout_digests"]}:
            raise ValueError("The measured batch layout differs from the prepared packed document layout")
    values = receipt["losses"] + receipt["grad_norms"]
    if len(values) != 2 * steps or not all(value is not None and math.isfinite(value) for value in values):
        raise ValueError("The run needs one finite loss and finite gradient norm per step")
    if not any(value > 0 for value in receipt["grad_norms"]):
        raise ValueError("Expected a nonzero trainable-adapter gradient")
    config.pop("output_dir")
    receipt.update(
        scope=scope,
        document_packing=bool(packed),
        sequence=seq,
        batch=config["per_device_train_batch_size"],
        canonical_sha256=expected_sha,
        semantic_config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        whole_child_wall_s=duration,
        valid_training=1,
    )
    output.write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "measure"))
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seq", type=int, choices=SUPPORTED_LENGTHS)
    parser.add_argument("--lengths", type=int, nargs="+", choices=SUPPORTED_LENGTHS, default=LENGTHS)
    parser.add_argument("--document-packing", action="store_true")
    parser.add_argument("--offline-grpo", action="store_true")
    parser.add_argument("--batch", type=int, default=1, help="One measured dense SFT batch size")
    parser.add_argument("--batch-cap", type=int, default=1, help="Largest batch for which to prepare dense SFT rows")
    parser.add_argument("--gpu-family", choices=("H100", "H200"), default="H200")
    args = parser.parse_args()
    if args.offline_grpo and args.document_packing:
        parser.error("offline GRPO expects the pinned rollout groups")
    if args.batch < 1 or args.batch_cap < 1:
        parser.error("batch sizes must be positive")
    if args.batch_cap > 1 and (args.offline_grpo or args.document_packing):
        parser.error("batch-cap applies to native dense SFT only")
    if args.mode == "prepare":
        prepare(
            args.root,
            args.config,
            args.output,
            tuple(dict.fromkeys(args.lengths)),
            document_packing=args.document_packing,
            offline_grpo=args.offline_grpo,
            batch_cap=args.batch_cap,
            gpu_family=args.gpu_family,
        )
    else:
        if args.seq is None:
            parser.error("measure requires --seq")
        measure(args.root, args.config, args.output, args.seq, offline_grpo=args.offline_grpo, batch=args.batch)


if __name__ == "__main__":
    main()
