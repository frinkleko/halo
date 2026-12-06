"""Prepare a pinned UltraChat slice and record Mistral Small 4 attention-LoRA training."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

DATASET = "HuggingFaceH4/ultrachat_200k"
DATA_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
DATA_FILE = "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"


def prepare(directory, receipt, examples):
    parquet = hf_hub_download(
        DATASET, DATA_FILE, repo_type="dataset", revision=DATA_REVISION
    )
    sample = list(
        load_dataset("parquet", data_files=parquet, split="train", streaming=True).take(
            examples
        )
    )
    rows = [{"messages": row["messages"]} for row in sample]
    if len(rows) != examples:
        raise ValueError(
            f"Expected the first {examples} training conversations, found {len(rows)}"
        )
    DatasetDict({"train": Dataset.from_list(rows)}).save_to_disk(str(directory))
    receipt.write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "revision": DATA_REVISION,
                "source_file": DATA_FILE,
                "rows": len(rows),
                "ordered_messages_sha256": hashlib.sha256(
                    json.dumps(rows, sort_keys=True).encode()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )


def train(config, result, frozen, checkpoint, length, packing, record_wrapper):
    overrides = [f"--model_name_or_path={checkpoint}"] if checkpoint is not None else []
    if length is not None:
        overrides.append(f"--max_length={length}")
    if packing:
        overrides.append("--packing=true")
    recording = ["scripts/benchmarks/reference/recording.py"]
    if record_wrapper is not None:
        recording.insert(0, str(record_wrapper))
    subprocess.run(
        [
            "torchrun",
            "--standalone",
            "--nproc-per-node=2",
            *recording,
            "scripts/training/sft.py",
            str(config),
            f"--output_dir={result.parent / 'training'}",
            f"--frozen_quantized_experts={str(frozen).lower()}",
            *overrides,
        ],
        env={**os.environ, "REF_OUT": str(result)},
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    stage = modes.add_parser("prepare")
    stage.add_argument("directory", type=Path)
    stage.add_argument("receipt", type=Path)
    stage.add_argument("--examples", type=int, default=128)
    run = modes.add_parser("train")
    run.add_argument("config", type=Path)
    run.add_argument("receipt", type=Path)
    run.add_argument("--dense", action="store_true")
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--length", type=int)
    run.add_argument("--packing", action="store_true")
    run.add_argument("--record-wrapper", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.examples <= 0:
            parser.error("--examples must be positive")
        prepare(args.directory, args.receipt, args.examples)
    else:
        train(
            args.config,
            args.receipt,
            not args.dense,
            args.checkpoint,
            args.length,
            args.packing,
            args.record_wrapper,
        )


if __name__ == "__main__":
    main()
