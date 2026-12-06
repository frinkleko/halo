"""Benchmark a pinned full Mistral checkpoint through Halo's ordinary EP loader."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download, snapshot_download

from halo.distributed.parallelism_config import ParallelismConfig
from halo.log import configure_training_logging
from halo.model_loading.parallel.loader import load_distributed_model
from halo.runtime.process_group import init_distributed

MODEL = "mistralai/Mistral-Small-4-119B-2603"
REVISION = "a11f36bebf709121056b1dbcc943d1c6afbe494d"
FORWARD_PROMPTS = (
    "Describe how the seasons affect the work of someone who grows vegetables.",
    "Explain what a public library can do to help someone learn a new language.",
)


def fetch(directory, output, indexed_only, minimum_free_gib=450):
    status = os.statvfs(directory.parent)
    if status.f_bavail * status.f_frsize < minimum_free_gib * (1 << 30):
        raise RuntimeError(f"Need at least {minimum_free_gib} GiB of node-local space for the pinned checkpoint")
    started = time.monotonic()
    inputs = None
    if indexed_only:
        index = hf_hub_download(MODEL, "model.safetensors.index.json", revision=REVISION,
                                token=False, local_dir=directory)
        weights = json.loads(Path(index).read_text())["weight_map"]
        shards = sorted(set(weights.values()))
        if not shards or any(name != Path(name).name or not name.endswith(".safetensors") for name in shards):
            raise ValueError("Expected only top-level checkpoint shards in the pinned index")
        inputs = [*shards, "*.json", "*.model", "*.jinja", "*.txt"]
    source = Path(snapshot_download(
        MODEL, revision=REVISION, token=False, local_dir=directory, max_workers=8, ignore_patterns=["*/*"],
        allow_patterns=inputs,
    ))
    fingerprints = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                    for name in ("config.json", "model.safetensors.index.json")}
    output.write_text(json.dumps({
        "id": MODEL, "revision": REVISION, "seconds": time.monotonic() - started,
        "checkpoint_bytes": sum(path.stat().st_size for path in source.glob("*.safetensors")),
        "metadata_sha256": fingerprints,
        "indexed_only": indexed_only,
    }, indent=2) + "\n")


def parameter_digest(model):
    digest, count = hashlib.sha256(), 0
    for name, weight in sorted(model.named_parameters()):
        digest.update(repr((name, tuple(weight.shape), str(weight.dtype))).encode())
        data = weight.detach().contiguous().view(torch.uint8).reshape(-1)
        count += data.numel()
        for chunk in data.split(64 << 20):
            digest.update(memoryview(chunk.cpu().numpy()))
    return digest.hexdigest(), count


def evict_checkpoint_pages(checkpoint):
    for path in checkpoint.glob("*.safetensors"):
        with path.open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def measure(args):
    entry = time.monotonic()
    configure_training_logging()
    init_distributed()
    try:
        rank = dist.get_rank()
        pc = ParallelismConfig(ep_size=2)
        if rank == 0:
            evict_checkpoint_pages(args.checkpoint)
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        model, tokenizer = load_distributed_model(
            str(args.checkpoint), pc, dtype=torch.bfloat16, trust_remote_code=False,
        )
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        assert not getattr(model.config, "quantization_config", None)
        forward_result = {}
        if args.first_forward:
            device = torch.device("cuda", torch.cuda.current_device())
            inputs = tokenizer(FORWARD_PROMPTS[rank], return_tensors="pt").to(device)
            model.eval()
            with torch.no_grad():
                logits = model(**inputs, use_cache=False).logits
            torch.cuda.synchronize()
            ready = time.monotonic()
            if not torch.isfinite(logits).all().item():
                raise ValueError(f"Nonfinite first-forward logits on rank {rank}")
            token_ids = inputs["input_ids"].cpu().tolist()
            logit_bytes = logits.detach().contiguous().view(torch.uint8).cpu().numpy()
            logits[0, -1].float().cpu().numpy().tofile(args.output.parent / f"rank{rank}-last-logits.f32")
            forward_result = {
                "first_logits_seconds": ready - started,
                "entry_to_first_logits_seconds": ready - entry,
                "after_load_seconds": ready - started - seconds,
                "prompt_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
                "prompt_tokens": len(token_ids[0]),
                "logits_shape": list(logits.shape),
                "logits_sha256": hashlib.sha256(logit_bytes).hexdigest(),
            }
        rank_result = {
            "seconds": seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "tokenizer": hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
            **forward_result,
        }
        if args.hash:
            checksum, nbytes = parameter_digest(model)
            rank_result.update(weight_sha256=checksum, parameter_bytes=nbytes)
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, rank_result)
        if rank == 0:
            result = {
                "max_rank_seconds": max(row["seconds"] for row in ranks),
                "ranks": ranks,
                "source": MODEL,
                "revision": REVISION,
                "requested_page_eviction": True,
            }
            if args.first_forward:
                for key in ("first_logits_seconds", "entry_to_first_logits_seconds", "after_load_seconds"):
                    result[f"max_rank_{key}"] = max(row[key] for row in ranks)
            if args.hash:
                for index, row in enumerate(ranks):
                    result[f"rank{index}_sha128"] = int(row["weight_sha256"][:32], 16)
                    result[f"rank{index}_bytes"] = row["parameter_bytes"]
            args.output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    download = modes.add_parser("download")
    download.add_argument("directory", type=Path)
    download.add_argument("output", type=Path)
    download.add_argument("--indexed-only", action="store_true")
    download.add_argument("--minimum-free-gib", type=int, default=450)
    run = modes.add_parser("load")
    run.add_argument("output", type=Path)
    run.add_argument("checkpoint", type=Path)
    run.add_argument("--hash", action="store_true")
    run.add_argument("--first-forward", action="store_true")
    args = parser.parse_args()
    if args.mode == "download":
        if args.minimum_free_gib < (135 if args.indexed_only else 450):
            parser.error("the requested free-space floor is smaller than the pinned download")
        fetch(args.directory, args.output, args.indexed_only, args.minimum_free_gib)
    else:
        measure(args)


if __name__ == "__main__":
    main()
