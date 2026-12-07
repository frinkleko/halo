"""Compare stock and tiled CE on one canonical Glimmer training forward's logits."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch.nn.modules.module import register_module_forward_hook
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

from halo.kernels.tiled_cross_entropy import TiledCrossEntropy
from scripts.benchmarks.reference.launching import launch_env, render_config
from scripts.benchmarks.reference.recording import (
    label_digests,
    load_canonical_index,
    read_canonical_keys,
    row_digests,
)
from scripts.benchmarks.reference.rows import Point, load_rows

ROW = "muse-glimmer-30b-sft-lora-1gpu"
SEQUENCE = 16384
CANONICAL_SHA256 = "92128c652bf6bc240fd9d45034110d9be2860aca48530af64dc7fc83253f02b3"
CHUNK_ROWS = 32
IGNORE_INDEX = -100


class CaptureComplete(Exception):
    """Stop the diagnostic before a training update."""


def digest_rows(tensor):
    rows = tensor.detach().view(-1, tensor.shape[-1])
    digest = hashlib.sha256()
    chunks = []
    finite = True
    for block in rows.split(CHUNK_ROWS):
        block_cpu = block.cpu()
        data = memoryview(block_cpu.view(torch.uint8).numpy())
        digest.update(data)
        chunks.append(hashlib.sha256(data).hexdigest())
        finite = finite and bool(torch.isfinite(block_cpu).all())
    return digest.hexdigest(), chunks, finite


def capture(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA H200":
        raise RuntimeError("The real-logits proof requires one H200")
    canonical = Path(os.environ["REF_CANON"])
    with canonical.open("rb") as stream:
        canonical_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if canonical_sha != CANONICAL_SHA256:
        raise RuntimeError(f"Unexpected 16K canonical SHA-256: {canonical_sha}")
    keys = read_canonical_keys(canonical)
    index = load_canonical_index(canonical, keys)

    def observe(module, _positional, kwargs, output):
        if type(module) is not MuseGlimmerForConditionalGeneration or kwargs.get("labels") is None:
            return
        labels = kwargs["labels"]
        row, = row_digests(kwargs, keys)
        label, = label_digests(kwargs, 1)
        if index.get(row) != (0, label) or label is None:
            raise RuntimeError("The forward did not use canonical 16K row zero and its labels")
        logits, native_loss = output.logits, output.loss
        if (
            not module.training
            or getattr(module, "_halo_tiled_cross_entropy_logged", False)
            or kwargs.get("num_items_in_batch") is not None
            or kwargs.get("ignore_index", IGNORE_INDEX) != IGNORE_INDEX
            or logits.ndim != 3
            or logits.shape[:2] != (1, SEQUENCE)
            or labels.shape != (1, SEQUENCE)
            or not logits.is_cuda
            or logits.dtype != torch.bfloat16
            or not logits.is_contiguous()
            or native_loss.ndim != 0
            or native_loss.dtype != torch.float32
        ):
            raise RuntimeError("The diagnostic requires Glimmer's uncapped native mean CE on contiguous BF16 logits")

        targets = kwargs.get("shift_labels")
        if targets is None:
            targets = functional.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:]
        targets = targets.reshape(-1).to(logits.device)
        if targets.size(0) != SEQUENCE or targets.dtype != torch.int64:
            raise RuntimeError("The CE targets must align with the full Glimmer sequence")
        native_value = native_loss.item()
        native_bits = native_loss.detach().view(torch.int32).item()
        (native_gradient,) = torch.autograd.grad(native_loss, logits)
        native_sha, native_chunks, native_finite = digest_rows(native_gradient)
        del native_gradient

        tiled_input = logits.detach().view(-1, logits.shape[-1]).requires_grad_()
        tiled_loss = TiledCrossEntropy.apply(tiled_input, targets, IGNORE_INDEX, args.tile_rows)
        (tiled_gradient,) = torch.autograd.grad(tiled_loss, tiled_input)
        tiled_sha, tiled_chunks, tiled_finite = digest_rows(tiled_gradient)
        del tiled_gradient
        mismatches = [i * CHUNK_ROWS for i, (a, b) in enumerate(zip(native_chunks, tiled_chunks, strict=True)) if a != b]
        same_loss = native_bits == tiled_loss.detach().view(torch.int32).item()
        exact = same_loss and native_sha == tiled_sha and native_finite and tiled_finite
        report = {
            "scope": "Actual post-softcap logits from one Glimmer training forward, before the first optimizer update.",
            "canonical_sha256": canonical_sha,
            "canonical_row": 0,
            "canonical_label_digest": label,
            "logits_shape": list(logits.shape),
            "logits_sha256": digest_rows(logits)[0],
            "shifted_labels_sha256": digest_rows(targets)[0],
            "tile_rows": args.tile_rows,
            "chunk_rows": CHUNK_ROWS,
            "verified_rows": SEQUENCE if exact else 0,
            "native_loss": native_value,
            "tiled_loss": tiled_loss.item(),
            "loss_bitwise": same_loss,
            "native_logit_gradient_sha256": native_sha,
            "tiled_logit_gradient_sha256": tiled_sha,
            "logit_gradient_bitwise": native_sha == tiled_sha,
            "mismatched_chunk_starts": mismatches,
            "finite_logit_gradients": native_finite and tiled_finite,
            "pass": exact,
        }
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        raise CaptureComplete

    recorder = "scripts/benchmarks/reference/recording.py"
    sys.argv = [recorder, args.entry, str(args.config)]
    handle = register_module_forward_hook(observe, with_kwargs=True)
    try:
        runpy.run_path(recorder, run_name="__main__")
    except CaptureComplete:
        return
    finally:
        handle.remove()
    raise RuntimeError("The Glimmer training forward did not reach the diagnostic hook")


def measure(args):
    row = load_rows()[ROW]
    run = args.output.parent / "real-logits-run"
    run.mkdir()
    values = launch_env(args.root, row, Point(SEQUENCE, 1), 1, run)
    config = run / "config.yaml"
    config.write_text(render_config(Path(row["config"]).read_text(), values))
    with (run / "training.log").open("w") as stream:
        subprocess.run(
            [sys.executable, __file__, "capture", row["script"], str(config), str(args.output), str(args.tile_rows)],
            env=os.environ | row["env"] | values,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if not json.loads(args.output.read_text())["pass"]:
        raise RuntimeError(f"Real-logits CE parity failed. See {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("measure")
    run.add_argument("root", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--tile-rows", type=int, default=996)
    run.set_defaults(function=measure)
    worker = modes.add_parser("capture")
    worker.add_argument("entry")
    worker.add_argument("config", type=Path)
    worker.add_argument("output", type=Path)
    worker.add_argument("tile_rows", type=int)
    worker.set_defaults(function=capture)
    args = parser.parse_args()
    if not 0 < args.tile_rows < SEQUENCE:
        parser.error(f"tile rows must be between 1 and {SEQUENCE - 1}")
    args.function(args)


if __name__ == "__main__":
    main()
