"""Test compact Gemma DPO scoring with one native-shape frozen-head backward GEMM."""

import argparse
import hashlib
import json
import math
import os
import runpy
import statistics
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


TRACE_LENGTHS = (1405, 3503, 841, 1167, 3861, 777, 966, 1360)
TIMED_UPDATES = 14
TIMED_START = 6
STEP_FIELDS = (
    "shape", "batch", "hidden", "hidden_gradient", "raw_adapter_gradients", "optimizer_gradients",
    "updated_adapters", "rng_before_loss", "rng_after_loss", "rng_after_update", "loss",
    "optimizer_update_count",
)
RECORDING_FIELDS = (
    "batch_digests", "layout_digests", "order_verification", "data_verification", "losses", "grad_norms", "signals",
    "tokens_per_step_list", "samples_per_step_list", "parameter_steps", "stepped_parameters", "config_sha256",
)


def capture(args):
    import torch
    import torch.nn.functional as F
    from halo.entrypoints import script as entrypoint
    from halo.kernels.logprobs import logit_chunk_rows, selective_logprobs
    from halo.models.introspection.module_tree import hidden_state_backbone
    from scripts.benchmarks.reference import recording
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    shared = runpy.run_path(str(Path(__file__).with_name("gemma-dpo-reference-first.py")))
    digest, capture_rng = shared["digest"], shared["capture_rng"]
    with args.canonical.open("rb") as stream:
        canonical_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if canonical_hash != args.canonical_sha:
        raise RuntimeError(f"Unexpected canonical data hash {canonical_hash}")
    if torch.cuda.device_count() != 1 or args.gpu_family not in torch.cuda.get_device_name():
        raise RuntimeError(f"This exact-output-head probe expects one {args.gpu_family}")

    timing_only = args.action == "timing"
    lengths = TRACE_LENGTHS if args.trace else (args.sequence,)
    receipt = {"canonical_sha256": canonical_hash, "proposed_path": args.stock_gemm}
    steps, step = [], {}
    dispatch = {"bounded_forwards": 0, "stock_shape_backwards": 0}
    if args.stock_gemm:
        from halo.trainers.preference.gemma_dpo_head import GemmaDPOHeadMixin, _score_chunk

        class StockGemmBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, hidden, positions, targets, head):
                ctx.save_for_backward(hidden, positions, targets)
                ctx.head = head
                size = logit_chunk_rows(head.width)
                flat = hidden.flatten(0, 1)
                parts = [
                    _score_chunk(head.project, flat.index_select(0, indices), labels, diagnostics=True)
                    for indices, labels in zip(positions.split(size), targets.split(size), strict=True)
                ]
                logps, entropy, logits, correct = (torch.cat(values) for values in zip(*parts, strict=True))
                ctx.mark_non_differentiable(entropy, logits, correct)
                return logps, entropy, logits, correct

            @staticmethod
            def backward(ctx, dlogps, _dentropy, _dlogits_mean, _dcorrect):
                hidden, positions, targets = ctx.saved_tensors
                head = ctx.head
                flat = hidden.detach().flatten(0, 1)
                size = logit_chunk_rows(head.width)
                dense_dlogits = flat.new_zeros((flat.size(0), head.width))
                for indices, labels, incoming in zip(
                    positions.split(size), targets.split(size), dlogps.split(size), strict=True
                ):
                    raw = F.linear(flat.index_select(0, indices), head.weight).requires_grad_()
                    with torch.enable_grad():
                        logps = selective_logprobs(head.transform.scale_logits(raw).unsqueeze(0), labels.unsqueeze(0))
                        (raw_grad,) = torch.autograd.grad(logps.squeeze(0), raw, incoming)
                    dense_dlogits.index_copy_(0, indices, raw_grad)
                    del raw, logps, raw_grad
                if timing_only:
                    dispatch["stock_shape_backwards"] += 1
                else:
                    step["replay"]["dense_dlogits_shape"] = list(dense_dlogits.shape)
                    step["replay"]["dense_dlogits_bytes"] = dense_dlogits.numel() * dense_dlogits.element_size()
                return torch.mm(dense_dlogits, head.weight).view_as(hidden), None, None, None

        original_score = GemmaDPOHeadMixin._score_gemma_completion

        def score(trainer, projected, positions, targets, diagnostics, **model_inputs):
            if not diagnostics:
                return original_score(trainer, projected, positions, targets, diagnostics, **model_inputs)
            hidden = trainer._backbone_last_hidden_state(projected.backbone, **model_inputs)
            head = projected.head.projector()
            (scaled,) = head.head_inputs(hidden)
            expected_shape = (8, model_inputs["input_ids"].shape[1]) if timing_only else tuple(step["shape"])
            if (
                tuple(hidden.shape[:2]) != expected_shape or not scaled.is_contiguous()
                or scaled.dtype != torch.bfloat16 or head.weight.dtype != scaled.dtype
                or not head.weight.is_contiguous() or head.weight.requires_grad
                or head.bias is not None or head.adapters or head.width != 262144
                or torch.is_autocast_enabled("cuda") or not positions.numel()
            ):
                raise RuntimeError("Packed scorer failed the native BF16 frozen-head contract")
            if timing_only:
                dispatch["bounded_forwards"] += 1
            else:
                step["replay"].update(selected_rows=positions.numel(), tile_rows=logit_chunk_rows(head.width))
            return StockGemmBackward.apply(scaled, positions, targets, head)

    if timing_only:
        recorder_output = args.directory / "recording.json"
        os.environ.update(REF_OUT=str(recorder_output), REF_CANON=str(args.canonical),
                          REF_SIGNALS=",".join(shared["DPO_SIGNALS"]))
        sys.argv = ["recording.py", "scripts/training/preference/dpo.py", str(args.config),
                    f"--max_steps={TIMED_UPDATES}", f"--output_dir={args.directory / 'trainer'}"]
        if args.stock_gemm:
            with patch.object(GemmaDPOHeadMixin, "_score_gemma_completion", score):
                recording.main()
        else:
            recording.main()
        recorded = json.loads(recorder_output.read_text())
        validate_timing_record(recorded, tuple(shared["DPO_SIGNALS"]))
        expected_dispatch = TIMED_UPDATES if args.stock_gemm else 0
        if set(dispatch.values()) != {expected_dispatch}:
            raise RuntimeError(f"Incomplete candidate policy and backward dispatch: {dispatch}")
        timing = receipt | dispatch | {"completed_steps": recorded["num_steps"]}
        (args.directory / "metrics.json").write_text(json.dumps(timing, indent=2, allow_nan=False) + "\n")
        return

    original_run = entrypoint.run_trainer

    def run(trainer, context, **kwargs):
        if (trainer.use_liger_kernel or trainer.precompute_ref_logps or trainer.ref_model is not None
                or not trainer.args.disable_dropout or trainer.args.gradient_accumulation_steps != 1):
            raise RuntimeError("Expected dense online PEFT reference with dropout disabled")
        dataset = trainer.train_dataset
        if trainer.args.per_device_train_batch_size != 4:
            raise RuntimeError("Expected four preference pairs per update")
        receipt["batch_start_pair"] = 0
        if not args.trace:
            for start in range(0, len(dataset) - 3, 4):
                indices = range(start, start + 4)
                batch = trainer.data_collator([dataset[index] for index in indices])
                if tuple(batch["input_ids"].shape) == (8, args.sequence):
                    trainer.train_dataset = dataset.select(indices)
                    receipt["batch_start_pair"] = start
                    break
            else:
                raise RuntimeError(f"No canonical batch has padded length {args.sequence}")

        adapters = {name: p for name, p in trainer.model.named_parameters() if p.requires_grad}
        if len(adapters) != 230 or any(".lora_" not in name for name in adapters):
            raise RuntimeError("Expected the 230 attention LoRA tensors")
        receipt["initial_adapters"] = {name: digest(p) for name, p in adapters.items()}
        original_loss, original_backward = trainer.compute_loss, trainer.accelerator.backward

        def track_hidden(_module, _inputs, output):
            hidden = output.last_hidden_state
            if not step or not torch.is_grad_enabled() or not hidden.requires_grad or "hidden" in step:
                return
            step["hidden"] = digest(hidden)

            def track_gradient(gradient):
                step["hidden_gradient"] = digest(gradient)

            hidden.register_hook(track_gradient)

        def loss(model, inputs, *values, **options):
            index = len(steps)
            shape = list(inputs["input_ids"].shape)
            if step or index >= len(lengths) or shape != [8, lengths[index]]:
                raise RuntimeError(f"Unexpected training batch {shape} at optimizer update {index + 1}")
            step.update(shape=shape, replay={})
            step["batch"] = {key: digest(inputs[key]) for key in ("input_ids", "attention_mask", "completion_mask")}
            step["rng_before_loss"] = capture_rng()
            torch.cuda.reset_peak_memory_stats()
            result = original_loss(model, inputs, *values, **options)
            step["rng_after_loss"] = capture_rng()
            step["loss"] = float(result.detach())
            step["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            return result

        def backward(*values, **options):
            original_backward(*values, **options)
            if any(p.grad is None for p in adapters.values()):
                raise RuntimeError("An adapter did not receive a gradient")
            step["raw_adapter_gradients"] = {name: digest(p.grad) for name, p in adapters.items()}

        def before_update(optimizer, *_):
            optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
            if "optimizer_gradients" in step or optimized != {id(p) for p in adapters.values()}:
                raise RuntimeError("The native optimizer did not receive exactly the attention adapters")
            step["optimizer_gradients"] = {name: digest(p.grad) for name, p in adapters.items()}

        def after_update(optimizer, *_):
            expected = len(steps) + 1
            if {int(optimizer.state[p]["step"]) for p in adapters.values()} != {expected}:
                raise RuntimeError(f"Expected native update {expected} of all adapters")
            step["optimizer_update_count"] = expected
            step["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            step["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            step["updated_adapters"] = {name: digest(p) for name, p in adapters.items()}
            step["rng_after_update"] = capture_rng()
            steps.append(step.copy())
            step.clear()

        trainer.compute_loss, trainer.accelerator.backward = loss, backward
        backbone = hidden_state_backbone(trainer.model)
        if backbone is None:
            raise RuntimeError("Could not locate the native Gemma backbone")
        hooks = (
            backbone.register_forward_hook(track_hidden), register_optimizer_step_pre_hook(before_update),
            register_optimizer_step_post_hook(after_update),
        )
        try:
            original_run(trainer, context, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
            trainer.compute_loss, trainer.accelerator.backward = original_loss, original_backward
            trainer.train_dataset = dataset

    config = args.directory / "recording.json"
    os.environ.update(REF_OUT=str(config), REF_CANON=str(args.canonical), REF_SIGNALS=",".join(shared["DPO_SIGNALS"]))
    sys.argv = ["recording.py", "scripts/training/preference/dpo.py", str(args.config), f"--max_steps={len(lengths)}",
                "--dataloader_num_workers=0", f"--output_dir={args.directory / 'trainer'}"]
    entrypoint.run_trainer = run
    if args.stock_gemm:
        with patch.object(GemmaDPOHeadMixin, "_score_gemma_completion", score):
            recording.main()
    else:
        recording.main()
    recorded = json.loads(config.read_text())
    receipt.update({field: recorded[field] for field in RECORDING_FIELDS})
    receipt["steps"] = steps
    if steps:
        receipt["peak_allocated_bytes"] = max(item["peak_allocated_bytes"] for item in steps)
        receipt["peak_reserved_bytes"] = max(item["peak_reserved_bytes"] for item in steps)
    if not args.trace and len(steps) == 1:
        receipt.update(steps[0])
    (args.directory / "metrics.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    start = receipt["batch_start_pair"]
    expected_rows = [row for index in range(len(lengths)) for row in list(range(start + 4 * index, start + 4 * index + 4)) * 2]
    if (
        recorded["num_steps"] != len(lengths) or len(steps) != len(lengths) or step or recorded["world_size"] != 1
        or recorded["stepped_parameters"] != {"0": [230] * len(lengths)}
        or recorded["parameter_steps"] != {"0": [1] * len(lengths)}
        or recorded["data_verification"]["result"] != "exact match"
        or recorded["order_verification"]["canonical_rows_by_rank"] != {"0": expected_rows}
        or not all(math.isfinite(value) for value in recorded["losses"] + recorded["grad_norms"])
        or any(set(STEP_FIELDS) - item.keys() for item in steps)
        or any(bool(item["replay"].get("dense_dlogits_shape")) != args.stock_gemm for item in steps)
    ):
        raise RuntimeError("Incomplete Gemma canonical optimizer or GEMM dispatch receipt")


def audit(args):
    fields = ("canonical_sha256", "batch_start_pair", "batch", "initial_adapters", "hidden", "hidden_gradient",
              "raw_adapter_gradients", "updated_adapters", "rng_before_loss", "rng_after_loss", "rng_after_update",
              "batch_digests", "layout_digests", "order_verification", "data_verification", "loss", "losses",
              "grad_norms", "signals", "tokens_per_step_list", "samples_per_step_list", "parameter_steps",
              "stepped_parameters")
    verdict = {}
    for sequence in (1405, 3503):
        left, right = (
            json.loads((args.directory.parent / f"measure-gemma-stock-gemm-{sequence}-01-{arm}" / "metrics.json").read_text())
            for arm in ("baseline", "candidate")
        )
        checks = {field: field in left and field in right and left[field] == right[field] for field in fields}
        checks["full_gemm_dispatched"] = (not left["replay"] and
                                           right["replay"].get("dense_dlogits_shape") == [8 * sequence, 262144])
        verdict[str(sequence)] = {
            "checks": checks,
            "changed_adapter_gradients": sum(
                value != right.get("raw_adapter_gradients", {}).get(name)
                for name, value in left.get("raw_adapter_gradients", {}).items()
            ),
            "peak_allocated_gib": [item["peak_allocated_bytes"] / 2**30 for item in (left, right)],
            "peak_reserved_gib": [item["peak_reserved_bytes"] / 2**30 for item in (left, right)],
        }
    passed = all(all(item["checks"].values()) for item in verdict.values())
    result = {"diagnostic_only": True, "verified_shapes": len(verdict) if passed else 0, "verdict": verdict}
    (args.directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if not passed:
        raise RuntimeError("Stock-geometry Gemma DPO parity failed")


def audit_trace(args):
    pairs = []
    for block in range(1, 4):
        left, right = (
            json.loads((args.directory.parent / f"measure-gemma-stock-gemm-trace-{block:02d}-{arm}" /
                        "metrics.json").read_text()) for arm in ("baseline", "candidate")
        )
        checks = {key: key in left and key in right and left[key] == right[key] for key in (
            "canonical_sha256", "batch_start_pair", "initial_adapters", *RECORDING_FIELDS,
        )}
        if len(left["steps"]) != len(TRACE_LENGTHS) or len(right["steps"]) != len(TRACE_LENGTHS):
            raise RuntimeError(f"Pair {block} did not complete eight updates")
        updates = []
        for sequence, a, b in zip(TRACE_LENGTHS, left["steps"], right["steps"], strict=True):
            step_checks = {key: key in a and key in b and a[key] == b[key] for key in STEP_FIELDS}
            step_checks["stock_shape_gemm"] = (
                not a["replay"] and b["replay"].get("dense_dlogits_shape") == [8 * sequence, 262144]
            )
            updates.append({
                "sequence": sequence,
                "loss": [a["loss"], b["loss"]],
                "checks": step_checks,
                "changed_raw_adapter_gradients": sum(
                    value != b["raw_adapter_gradients"].get(name) for name, value in a["raw_adapter_gradients"].items()
                ),
                "peak_allocated_gib": [item["peak_allocated_bytes"] / 2**30 for item in (a, b)],
                "peak_reserved_gib": [item["peak_reserved_bytes"] / 2**30 for item in (a, b)],
            })
        pairs.append({
            "pair": block, "checks": checks, "updates": updates,
            "peak_allocated_gib": [item["peak_allocated_bytes"] / 2**30 for item in (left, right)],
            "peak_reserved_gib": [item["peak_reserved_bytes"] / 2**30 for item in (left, right)],
        })
    passed = all(all(pair["checks"].values()) and all(all(update["checks"].values()) for update in pair["updates"])
                 for pair in pairs)
    result = {"diagnostic_only": True, "verified_pairs": len(pairs) if passed else 0, "pairs": pairs}
    for key in ("peak_allocated_gib", "peak_reserved_gib"):
        result[f"median_{key}"] = [statistics.median(pair[key][side] for pair in pairs) for side in (0, 1)]
    (args.directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if not passed:
        raise RuntimeError("Stock-geometry Gemma DPO eight-update parity failed")


def capacity(args):
    command = [sys.executable, __file__, "capture", str(args.config), str(args.directory), str(args.canonical),
               args.canonical_sha, "--trace", "--gpu-family", "H100"]
    if args.stock_gemm:
        command.append("--stock-gemm")
    log = args.directory / "training.log"
    with log.open("w") as stream:
        launch = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    result = args.directory / "metrics.json"
    if launch.returncode:
        errors = [line.strip() for line in log.read_text().splitlines() if "torch.OutOfMemoryError: CUDA out of memory" in line]
        if not errors:
            raise RuntimeError(f"Gemma capacity run stopped with an error other than CUDA OOM. See {log.name}")
        receipt = {"fit_status": "oom", "cuda_oom": errors[-1], "bounded": args.stock_gemm}
    else:
        receipt = json.loads(result.read_text())
        receipt["fit_status"] = "fits"
    receipt["fit_receipt"] = 1
    result.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def validate_timing_record(recorded, signals):
    rows = [row for start in range(0, 4 * TIMED_UPDATES, 4) for row in list(range(start, start + 4)) * 2]
    series = (recorded["losses"], recorded["grad_norms"], *recorded["signals"].values())
    times = recorded["step_times_s"]
    if (
        recorded["num_steps"] != TIMED_UPDATES or recorded["measured_from_step"] != TIMED_START
        or recorded["data_parallel_size"] != 1 or recorded["world_size"] != 1
        or recorded["parameter_steps"] != {"0": [1] * TIMED_UPDATES}
        or recorded["stepped_parameters"] != {"0": [230] * TIMED_UPDATES}
        or recorded["samples_per_step_list"] != [8] * TIMED_UPDATES
        or recorded["data_verification"]["result"] != "exact match"
        or recorded["data_verification"]["rows_checked"] != len(rows)
        or recorded["order_verification"]["canonical_rows_by_rank"] != {"0": rows}
        or set(recorded["signals"]) != set(signals)
        or any(len(values) != TIMED_UPDATES or not all(x is not None and math.isfinite(x) for x in values)
               for values in series)
        or len(times) != TIMED_UPDATES or any(not math.isfinite(x) or x <= 0 for x in times)
    ):
        raise RuntimeError("The stock recorder did not confirm all canonical pairs, signals and optimizer updates")
    window = TIMED_START - 1
    tokens = recorded["tokens_per_step_list"]
    if (
        len(tokens) != TIMED_UPDATES or any(type(count) is not int or count <= 0 for count in tokens)
        or sum(times[window:]) != recorded["steady_wall_s"] or sum(tokens[window:]) != recorded["steady_tokens"]
        or recorded["steady_samples"] != 8 * (TIMED_UPDATES - window)
        or recorded["tokens_per_second_per_gpu"] != recorded["steady_tokens"] / recorded["steady_wall_s"]
    ):
        raise RuntimeError("The stock recorder did not confirm the nine-update steady timing window")


def audit_timing(args):
    pairs = []
    reports = []
    try:
        for block in range(1, 4):
            run_paths = [args.directory.parent / f"measure-gemma-stock-gemm-timing-{block:02d}-{arm}"
                         for arm in ("baseline", "candidate")]
            inputs = [json.loads((path / "metrics.json").read_text()) for path in run_paths]
            left, right = (json.loads((path / "recording.json").read_text()) for path in run_paths)
            checks = {key: key in left and key in right and left[key] == right[key] for key in RECORDING_FIELDS}
            checks.update(
                canonical_sha256=inputs[0]["canonical_sha256"] == inputs[1]["canonical_sha256"],
                candidate_backwards=inputs[0]["stock_shape_backwards"] == 0
                and inputs[1]["stock_shape_backwards"] == TIMED_UPDATES,
                complete_warm_window=left["steady_tokens"] == right["steady_tokens"]
                and left["steady_samples"] == right["steady_samples"],
            )
            reports.append({
                "pair": block, "checks": checks,
                "losses": [item["losses"] for item in (left, right)],
                "grad_norms": [item["grad_norms"] for item in (left, right)],
                "signals": [item["signals"] for item in (left, right)],
                "step_times_s": [item["step_times_s"] for item in (left, right)],
                "peak_allocated_gib": [item["peak_mem_allocated_gib"] for item in (left, right)],
                "peak_reserved_gib": [item["peak_mem_reserved_gib"] for item in (left, right)],
            })
            if all(checks.values()):
                pairs.append({
                    "pair": block,
                    "steady_seconds": [item["steady_wall_s"] for item in (left, right)],
                    "steady_tokens_per_second": [item["tokens_per_second_per_gpu"] for item in (left, right)],
                    "steady_speedup": left["steady_wall_s"] / right["steady_wall_s"],
                    "all_update_seconds": [sum(item["step_times_s"]) for item in (left, right)],
                    "all_update_speedup": sum(left["step_times_s"]) / sum(right["step_times_s"]),
                })
    finally:
        result = {
            "scope": "Single-H200 custom 56-pair DPO recipe. Stock recording callback only.",
            "measured_from_step": TIMED_START, "updates": TIMED_UPDATES,
            "verified_pairs": len(pairs), "reports": reports,
        }
        if len(pairs) == 3:
            result["verified_timing"] = pairs
            for key in ("steady_speedup", "all_update_speedup"):
                rates = [pair[key] for pair in pairs]
                result[key] = {"median": statistics.median(rates), "min": min(rates), "max": max(rates)}
        (args.directory / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if len(pairs) != 3:
        raise RuntimeError("Three exact paired full-run training records are required before reporting a timing result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("capture")
    fit = commands.add_parser("capacity-h100")
    timing = commands.add_parser("timing")
    for command in (train, fit, timing):
        command.add_argument("config", type=Path)
        command.add_argument("directory", type=Path)
        command.add_argument("canonical", type=Path)
        command.add_argument("canonical_sha")
        command.add_argument("--stock-gemm", action="store_true")
    train.add_argument("sequence", nargs="?", type=int, choices=(1405, 3503))
    train.add_argument("--trace", action="store_true")
    train.add_argument("--gpu-family", choices=("H100", "H200"), default="H200")
    train.set_defaults(run=capture)
    fit.set_defaults(run=capacity)
    timing.set_defaults(run=capture, gpu_family="H200", trace=False, sequence=None)
    compare = commands.add_parser("audit")
    compare.add_argument("directory", type=Path)
    compare.set_defaults(run=audit)
    trace = commands.add_parser("audit-trace")
    trace.add_argument("directory", type=Path)
    trace.set_defaults(run=audit_trace)
    verify = commands.add_parser("audit-timing")
    verify.add_argument("directory", type=Path)
    verify.set_defaults(run=audit_timing)
    args = parser.parse_args()
    if args.action == "capture" and args.trace == (args.sequence is not None):
        parser.error("capture takes either a padded sequence length or --trace")
    args.run(args)


if __name__ == "__main__":
    main()
