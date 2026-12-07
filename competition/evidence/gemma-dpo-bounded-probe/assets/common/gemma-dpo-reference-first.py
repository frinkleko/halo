"""Profile native Gemma DPO with policy-first and current-batch reference-first order."""

import argparse
import hashlib
import json
import math
import os
import runpy
import sys
import time
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from halo.entrypoints import script as entrypoint
from halo.trainers.preference import trl_preference
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)
from trl.trainer import dpo_trainer as trl_dpo

DPO_SIGNALS = ("logps/chosen", "logps/rejected", "logits/chosen", "logits/rejected", "entropy", "mean_token_accuracy")


class CaptureComplete(Exception):
    """Stop the native loop after the measured backward and before the update."""


def digest(tensor):
    value = tensor.detach()
    checksum = hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}".encode())
    if not value.is_contiguous():
        value = value.contiguous()
    flat = value.view(-1)
    elements_per_block = (64 * 2**20) // value.element_size()
    for block in flat.split(elements_per_block):
        cpu_bytes = block.to("cpu").view(torch.uint8).numpy()
        checksum.update(memoryview(cpu_bytes))
    return checksum.hexdigest()


def capture_rng():
    return {"cpu": digest(torch.random.get_rng_state()), "cuda": digest(torch.cuda.get_rng_state())}


def loss_with_reference(trainer, stock_compute, model, inputs, return_outputs, reference):
    chosen, rejected = reference
    ranked_inputs = inputs | {"ref_chosen_logps": chosen, "ref_rejected_logps": rejected}
    trainer.precompute_ref_logps = True
    try:
        return stock_compute(model, ranked_inputs, return_outputs)
    finally:
        trainer.precompute_ref_logps = False


class DPOProfiler:
    def __init__(self):
        self.receipt = {"phases": {}, "logits": {}, "token_scores": {}, "rng": {}}

    def phase(self, name, function):
        @wraps(function)
        def call(*args, **kwargs):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            live_before = torch.cuda.memory_allocated()
            start.record()
            result = function(*args, **kwargs)
            stop.record()
            stop.synchronize()
            record = {
                "cuda_ms": start.elapsed_time(stop),
                "allocated_before_bytes": live_before,
                "allocated_after_bytes": torch.cuda.memory_allocated(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
            if name in self.receipt["phases"]:
                raise RuntimeError(f"Unexpected duplicate DPO phase {name}")
            self.receipt["phases"][name] = record
            return result

        return call

    def forward(self, stock):
        @wraps(stock)
        def observe(*args, **kwargs):
            role = "policy" if torch.is_grad_enabled() else "reference"
            result = self.phase(f"{role}_forward", stock)(*args, **kwargs)
            logits = result.logits
            if not logits.is_contiguous():
                raise RuntimeError("Expected native contiguous DPO logits for streamed hashing")
            self.receipt["logits"][role] = {
                "shape": list(logits.shape), "dtype": str(logits.dtype), "sha256": digest(logits),
            }
            return result

        return observe

    def scorer(self, role, stock):
        @wraps(stock)
        def observe(*args, **kwargs):
            result = self.phase(f"{role}_scoring", stock)(*args, **kwargs)
            tensors = result if isinstance(result, tuple) else (result,)
            self.receipt["token_scores"][role] = [digest(tensor) for tensor in tensors]
            return result

        return observe


def choose_long_batch(trainer):
    dataset = trainer.train_dataset
    count = trainer.args.per_device_train_batch_size
    for start in range(0, len(dataset) - count + 1, count):
        indices = range(start, start + count)
        batch = trainer.data_collator([dataset[index] for index in indices])
        if batch["input_ids"].shape[-1] == 3503:
            return dataset.select(indices), start
    raise RuntimeError("The pinned canonical input has no 3,503-token native batch")


def capture(config, directory, reference_first):
    profiler = DPOProfiler()
    receipt = profiler.receipt
    run_trainer = entrypoint.run_trainer

    def run(trainer, context, **kwargs):
        if (trainer.use_liger_kernel or trainer.precompute_ref_logps or trainer.ld_alpha is not None
                or trainer.ref_model is not None or not trl_dpo.is_peft_model(trainer.model)):
            raise RuntimeError("Expected the pinned dense DPO head and online PEFT reference")
        dataset = trainer.train_dataset
        trainer.train_dataset, receipt["batch_start_pair"] = choose_long_batch(trainer)
        stock_compute = trainer._compute_loss
        stock_forward = trainer.model.forward
        stock_backward = trainer.accelerator.backward

        def compute(model, inputs, return_outputs):
            if return_outputs or {"ref_chosen_logps", "ref_rejected_logps"}.intersection(inputs):
                raise RuntimeError("Expected an ordinary online DPO training loss")
            if tuple(inputs["input_ids"].shape) != (8, 3503):
                raise RuntimeError(f"Unexpected diagnostic batch shape {inputs['input_ids'].shape}")
            receipt["batch"] = {name: digest(inputs[name]) for name in ("input_ids", "attention_mask", "completion_mask")}
            receipt["rng"]["before_loss"] = capture_rng()
            if reference_first:
                chosen, rejected = trainer.compute_ref_log_probs(model, inputs)
                receipt["rng"]["after_reference"] = capture_rng()
                if receipt["rng"]["after_reference"] != receipt["rng"]["before_loss"]:
                    raise RuntimeError("The moved reference scorer consumes RNG")
                loss = loss_with_reference(trainer, stock_compute, model, inputs, return_outputs, (chosen, rejected))
            else:
                loss = stock_compute(model, inputs, return_outputs)
            receipt["rng"]["after_loss"] = capture_rng()
            receipt["loss"] = float(loss.detach())
            receipt["loss_live_bytes"] = torch.cuda.memory_allocated()
            return loss

        def backward(*args, **kwargs):
            # The native backward recomputes model internals under checkpointing. The
            # capture has already recorded each full-scoring forward exactly once.
            trainer.model.forward = stock_forward
            profiler.phase("backward", stock_backward)(*args, **kwargs)
            receipt["rng"]["after_backward"] = capture_rng()
            receipt["adapter_gradients"] = {
                name: digest(parameter.grad) for name, parameter in trainer.model.named_parameters()
                if parameter.requires_grad and parameter.grad is not None
            }
            if len(receipt["adapter_gradients"]) != 230:
                raise RuntimeError("Expected gradients from all 230 native adapters")
            raise CaptureComplete

        def must_not_update(*_args, **_kwargs):
            raise RuntimeError("Reference ordering diagnostic attempted an optimizer update")

        handle = register_optimizer_step_pre_hook(must_not_update)
        trainer._compute_loss = compute
        trainer.accelerator.backward = backward
        trainer.model.forward = profiler.forward(stock_forward)
        roles = {"selective_log_softmax": "reference", "selective_log_softmax_and_entropy": "policy"}
        bindings = tuple(
            (name, trl_fn, profiler.scorer(roles[name], fp32_fn))
            for name, trl_fn, fp32_fn in trl_preference._FP32_REBINDS
        )
        try:
            with patch.object(trl_preference, "_FP32_REBINDS", bindings):
                run_trainer(trainer, context, **kwargs)
        except CaptureComplete:
            return
        finally:
            handle.remove()
            trainer._compute_loss = stock_compute
            trainer.model.forward = stock_forward
            trainer.accelerator.backward = stock_backward
            trainer.train_dataset = dataset
            trainer.cleanup_ep()
        raise RuntimeError("Native DPO exited before the capture")

    entrypoint.run_trainer = run
    script = "scripts/training/preference/dpo.py"
    sys.argv = [script, str(config), f"--output_dir={directory / 'trainer'}", "--max_steps=1",
                "--dataloader_num_workers=0"]
    runpy.run_path(script, run_name="__main__")
    if set(receipt["phases"]) != {"policy_forward", "policy_scoring", "reference_forward", "reference_scoring", "backward"}:
        raise RuntimeError(f"Incomplete native phase capture: {list(receipt['phases'])}")
    receipt["reference_first"] = reference_first
    receipt["profiled_peak_allocated_bytes"] = max(item["peak_allocated_bytes"] for item in receipt["phases"].values())
    receipt["forward_peak_allocated_bytes"] = max(
        item["peak_allocated_bytes"] for phase, item in receipt["phases"].items() if phase != "backward"
    )
    (directory / "metrics.json").write_text(json.dumps(receipt, indent=2) + "\n")


def capture_updates(
    config, directory, reference_first, updates, canonical, expected_sha256, *, precompute=False, timing_only=False
):
    from scripts.benchmarks.reference import recording

    started = time.perf_counter()
    with canonical.open("rb") as handle:
        canonical_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if canonical_sha256 != expected_sha256:
        raise ValueError(f"Unexpected canonical DPO SHA-256 {canonical_sha256}")
    recorded = directory / "recording.json"
    os.environ.update(REF_OUT=str(recorded), REF_CANON=str(canonical), REF_SIGNALS=",".join(DPO_SIGNALS))
    steps = []
    starting_adapters = {}
    sweeps = []
    measurements = {"whole_peak_allocated_bytes": 0, "whole_peak_reserved_bytes": 0}
    stock_reset = torch.cuda.reset_peak_memory_stats
    stock_sweep = trl_preference.TRLPreferenceMixin._sweep_reference_logps
    stock_deferred = trl_preference.TRLPreferenceMixin._sweep_deferred_reference_splits
    run_trainer = entrypoint.run_trainer

    def retain_peaks():
        if torch.cuda.is_initialized():
            for name, read in (
                ("whole_peak_allocated_bytes", torch.cuda.max_memory_allocated),
                ("whole_peak_reserved_bytes", torch.cuda.max_memory_reserved),
            ):
                measurements[name] = max(measurements[name], read())

    def reset(*args, **kwargs):
        retain_peaks()
        return stock_reset(*args, **kwargs)

    def sweep(trainer, dataset, name, batch_size, needed):
        torch.cuda.synchronize()
        reset()
        begin = time.perf_counter()
        before = capture_rng()
        cols = stock_sweep(trainer, dataset, name, batch_size, needed)
        torch.cuda.synchronize()
        sweeps.append({
            "split": name,
            "rows": len(dataset),
            "batch_size": batch_size,
            "seconds": time.perf_counter() - begin,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rng": {"before": before, "after": capture_rng()},
        })
        retain_peaks()
        return cols

    def deferred_reference(trainer):
        begin = time.perf_counter()
        try:
            return stock_deferred(trainer)
        finally:
            measurements["deferred_reference_seconds"] = time.perf_counter() - begin

    def run(trainer, context, **kwargs):
        if (
            torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name()
            or trainer.use_liger_kernel or bool(trainer.precompute_ref_logps) != precompute or trainer.ld_alpha is not None
            or trainer.ref_model is not None or not trl_dpo.is_peft_model(trainer.model)
            or not trainer.args.disable_dropout or trainer.args.gradient_accumulation_steps != 1
        ):
            raise RuntimeError("Expected pinned single-H200 dense DPO with dropout disabled and PEFT reference")
        adapters = {name: p for name, p in trainer.model.named_parameters() if p.requires_grad}
        if len(adapters) != 230:
            raise RuntimeError(f"Expected 230 native adapter tensors, saw {len(adapters)}")
        stock_compute = trainer._compute_loss
        stock_forward = trainer.model.forward
        stock_backward = trainer.accelerator.backward
        active = {}

        def host_digest(tensor):
            return digest(tensor.detach().to("cpu"))

        def forward(*args, **kwargs):
            if not torch.is_grad_enabled():
                if "reference_rng" in active:
                    raise RuntimeError("Expected a single reference forward per DPO step")
                before = capture_rng()
                result = stock_forward(*args, **kwargs)
                after = capture_rng()
                active["reference_rng"] = {"before_forward": before, "after_forward": after}
                if after != before:
                    raise RuntimeError("Pinned reference forward consumed RNG")
                return result
            if "before_policy" in active["rng"]:
                raise RuntimeError("Expected a single policy forward per DPO step")
            active["rng"]["before_policy"] = capture_rng()
            result = stock_forward(*args, **kwargs)
            active["rng"]["after_policy"] = capture_rng()
            return result

        def observe_reference_scores(stock_score):
            @wraps(stock_score)
            def score(*args, **kwargs):
                if "reference_logps" in active:
                    raise RuntimeError("Expected the native reference scorer once per DPO step")
                before = capture_rng()
                result = stock_score(*args, **kwargs)
                after = capture_rng()
                active["reference_rng"].update(before_scoring=before, after_scoring=after)
                if after != before:
                    raise RuntimeError("Pinned reference scorer consumed RNG")
                active["reference_logps"] = [host_digest(tensor) for tensor in result.sum(dim=1).chunk(2)]
                return result

            return score

        def compute(model, inputs, return_outputs):
            columns = ("ref_chosen_logps", "ref_rejected_logps")
            expected_columns = set(columns) if precompute else set()
            if active or return_outputs or set(columns).intersection(inputs) != expected_columns:
                raise RuntimeError("Unexpected native DPO inputs for this reference mode")
            torch.cuda.reset_peak_memory_stats()
            active["shape"] = list(inputs["input_ids"].shape)
            if timing_only:
                loss = stock_compute(model, inputs, return_outputs)
                active["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                return loss
            active["batch"] = {
                name: host_digest(inputs[name]) for name in ("input_ids", "attention_mask", "completion_mask")
            }
            active["rng"] = {"before_loss": capture_rng()}
            if precompute:
                active["reference_logps"] = [host_digest(inputs[name]) for name in columns]
            trainer.model.forward = forward
            try:
                if reference_first:
                    scores = trainer.compute_ref_log_probs(model, inputs)
                    loss = loss_with_reference(trainer, stock_compute, model, inputs, return_outputs, scores)
                else:
                    loss = stock_compute(model, inputs, return_outputs)
            finally:
                trainer.model.forward = stock_forward
            if "reference_logps" not in active or "after_policy" not in active["rng"]:
                raise RuntimeError("Reference and policy must both have run once")
            active["rng"]["after_loss"] = capture_rng()
            active["loss"] = float(loss.detach())
            active["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            return loss

        def backward(*args, **kwargs):
            stock_backward(*args, **kwargs)
            if timing_only:
                return
            active["rng"]["after_backward"] = capture_rng()
            active["raw_gradients"] = {name: host_digest(p.grad) for name, p in adapters.items() if p.grad is not None}
            if len(active["raw_gradients"]) != len(adapters):
                raise RuntimeError("Native backward did not produce gradients for every adapter")

        def before_update(optimizer, *_):
            if timing_only:
                return
            if not active or "raw_gradients" not in active or "optimizer_gradients" in active:
                raise RuntimeError("Unexpected native optimizer participation")
            optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
            if optimized != {id(p) for p in adapters.values()}:
                raise RuntimeError("Optimizer parameters differ from the 230 trainable adapters")
            if not starting_adapters:
                starting_adapters.update({name: host_digest(p) for name, p in adapters.items()})
            active["optimizer_gradients"] = {name: host_digest(p.grad) for name, p in adapters.items()}
            active["rng"]["before_optimizer"] = capture_rng()

        def after_update(optimizer, *_):
            if not active or (not timing_only and "optimizer_gradients" not in active):
                raise RuntimeError("Observed optimizer step without recorded input gradients")
            active["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            active["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            if not timing_only:
                active["rng"]["after_optimizer"] = capture_rng()
                active["updated_adapters"] = {name: host_digest(p) for name, p in adapters.items()}
                counts = [int(optimizer.state[p]["step"]) for p in adapters.values()]
                if set(counts) != {len(steps) + 1}:
                    raise RuntimeError(f"Unexpected AdamW optimizer update counters {set(counts)}")
                active["optimizer_update_count"] = int(counts[0])
            steps.append(active.copy())
            active.clear()

        trainer._compute_loss = compute
        trainer.accelerator.backward = backward
        hooks = (
            register_optimizer_step_pre_hook(before_update),
            register_optimizer_step_post_hook(after_update),
        )
        bindings = trl_preference._FP32_REBINDS if timing_only else tuple(
            (name, trl_fn, observe_reference_scores(fp32_fn) if name == "selective_log_softmax" else fp32_fn)
            for name, trl_fn, fp32_fn in trl_preference._FP32_REBINDS
        )
        retain_peaks()
        torch.cuda.synchronize()
        train_started = time.perf_counter()
        try:
            with patch.object(trl_preference, "_FP32_REBINDS", bindings):
                run_trainer(trainer, context, **kwargs)
        finally:
            for handle in hooks:
                handle.remove()
            trainer._compute_loss = stock_compute
            trainer.model.forward = stock_forward
            trainer.accelerator.backward = stock_backward
        torch.cuda.synchronize()
        measurements["training_seconds"] = time.perf_counter() - train_started
        if active:
            raise RuntimeError("Training ended with an incomplete optimizer receipt")

    entrypoint.run_trainer = run
    script = "scripts/training/preference/dpo.py"
    sys.argv = ["recording.py", script, str(config), f"--output_dir={directory / 'trainer'}", f"--max_steps={updates}"]
    if precompute:
        sys.argv.extend(("--precompute_ref_log_probs=true", "--precompute_ref_batch_size=4"))
    with (
        patch.object(torch.cuda, "reset_peak_memory_stats", reset),
        patch.object(trl_preference.TRLPreferenceMixin, "_sweep_reference_logps", sweep),
        patch.object(trl_preference.TRLPreferenceMixin, "_sweep_deferred_reference_splits", deferred_reference),
    ):
        recording.main()
        retain_peaks()
    measurements["process_seconds_since_probe_start"] = time.perf_counter() - started
    measurements["reference_sweeps"] = sweeps
    if precompute:
        train_sweeps = [item for item in sweeps if item["split"] == "train"]
        if len(train_sweeps) != 1 or train_sweeps[0]["batch_size"] != 4 or train_sweeps[0]["rows"] != 56:
            raise RuntimeError(f"Expected the full 56-pair native training sweep with batch four: {sweeps}")
    elif sweeps:
        raise RuntimeError(f"Unexpected actual reference sweeps: {sweeps}")
    stock = json.loads(recorded.read_text())
    if (
        stock["num_steps"] != updates or len(steps) != updates or stock["world_size"] != 1
        or stock["data_verification"]["result"] != "exact match"
        or stock["parameter_steps"] != {"0": [1] * updates}
        or stock["stepped_parameters"] != {"0": [230] * updates}
        or any(not math.isfinite(value) for value in stock["losses"] + stock["grad_norms"])
        or not any(step["shape"] == [8, 3503] for step in steps)
    ):
        raise RuntimeError("Incomplete exact canonical DPO or large-batch update receipt")
    receipt = {
        "reference_first": reference_first,
        "precompute": precompute,
        "timing_only": timing_only,
        "canonical_sha256": canonical_sha256,
        "starting_adapters": starting_adapters,
        "steps": steps,
        "peak_allocated_bytes": max(step["peak_allocated_bytes"] for step in steps),
        "long_batch_peak_allocated_bytes": max(
            step["peak_allocated_bytes"] for step in steps if step["shape"] == [8, 3503]
        ),
        "measurements": measurements,
    }
    (directory / "update-parity.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    (directory / "metrics.json").write_text(json.dumps({
        "reference_first": reference_first, "updates": updates, "canonical_sha256": canonical_sha256,
        "peak_allocated_bytes": receipt["peak_allocated_bytes"],
        "long_batch_peak_allocated_bytes": receipt["long_batch_peak_allocated_bytes"],
        "training_seconds": measurements["training_seconds"],
        "precompute": precompute, "timing_only": timing_only,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--reference-first", action="store_true")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--canonical", type=Path)
    parser.add_argument("--expected-canonical-sha")
    parser.add_argument("--precompute", action="store_true")
    parser.add_argument("--timing-only", action="store_true")
    options = parser.parse_args()
    if (options.precompute or options.timing_only) and (options.updates is None or options.reference_first):
        parser.error("The existing-option comparison needs recorded updates in the native reference order")
    if options.updates is None:
        capture(options.config, options.result, options.reference_first)
    else:
        if options.updates < 6 or options.canonical is None or not options.expected_canonical_sha:
            parser.error("An update receipt requires at least 6 steps and an exact canonical input pin")
        capture_updates(
            options.config, options.result, options.reference_first, options.updates,
            options.canonical, options.expected_canonical_sha, precompute=options.precompute, timing_only=options.timing_only,
        )


if __name__ == "__main__":
    main()
