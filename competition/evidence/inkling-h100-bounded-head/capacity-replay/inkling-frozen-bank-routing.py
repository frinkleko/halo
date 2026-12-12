"""Measure real Inkling Mini EP2 routing occupancy and stock frozen-bank decode."""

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

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.kernels.lowp import frozen_bank
from halo.kernels.lowp.dequant_triton import _mxfp8_bank_kernel, _nvfp4_bank_kernel
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, _FrozenBankGroupedMM
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from scripts.benchmarks.reference.launching import OOM_PATTERN, launch_env, render_config
from scripts.benchmarks.reference.rows import Point, load_rows

ROW = "inkling2-mini-sft-lora-1gpu"
RECORDER = "scripts/benchmarks/reference/recording.py"
WORLD_SIZE = 2
CAPTURE_FROM_STEP = 6
SHORT_BLOCK = 128


class ShortBankDecode:
    def __init__(self):
        self.checked = set()
        self.stock_support = frozen_bank.supports_fused_dequant
        self.stock_dequantize = frozen_bank.dequantize_bank_triton
        self.stock_bank_decode = FrozenExpertBank.dequantize_linear

    def supports(self, data, in_features):
        return self.stock_support(data, in_features) or (
            data.is_cuda and in_features % SHORT_BLOCK == 0
        )

    def dequantize(self, data, scales, global_scale, quant_format):
        num_experts, rows = data.shape[:2]
        width = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
        if self.stock_support(data, width):
            return self.stock_dequantize(data, scales, global_scale, quant_format)
        out = torch.empty((num_experts, rows, width), dtype=torch.bfloat16, device=data.device)
        grid = (num_experts * rows, width // SHORT_BLOCK)
        if quant_format == "nvfp4":
            scale_groups = 1 if global_scale.ndim == 1 else global_scale.shape[1]
            _nvfp4_bank_kernel[grid](
                data.contiguous(), scales.contiguous(), global_scale.float().contiguous(), out,
                rows // scale_groups, K=width, BLOCK_K=SHORT_BLOCK,
            )
        else:
            _mxfp8_bank_kernel[grid](
                data.contiguous(), scales.contiguous(), out, K=width, BLOCK_K=SHORT_BLOCK,
            )
        check = quant_format, width, num_experts
        if check not in self.checked:
            bank = FrozenExpertBank(quant_format, data, scales, global_scale)
            with patch.object(frozen_bank, "supports_fused_dequant", self.stock_support):
                expected = self.stock_bank_decode(bank)
            if not torch.equal(expected.view(torch.int16), out.view(torch.int16)):
                raise RuntimeError(f"Short-block decode differs from eager BF16 bits: {check}")
            self.checked.add(check)
        return out

    def install(self):
        frozen_bank.supports_fused_dequant = self.supports
        frozen_bank.dequantize_bank_triton = self.dequantize


class FrozenBankTrace:
    def __init__(self):
        self.step = None
        self.layers = {}
        self.weights = {}
        self.routing = []
        self.decoding = []
        self.backward = False
        self.projection_phase = None

    def install(self):
        training_step = DistributedTrainerMixin.training_step
        compute = EPExpertComputeMixin._compute_experts_grouped
        build = EPFrozenBankMixin.build_frozen_bank
        decode = FrozenExpertBank.dequantize_linear
        backward = _FrozenBankGroupedMM.backward

        def trace_training_step(trainer, model, inputs, num_items_in_batch=None):
            step = int(trainer.state.global_step) + 1
            if step < CAPTURE_FROM_STEP:
                return training_step(trainer, model, inputs, num_items_in_batch)
            if not self.layers:
                self.layers = {
                    module: name
                    for name, module in model.named_modules()
                    if isinstance(module, EPFrozenBankMixin) and module.has_frozen_banks
                }
                if not self.layers:
                    raise RuntimeError("The real model has no frozen quantized expert groups")
            self.step = step
            try:
                return training_step(trainer, model, inputs, num_items_in_batch)
            finally:
                self.step = None

        def trace_compute(layer, tokens, experts, weights, output_dtype, *, recv_counts):
            if self.step is None or layer not in self.layers:
                return compute(layer, tokens, experts, weights, output_dtype, recv_counts=recv_counts)
            if recv_counts is None or len(recv_counts) != layer.experts_per_rank:
                raise RuntimeError("The real expert layer has no EP receive counts")
            self.projection_phase = "checkpoint_replay" if torch.is_grad_enabled() else "forward"
            self.routing.append(
                {
                    "step": self.step,
                    "layer": self.layers[layer],
                    "phase": self.projection_phase,
                    "receive_counts": list(recv_counts),
                }
            )
            try:
                return compute(layer, tokens, experts, weights, output_dtype, recv_counts=recv_counts)
            finally:
                self.projection_phase = None

        def trace_build(layer, name):
            bank = build(layer, name)
            if self.step is not None and layer in self.layers:
                self.weights[bank.data.data_ptr()] = (self.layers[layer], name)
            return bank

        def trace_decode(bank, start=0, end=None):
            if self.step is None:
                return decode(bank, start, end)
            key = self.weights.get(bank.data.data_ptr())
            if key is None:
                return decode(bank, start, end)
            begin = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = decode(bank, start, end)
            finish.record()
            self.decoding.append(
                (
                    {
                        "step": self.step,
                        "layer": key[0],
                        "projection": key[1],
                        "phase": "backward" if self.backward else self.projection_phase,
                        "format": bank.quant_format,
                        "experts_decoded": result.shape[0],
                        "fused": frozen_bank.supports_fused_dequant(bank.data, bank.in_features),
                    },
                    begin,
                    finish,
                )
            )
            return result

        def trace_backward(ctx, grad_output):
            self.backward = True
            try:
                return backward(ctx, grad_output)
            finally:
                self.backward = False

        DistributedTrainerMixin.training_step = trace_training_step
        EPExpertComputeMixin._compute_experts_grouped = trace_compute
        EPFrozenBankMixin.build_frozen_bank = trace_build
        FrozenExpertBank.dequantize_linear = trace_decode
        _FrozenBankGroupedMM.backward = staticmethod(trace_backward)

    def write(self, path, checked):
        torch.cuda.synchronize()
        if not self.routing or not self.decoding:
            raise RuntimeError("Training did not exercise both routed dispatch and quantized decode")
        by_format = {record["format"] for record, _, _ in self.decoding}
        if by_format != {"nvfp4", "mxfp8"}:
            raise RuntimeError(f"Both published checkpoint formats must run, observed {by_format}")
        decoded = [{**record, "milliseconds": begin.elapsed_time(end)} for record, begin, end in self.decoding]
        path.write_text(
            json.dumps({"routing": self.routing, "decoding": decoded, "bitwise_checks": checked}) + "\n"
        )


def run_rank(args):
    candidate = ShortBankDecode() if args.short_block else None
    if candidate is not None:
        candidate.install()
    trace = FrozenBankTrace()
    trace.install()
    sys.argv = [RECORDER, args.entry, str(args.config)]
    runpy.run_path(RECORDER, run_name="__main__")
    checked = [] if candidate is None else sorted(candidate.checked)
    if candidate is not None and {kind for kind, _, experts in checked if experts > 1} != {"nvfp4", "mxfp8"}:
        raise RuntimeError(f"Full-bank bitwise proof did not run for both formats: {checked}")
    trace.write(args.config.parent / f"frozen-bank-rank-{os.environ['RANK']}.json", checked)


def measure(args):
    row = load_rows()[ROW]
    point = Point(args.sequence, args.batch)
    run_dir = args.output.parent
    values = launch_env(args.root, row, point, args.steps, run_dir)
    config = run_dir / "config.yaml"
    stock = render_config(Path(row["config"]).read_text(), values)
    config.write_text(
        stock
        + "\nexpert_parallel_size: 2\nexpert_tensor_parallel_size: 1\n"
        + "ep_lazy_loading: true\nfrozen_quantized_experts: true\nlowp_precision: bf16\n"
        + "merge_expert_lora_on_save: false\nsave_sharded_ep: false\n"
    )
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc-per-node={WORLD_SIZE}",
    ]
    if args.no_trace:
        command += [RECORDER, row["script"], str(config)]
    else:
        command += [str(Path(__file__).resolve()), "rank", str(config), row["script"]]
        if args.short_block:
            command.append("--short-block")
    with Path(values["REF_CANON"]).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "model": row["model"],
        "sequence": point.seq,
        "batch": point.batch,
        "steps": args.steps,
        "canonical_sha256": digest,
    }
    environment = os.environ | row["env"] | values
    if args.allow_oom:
        log = run_dir / "training.log"
        with log.open("w") as stream:
            status = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT).returncode
        if status:
            text = log.read_text()
            if not OOM_PATTERN.search(text):
                print(text[-6500:], flush=True)
                raise SystemExit(status)
            result |= {
                "fit_status": "does not fit",
                "fit_receipt": 1,
                "failure_excerpt": [line.strip() for line in text.splitlines() if OOM_PATTERN.search(line)][:6],
            }
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            return
    else:
        subprocess.run(command, env=environment, check=True)
    recording = json.loads(Path(values["REF_OUT"]).read_text())
    if (
        recording["num_steps"] != args.steps
        or recording["world_size"] != WORLD_SIZE
        or recording["data_verification"]["result"] != "exact match"
        or len(recording["losses"]) != args.steps
        or not all(math.isfinite(value) for value in recording["losses"])
        or len(recording["grad_norms"]) != args.steps
        or not all(value is not None and math.isfinite(value) for value in recording["grad_norms"])
        or not all(steps == [1] * args.steps for steps in recording["parameter_steps"].values())
    ):
        raise RuntimeError("The stock recorder did not confirm the planned real training")
    result |= {
        "fit_status": "fits",
        "fit_receipt": 1,
        "peak_mem_allocated_gib": recording["peak_mem_allocated_gib"],
        "peak_mem_reserved_gib": recording["peak_mem_reserved_gib"],
        "steady_tokens_per_second_per_gpu": recording["tokens_per_second_per_gpu"],
    }
    if args.no_trace:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        return
    traces = [
        json.loads((run_dir / f"frozen-bank-rank-{rank}.json").read_text())
        for rank in range(WORLD_SIZE)
    ]
    routing = [record for trace in traces for record in trace["routing"]]
    decoding = [record for trace in traces for record in trace["decoding"]]
    empties = [
        sum(count == 0 for count in record["receive_counts"])
        for record in routing
        if record["phase"] == "forward"
    ]
    if not empties:
        raise RuntimeError("No original-forward receive counts were recorded")
    result |= {
        "routing_calls": len(routing),
        "original_forward_calls": len(empties),
        "forward_calls_with_empty_experts": sum(count > 0 for count in empties),
        "max_empty_experts": max(empties),
        "empty_assignment_slots_fraction": sum(empties) / sum(
            len(record["receive_counts"]) for record in routing if record["phase"] == "forward"
        ),
        "decode_calls": len(decoding),
        "decode_ms_sum_both_gpus": sum(record["milliseconds"] for record in decoding),
        "nonfused_decode_calls": sum(not record["fused"] for record in decoding),
        "bitwise_checks": [trace["bitwise_checks"] for trace in traces],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    rank = modes.add_parser("rank")
    rank.add_argument("config", type=Path)
    rank.add_argument("entry")
    rank.add_argument("--short-block", action="store_true")
    launch = modes.add_parser("measure")
    launch.add_argument("output", type=Path)
    launch.add_argument("--root", type=Path, required=True)
    launch.add_argument("--sequence", type=int, required=True)
    launch.add_argument("--batch", type=int, default=1)
    launch.add_argument("--steps", type=int, default=8)
    launch.add_argument("--allow-oom", action="store_true")
    variant = launch.add_mutually_exclusive_group()
    variant.add_argument("--short-block", action="store_true")
    variant.add_argument("--no-trace", action="store_true")
    args = parser.parse_args()
    if args.mode == "rank":
        run_rank(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
