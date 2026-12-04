"""Check the pointwise-fused Glimmer residual pair in a canonical first-step comparison."""

import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.benchmarks.reference.compare import ensure_data, resolve_measure_point
from scripts.benchmarks.reference.launching import FITS, Job, launch, launch_overrides
from scripts.benchmarks.reference.rows import load_rows

ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"
POINT = "2048x8"
TREES = {
    "stock": "db5cca3f2f529557a50dc9c76d116469dfbbdb32",
    "pointwise": "cc67b401914aab9b2061ded581c793e6533b4308",
}
SCRATCH = Path("/reference-shared")
CAPTURE_ENV = "GLIMMER_FIRST_STEP_CAPTURE"


def capture_first_step():
    """Invoke the usual SFT entrypoint and copy the first complete gradient before its normal clipping."""
    sft = import_module("halo.trainers.sft")

    class GradientCaptureTrainer(sft.DistributedSFTTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            initial_parameters = hashlib.sha256()
            initial_tensors = 0
            for name, parameter in self.model.named_parameters():
                if not parameter.requires_grad:
                    continue
                initial_tensors += 1
                initial_parameters.update(json.dumps((name, list(parameter.shape), str(parameter.dtype))).encode())
                value = parameter.detach().cpu().contiguous().view(-1).view(torch.uint8)
                initial_parameters.update(memoryview(value.numpy()))

            self._capture_forward_dropout = False
            self._dropout_calls = 0
            self._dropout_trace = hashlib.sha256()
            for name, layer in self.model.named_modules():
                if not isinstance(layer, torch.nn.Dropout) or layer.p == 0:
                    continue

                def record_dropout(module, inputs, name=name):
                    if not self._capture_forward_dropout or not module.training:
                        return
                    tensor = inputs[0]
                    rng = torch.cuda.get_rng_state(tensor.device) if tensor.is_cuda else torch.get_rng_state()
                    self._dropout_trace.update(json.dumps((name, list(tensor.shape), module.p)).encode())
                    self._dropout_trace.update(rng.numpy().tobytes())
                    self._dropout_calls += 1

                layer.register_forward_pre_hook(record_dropout)

            original_clip = self.accelerator.clip_grad_norm_
            receipt = Path(os.environ["REF_OUT"]).parent
            captured = False

            def clip(parameters, max_norm, norm_type=2):
                nonlocal captured
                if captured:
                    raise RuntimeError("The first-step diagnostic observed more than one clipping call")
                captured = True
                params = list(parameters)
                active = {id(p) for p in params if p.grad is not None}
                gradients = {
                    name: value.grad.detach().cpu().contiguous()
                    for name, value in self.model.named_parameters()
                    if id(value) in active
                }
                if not active or len(gradients) != len(active):
                    raise RuntimeError("The clipping parameters did not map one-to-one to named gradients")
                adapter_dropout = {name: cfg.lora_dropout for name, cfg in self.model.peft_config.items()}
                text_config = self.model.config.get_text_config()
                attention_dropout = text_config.attention_dropout
                if (
                    not adapter_dropout
                    or attention_dropout != 0
                    or (any(adapter_dropout.values()) and not self._dropout_calls)
                ):
                    raise RuntimeError("The diagnostic did not trace the configured Glimmer dropout")
                path = receipt / "pre-clip.safetensors"
                save_file(gradients, path)
                norm = original_clip(params, max_norm, norm_type=norm_type)
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                (receipt / "gradient-capture.json").write_text(
                    json.dumps(
                        {
                            "sha256": digest,
                            "tensors": len(gradients),
                            "elements": sum(grad.numel() for grad in gradients.values()),
                            "initial_trainable_tensors": initial_tensors,
                            "initial_trainable_sha256": initial_parameters.hexdigest(),
                            "reported_pre_clip_norm": float(norm),
                            "max_grad_norm": float(max_norm),
                            "attention_dropout": attention_dropout,
                            "adapter_dropout": adapter_dropout,
                            "forward_dropout_calls": self._dropout_calls,
                            "forward_dropout_rng_sha256": self._dropout_trace.hexdigest(),
                            "seed": self.args.seed,
                            "data_seed": self.args.data_seed,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                return norm

            self.accelerator.clip_grad_norm_ = clip

        def compute_loss(self, *args, **kwargs):
            self._capture_forward_dropout = True
            try:
                return super().compute_loss(*args, **kwargs)
            finally:
                self._capture_forward_dropout = False

    sft.DistributedSFTTrainer = GradientCaptureTrainer
    sys.argv[0] = str(Path.cwd() / "scripts/training/sft.py")
    runpy.run_path(sys.argv[0], run_name="__main__")


def summarize_pair(first, second):
    """Compute aggregate errors and the parameters contributing most to the difference."""
    with (
        safe_open(first, framework="pt", device="cpu") as left,
        safe_open(second, framework="pt", device="cpu") as right,
    ):
        names = left.keys()
        if names != right.keys():
            raise ValueError("Gradient parameter names differ across arms")
        records = []
        for name in names:
            first_grad, second_grad = left.get_tensor(name), right.get_tensor(name)
            if first_grad.shape != second_grad.shape or first_grad.dtype != second_grad.dtype:
                raise ValueError(f"Gradient layout differs for {name}")
            a = first_grad.flatten().float()
            b = second_grad.flatten().float()
            delta = a - b
            records.append(
                {
                    "name": name,
                    "base_norm_sq": float(a.dot(a)),
                    "head_norm_sq": float(b.dot(b)),
                    "dot": float(a.dot(b)),
                    "delta_sq": float(delta.dot(delta)),
                    "different_values": int(torch.count_nonzero(delta)),
                }
            )
    norms = {
        key: math.fsum(item[key] for item in records) for key in ("base_norm_sq", "head_norm_sq", "dot", "delta_sq")
    }
    if (
        not all(math.isfinite(value) for value in norms.values())
        or min(norms["base_norm_sq"], norms["head_norm_sq"]) <= 0
    ):
        raise ValueError("An arm has nonfinite or zero aggregate gradients")
    denominator = math.sqrt(norms["base_norm_sq"] * norms["head_norm_sq"])
    return {
        "base_fp32_norm": math.sqrt(norms["base_norm_sq"]),
        "head_fp32_norm": math.sqrt(norms["head_norm_sq"]),
        "relative_l2": math.sqrt(norms["delta_sq"] / norms["base_norm_sq"]),
        "cosine": norms["dot"] / denominator,
        "different_values": sum(item["different_values"] for item in records),
        "largest_contributors": sorted(records, key=lambda item: -item["delta_sq"])[:24],
    }


def compare_first_step():
    """Run the isolated oracle, then compare two repeats per runtime tree on stock data."""
    # The diagnostic driver needs no process group. Each single-rank child opens its own group.
    for key in tuple(os.environ):
        if key in {
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
        } or key.startswith("TORCHELASTIC_"):
            os.environ.pop(key)

    exact_test = import_module("tests.gpu.kernels.test_muse_glimmer_sandwich_norm")
    for width in (512, 6656):
        exact_test._exercise_exact_pair(torch.device("cuda", torch.cuda.current_device()), width)
        print(f"Exact isolated residual pair at width {width}", flush=True)
    repo = Path.cwd()
    worktrees = SCRATCH / "glimmer-gradient-trees"
    worktrees.mkdir()
    roots = {arm: worktrees / arm for arm in TREES}
    for arm, tree in roots.items():
        subprocess.run(["git", "worktree", "add", "--quiet", "--detach", str(tree), TREES[arm]], cwd=repo, check=True)
    root = SCRATCH / "glimmer-gradient-data"
    root.mkdir()
    result = SCRATCH / "results" / "glimmer-pointwise-first-step"
    row = load_rows()[ROW_ID]
    point = resolve_measure_point(row, POINT)
    data_sha256 = ensure_data(root, row, [point.seq], roots["stock"])
    templates = {(tree / row["config"]).read_text() for tree in roots.values()}
    if len(templates) != 1:
        raise RuntimeError("The Glimmer recipes differ across arms")
    (template,) = templates
    config = yaml.safe_load(template)
    job = Job(
        row=row
        | {"steps": 1, "script": str(Path(__file__).resolve()), "env": row.get("env", {}) | {CAPTURE_ENV: "1"}},
        template=template,
        overrides=tuple(launch_overrides(row, config)),
        trees=roots,
        root=root,
        out=result,
        timeout=360,
        identity="muse-glimmer-pointwise-first-step",
        repo=repo,
        head=None,
        resume=False,
    )
    runs = {}
    for name in ("stock-1", "pointwise-1", "pointwise-2", "stock-2"):
        arm = name.rsplit("-", 1)[0]
        run_dir = result / name
        status, recording = launch(job, point, arm, run_dir)
        if status != FITS or recording["num_steps"] != 1 or recording["halo_commit"] != TREES[arm]:
            raise RuntimeError(
                f"The {name} first step did not finish on its pinned tree. See {run_dir / 'launch.log'}"
            )
        capture = json.loads((run_dir / "gradient-capture.json").read_text())
        runs[name] = {
            **capture,
            "loss": recording["losses"][0],
            "recorded_grad_norm": recording["grad_norms"][0],
            "batch_digests": recording["batch_digests"],
            "layout_digests": recording["layout_digests"],
            "data_verification": recording["data_verification"],
        }
        print(f"{name}: pre-clip norm {capture['reported_pre_clip_norm']:.6f}", flush=True)
    for key in (
        "batch_digests",
        "layout_digests",
        "data_verification",
        "tensors",
        "elements",
        "initial_trainable_tensors",
        "initial_trainable_sha256",
        "seed",
        "data_seed",
        "attention_dropout",
        "adapter_dropout",
        "forward_dropout_calls",
        "forward_dropout_rng_sha256",
    ):
        if len({json.dumps(run[key], sort_keys=True) for run in runs.values()}) != 1:
            raise RuntimeError(f"The captured runs disagree in {key}")
    if any(run["data_verification"]["result"] != "exact match" for run in runs.values()):
        raise RuntimeError("A captured run failed canonical data verification")
    pairs = [(f"{arm}-1", f"{arm}-2") for arm in TREES]
    pairs.extend((f"stock-{repeat}", f"pointwise-{repeat}") for repeat in (1, 2))
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    comparisons = {
        f"{base}:{head}": summarize_pair(
            result / base / "pre-clip.safetensors", result / head / "pre-clip.safetensors"
        )
        for base, head in pairs
    }
    stock_repeat = comparisons["stock-1:stock-2"]
    # Combine the same-node stock repeats with the earlier measured stock control.
    cosine_floor = min(stock_repeat["cosine"], 0.9999494418957433)
    relative_l2_ceiling = max(stock_repeat["relative_l2"], 0.013840870545798108)
    cross = [comparisons[f"stock-{i}:pointwise-{i}"] for i in (1, 2)]
    all_losses_match = len({run["loss"] for run in runs.values()}) == 1
    gradient_gate = all(
        row["cosine"] >= cosine_floor and row["relative_l2"] <= relative_l2_ceiling for row in cross
    )
    (result / "gradient-comparisons.json").write_text(
        json.dumps(
            {
                "scope": "One canonical, untimed 2Kx8 step on one H200, repeated twice per tree",
                "trees": TREES,
                "data_sha256": data_sha256,
                "runs": runs,
                "comparisons": comparisons,
                "qualification": {
                    "passed": all_losses_match and gradient_gate,
                    "first_loss_exact": all_losses_match,
                    "pointwise_within_stock_gradient_range": gradient_gate,
                    "cosine_floor": cosine_floor,
                    "relative_l2_ceiling": relative_l2_ceiling,
                },
            },
            indent=2,
        )
        + "\n"
    )

    if not (all_losses_match and gradient_gate):
        raise RuntimeError("Pointwise residual first-step gradients exceeded the stock repeated-launch range")


if __name__ == "__main__":
    if os.environ.get(CAPTURE_ENV) == "1":
        capture_first_step()
    else:
        compare_first_step()
