"""Run the stock static FP8 conversion and shard writer with optional CUDA arithmetic."""

import argparse
from dataclasses import replace

import torch

from halo.checkpoint.tools.fp8_dequant import run_dequant_conversion, static_fp8_rules
from halo.log import configure_cli_logging


def cuda_rules(source):
    rules = static_fp8_rules(source)
    torch.cuda.set_device(0)

    def convert(name, tensor, scale):
        if scale is None:
            return rules.convert(name, tensor, scale)
        return rules.convert(name, tensor.cuda(), scale.cuda()).cpu()

    return replace(rules, convert=convert)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    configure_cli_logging()
    run_dequant_conversion(
        args.model, args.output, tool="convert_mistral4_bf16",
        rules=cuda_rules if args.device == "cuda" else static_fp8_rules,
    )


if __name__ == "__main__":
    main()
