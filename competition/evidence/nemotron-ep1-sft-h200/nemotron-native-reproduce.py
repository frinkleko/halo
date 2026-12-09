"""Rebuild and launch one native Lightning SFT point in a fresh scratch directory."""

import argparse
import json
import os
import runpy
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sequence", type=int)
    parser.add_argument("canonical_sha256")
    parser.add_argument("--canonical-batch-cap", type=int, default=1)
    args = parser.parse_args()
    started = time.monotonic()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lightning-cold-", dir=args.scratch) as work:
        root = Path(work)
        for key, relative in (
            ("HF_HOME", "hf"),
            ("HF_DATASETS_CACHE", "datasets-cache"),
            ("XDG_CACHE_HOME", "xdg"),
            ("TRITON_CACHE_DIR", "triton-cache"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor-cache"),
            ("CUDA_CACHE_PATH", "cuda-cache"),
            ("HALO_DATA_ROOT", "halo-data"),
            ("TMPDIR", "tmp"),
        ):
            directory = root / relative
            directory.mkdir()
            os.environ[key] = str(directory)
        for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ.pop(key, None)
        native = runpy.run_path(str(Path(__file__).with_name("nemotron-native-lora.py")))
        preparation = args.output.with_name("preparation.json")
        native["prepare"](
            root,
            args.config,
            preparation,
            (args.sequence,),
            batch_cap=args.canonical_batch_cap,
        )
        prepared = json.loads(preparation.read_text())
        if prepared["canonical_sha256"][str(args.sequence)] != args.canonical_sha256:
            raise ValueError("The cold rebuild does not match the measured canonical data")
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        native["measure"](root, args.config, args.output, args.sequence)
        receipt = json.loads(args.output.read_text())
    receipt["cold_wall_s"] = time.monotonic() - started
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
