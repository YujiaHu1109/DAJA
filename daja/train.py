"""Train one data-parallel replica per visible GPU on a single node."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="H3 model directory")
    parser.add_argument(
        "--data", type=Path, required=True, help="Directory with the three JSONL manifests"
    )
    parser.add_argument("--output", type=Path, required=True, help="New training run directory")
    parser.add_argument("--steps", type=int, required=True, help="Number of optimizer updates")
    parser.add_argument("--config", type=Path, default=project / "configs/train.json")
    parser.add_argument(
        "--offload-activations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store saved audio-video activations in host RAM during training",
    )
    args = parser.parse_args()

    devices = [
        x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()
    ]
    if not devices or len(set(devices)) != len(devices):
        parser.error("Select distinct GPUs using CUDA_VISIBLE_DEVICES, for example 0 or 0,1")
    if args.steps < 1:
        parser.error("--steps must be positive")
    model = args.model.resolve()
    data = args.data.resolve()
    output = args.output.resolve()
    config = args.config.resolve()
    for file in (
        model / "transformer_ref/config.json",
        data / "audio_train.jsonl",
        data / "av_train.jsonl",
        data / "av_validation.jsonl",
        config,
    ):
        if not file.is_file():
            parser.error(f"Missing file: {file}")
    settings = json.loads(config.read_text())
    for key in ("checkpoints_every", "av_validation_every"):
        if settings[key] < 1:
            parser.error(f"{key} must be positive")
    if settings["warmup_steps"] < 0:
        parser.error("warmup_steps must be nonnegative")
    output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        DAJA_TRAIN_ROOT=str(output),
        DAJA_TRAIN_CONFIG=str(config),
        DAJA_DATA_DIR=str(data),
        DAJA_MAX_STEPS=str(args.steps),
        DAJA_OFFLOAD_ACTIVATIONS=str(int(args.offload_activations)),
        H3_MODEL_ROOT=str(model),
    )
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.chdir(project)
    os.execve(
        sys.executable,
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={len(devices)}",
            "--module",
            "daja.training.worker",
        ],
        env,
    )


if __name__ == "__main__":
    main()
