"""Edit a source clip with a DAJA adapter on a single NVIDIA GPU."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from daja.inference import add_resolution_argument
from daja.inference.build_index import build_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="H3 model directory")
    parser.add_argument("--adapter", type=Path, required=True, help="DAJA training checkpoint")
    parser.add_argument("--video", type=Path, required=True, help="24 FPS source clip with audio")
    parser.add_argument("--prompt", type=Path, required=True, help="H3 Ref2VA prompt file")
    parser.add_argument("--output", type=Path, required=True, help="New inference run directory")
    parser.add_argument(
        "--checkpoint-step", type=int, help="Check the loaded adapter's update number"
    )
    add_resolution_argument(parser)
    args = parser.parse_args()
    model, adapter = args.model.resolve(), args.adapter.resolve()
    video, prompt, output = args.video.resolve(), args.prompt.resolve(), args.output.resolve()
    for file in (model / "transformer_ref/config.json", adapter, video, prompt):
        if not file.is_file():
            parser.error(f"Missing file: {file}")
    env = dict(
        os.environ, H3_EVAL_ROOT=str(output), H3_MODEL_ROOT=str(model), H3_ADAPTER_PATH=str(adapter)
    )
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if args.checkpoint_step is not None:
        env["H3_CHECKPOINT_STEP"] = str(args.checkpoint_step)
    else:
        env.pop("H3_CHECKPOINT_STEP", None)

    def run(stage, *options):
        subprocess.run(
            [sys.executable, "-m", "daja.inference." + stage, *options],
            env=env,
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    output.mkdir(parents=True, exist_ok=False)
    case = output / "inputs/cases/case"
    run(
        "prepare",
        "--resolution",
        args.resolution,
        "--id",
        "case",
        "--video",
        str(video),
        "--prompt",
        str(prompt),
        "--output",
        str(case),
    )
    build_index(output)
    run("generate", "--variant", "lora")
    run("decode", "--variant", "lora")
    print(output / "results/lora/case/pred.mp4")


if __name__ == "__main__":
    main()
