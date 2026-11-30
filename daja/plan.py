"""Turn an editing instruction and its source video into an H3 Ref2VA prompt."""

import argparse
import gc
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Source video with audio")
    parser.add_argument("--instruction", required=True, help="The original editing instruction")
    parser.add_argument("--edit-type", required=True, choices=("add", "remove", "replace"))
    parser.add_argument("--thinker", type=Path, default=Path("weights/Qwen3-Omni-30B-A3B-Thinking"))
    parser.add_argument("--writer", type=Path, default=Path("weights/Qwen3-8B"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if not args.instruction.strip():
        parser.error("--instruction must contain text")
    for path in (args.video, args.thinker / "config.json", args.writer / "config.json"):
        if not path.is_file():
            parser.error(f"Missing file: {path}")

    import torch
    from daja.planning.thinking import analyze
    from daja.planning.writing import write_prompt

    if not torch.cuda.is_available():
        parser.error("The planner requires a CUDA GPU.")
    args.output.mkdir(parents=True, exist_ok=False)
    print("Analyzing source video and audio...", flush=True)
    analysis, duration = analyze(args.thinker, args.video, args.instruction)
    (args.output / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Both stages run on the first visible GPU, one model at a time.
    gc.collect()
    torch.cuda.empty_cache()
    print("Writing the H3 editing prompt...", flush=True)
    prompt = write_prompt(args.writer, args.instruction, args.edit_type, analysis, duration)
    path = args.output / "h3_prompt.txt"
    path.write_text(prompt + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
