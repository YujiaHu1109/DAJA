"""Collect prepared source clips for a denoising run."""

import argparse
import json
from pathlib import Path


def build_index(root, trims=None):
    cases = root / "inputs" / "cases"
    rows = []
    for case in sorted(p for p in cases.iterdir() if p.is_dir()):
        manifest = case / "manifest.jsonl"
        records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        if len(records) != 1 or records[0]["id"] != case.name:
            raise ValueError(f"Expected one manifest entry with ID {case.name}: {manifest}")
        if not (case / "source_only.pt").is_file():
            raise FileNotFoundError(case / "source_only.pt")
        row = records[0]
        lengths = row if trims is None else trims[case.name]
        frames = lengths["output_frames"]
        samples = lengths["output_audio_samples"]
        max_samples = round(row["media_spec"]["num_frames"] * 32000 / row["media_spec"]["fps"])
        if type(frames) is not int or not 0 < frames <= row["media_spec"]["num_frames"]:
            raise ValueError(f"Invalid frame count for {case.name}: {frames}")
        if type(samples) is not int or not 0 < samples <= max_samples:
            raise ValueError(f"Invalid audio length for {case.name}: {samples}")
        rows.append(
            dict(row, case_dir=case.name, output_frames=frames, output_audio_samples=samples)
        )
    if not rows:
        raise ValueError(f"No cases in {cases}")
    dest = root / "inputs" / "portable.json"
    with dest.open("x") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--trim-json", type=Path, help="Per-case trim lengths for older caches")
    args = parser.parse_args()
    trims = json.loads(args.trim_json.read_text()) if args.trim_json else None
    print(build_index(args.root, trims))
