"""Decode previously generated latents after the H3 transformer process exits."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio


def write(path, obj):
    q = path.with_suffix(".tmp")
    q.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(q, path)


def main():
    run_dir = Path(os.environ["H3_EVAL_ROOT"])
    input_dir = run_dir / "inputs"
    model_dir = Path(os.environ["H3_MODEL_ROOT"])

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["lora"], required=True)
    args = parser.parse_args()
    expected_step = json.loads((run_dir / "results" / args.variant / "run.json").read_text())[
        "checkpoint_step"
    ]
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    rows = json.loads((input_dir / "portable.json").read_text())
    assert len(rows) >= 1
    result_dir = run_dir / "results" / args.variant
    write(
        result_dir / "progress.json",
        {"phase": "loading_decoders", "completed": 0, "total": len(rows)},
    )
    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(
            model_dir / "vae", torch_dtype=torch.float32, local_files_only=True
        )
        .to("cuda:0")
        .eval()
    )
    vae.set_attention_backend("native")
    audio_vae = (
        AutoencoderKLMiniMaxH3Audio.from_pretrained(
            model_dir / "audio_vae", torch_dtype=torch.float32, local_files_only=True
        )
        .to("cuda:0")
        .eval()
    )
    summary = (
        json.loads((result_dir / "results.json").read_text())
        if (result_dir / "results.json").exists()
        else []
    )
    completed_ids = {item["id"] for item in summary}
    for idx, row in enumerate(rows):
        start = time.time()
        case = result_dir / row["case_dir"]
        if row["id"] in completed_ids:
            assert (case / "pred.mp4").is_file() and (case / "metadata.json").is_file()
            print("SKIP_COMPLETED", row["id"], flush=True)
            continue
        lat = torch.load(case / "generated_latents.pt", map_location="cpu", weights_only=True)
        assert (
            lat["id"] == row["id"]
            and lat["variant"] == args.variant
            and lat["step"] == expected_step
            and lat["seed"] == 42
        )
        zv = lat["video"].to("cuda:0")
        za = lat["audio"].to("cuda:0")
        write(
            result_dir / "progress.json",
            {"phase": "decoding", "completed": idx, "total": len(rows), "id": row["id"]},
        )
        zv = (
            zv * torch.tensor(vae.config.latents_std, device="cuda:0")[None, :, None, None, None]
            + torch.tensor(vae.config.latents_mean, device="cuda:0")[None, :, None, None, None]
        )
        za = (
            za * torch.tensor(audio_vae.config.latents_std, device="cuda:0")[None, :, None]
            + torch.tensor(audio_vae.config.latents_mean, device="cuda:0")[None, :, None]
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pixels = vae.decode(zv, return_dict=False)[0].float()
            sound = audio_vae.decode(za, return_dict=False)[0].float()
        pixels = (
            pixels * torch.tensor([0.229, 0.224, 0.225], device="cuda:0")[None, :, None, None, None]
            + torch.tensor([0.485, 0.456, 0.406], device="cuda:0")[None, :, None, None, None]
        ).clamp(0, 1)
        frames = (pixels[0].permute(1, 2, 3, 0).cpu().numpy() * 255).astype(np.uint8)[
            : row["output_frames"]
        ]
        audio = sound[:, 0].T.cpu().numpy()[: row["output_audio_samples"]]
        decoded_audio_samples = len(audio)
        end_padding = row["output_audio_samples"] - decoded_audio_samples
        assert 0 <= end_padding <= 800, (
            row["id"],
            decoded_audio_samples,
            row["output_audio_samples"],
        )
        if end_padding:
            audio = np.pad(audio, ((0, end_padding), (0, 0)), mode="constant")
        assert (
            len(frames) == row["output_frames"]
            and len(audio) == row["output_audio_samples"]
            and np.isfinite(audio).all()
        )
        sf.write(case / "pred_audio.wav", audio, 32000, subtype="FLOAT")
        spec = row["media_spec"]
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f'{spec["width"]}x{spec["height"]}',
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-i",
            str(case / "pred_audio.wav"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(case / "pred.mp4"),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        proc.communicate(frames.tobytes())
        assert proc.returncode == 0
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_entries",
                    "stream=codec_type,nb_read_frames",
                    "-of",
                    "json",
                    str(case / "pred.mp4"),
                ],
                text=True,
            )
        )
        assert {s["codec_type"] for s in probe["streams"]} >= {"video", "audio"}
        assert (
            int(next(s["nb_read_frames"] for s in probe["streams"] if s["codec_type"] == "video"))
            == row["output_frames"]
        )
        item = {
            "id": row["id"],
            "variant": args.variant,
            "checkpoint_step": expected_step,
            "sampling_steps": 50,
            "seed": 42,
            "denoising_seconds": lat["elapsed_seconds"],
            "decode_seconds": time.time() - start,
            "frames": len(frames),
            "audio_samples": len(audio),
            "decoded_audio_samples": decoded_audio_samples,
            "end_padding_samples": end_padding,
            "audio_rms": float(np.sqrt(np.square(audio).mean())),
            "audio_peak": float(np.abs(audio).max()),
            "target_values_used": False,
            "output": str(case / "pred.mp4"),
        }
        write(case / "metadata.json", item)
        summary.append(item)
        write(result_dir / "results.json", summary)
        print("CASE_COMPLETE", json.dumps(item), flush=True)
        write(
            result_dir / "progress.json",
            {"phase": "case_complete", "completed": idx + 1, "total": len(rows), "id": row["id"]},
        )
        del zv, za, pixels, sound, frames, audio, lat
        with torch.cuda.device(0):
            torch.cuda.empty_cache()
    write(
        result_dir / "progress.json",
        {"phase": "finished", "completed": len(rows), "total": len(rows)},
    )


if __name__ == "__main__":
    main()
