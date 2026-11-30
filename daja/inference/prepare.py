"""Encode a source video, its soundtrack and its H3 editing prompt."""

import argparse
import gc
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import soundfile as sf
import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, ModularPipeline
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3VideoReference
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    audio_latent_num_frames,
    video_latent_num_frames,
)
from diffusers.modular_pipelines.modular_pipeline import PipelineState

from daja.core.ref2va_conditioning import build_bundle
from daja.inference import RESOLUTIONS, add_resolution_argument


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--id", required=True)
    add_resolution_argument(parser)
    args = parser.parse_args()
    width, height = RESOLUTIONS[args.resolution]
    case_dir = Path(args.output)
    case_dir.mkdir(parents=True, exist_ok=True)
    assert not (case_dir / "manifest.jsonl").exists(), "Use a fresh output directory"
    model_dir = Path(os.environ["H3_MODEL_ROOT"])
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    input_video = Path(args.video)
    prompt_file = Path(args.prompt)
    prompt = prompt_file.read_text()
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,r_frame_rate,avg_frame_rate",
                "-of",
                "json",
                str(input_video),
            ],
            text=True,
        )
    )["streams"][0]
    if any(Fraction(probe[key]) != 24 for key in ("r_frame_rate", "avg_frame_rate")):
        raise ValueError("Input video must be constant 24 fps")
    valid_frames = int(probe["nb_read_frames"])
    if valid_frames < 1:
        raise ValueError("Empty source video")
    padded_frames = max(22, 5 + 17 * ((valid_frames - 5 + 16) // 17))
    required_sections = (
        "subject_definitions",
        "summary",
        "retention_analysis",
        "detailed_description",
        "overall_soundscape",
        "non_diegetic_music",
    )
    missing = [key for key in required_sections if key + ":" not in prompt]
    if missing:
        raise ValueError(f"Missing H3 prompt sections: {missing}")
    duration = padded_frames / 24
    aligned_video = case_dir / "source.mp4"
    aligned_audio = case_dir / "source.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-threads",
            "2",
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-vf",
            f"fps=24,scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,tpad=stop_mode=clone:stop={padded_frames-valid_frames}",
            "-frames:v",
            str(padded_frames),
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "3",
            "-threads",
            "2",
            str(aligned_video),
            "-map",
            "0:a:0",
            "-af",
            f"aresample=32000,apad,atrim=end_sample={round(duration*32000)}",
            "-ac",
            "2",
            "-ar",
            "32000",
            "-c:a",
            "pcm_s16le",
            str(aligned_audio),
        ],
        check=True,
    )
    row = dict(
        id=args.id,
        output_frames=valid_frames,
        output_audio_samples=round(valid_frames * 32000 / 24),
        source_video=str(aligned_video),
        source_audio=str(aligned_audio),
        raw_source_video=str(input_video),
        h3_prompt=prompt,
        prompt_file=str(prompt_file),
        inference_cache=str(case_dir / "source_only.pt"),
        media_spec=dict(height=height, width=width, num_frames=padded_frames, fps=24),
        common_video_time_range_seconds=[0, duration],
    )
    pipe = ModularPipeline.from_pretrained(str(model_dir), workflow="ref2va")
    pipe.update_components(canvas_short_edge=height, canvas_max_pixels=height * width)

    def state():
        ref = MiniMaxH3VideoReference.from_file(str(aligned_video))
        assert ref.frames.shape == (padded_frames, height, width, 3)
        wave, sr = sf.read(aligned_audio, dtype="float32", always_2d=True)
        ref.audio = torch.from_numpy(wave.T.copy())
        ref.sample_rate = sr
        s = PipelineState()
        s.set("prompt", prompt)
        s.set("normalized_references", [ref])
        return s

    from transformers import Qwen3VLForConditionalGeneration

    pipe.load_components(
        names=["tokenizer", "processor"],
        pretrained_model_name_or_path=str(model_dir),
        local_files_only=True,
    )
    text = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir / "text_encoder",
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    pipe.update_components(text_encoder=text)
    with torch.no_grad():
        _, s = pipe.blocks.sub_blocks["text_encoder"](pipe, state())
    context = s.get("prompt_embeds").detach().cpu()
    tags = s.get("text_token_tags").cpu()
    pipe.update_components(text_encoder=None)
    del text, s
    gc.collect()
    torch.cuda.empty_cache()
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
    pipe.update_components(vae=vae, audio_vae=audio_vae)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, s = pipe.blocks.sub_blocks["vae_encoder"](pipe, state())
    provenance = dict(
        inference_only=True,
        target_values_used=False,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        source_sha256=hashlib.sha256(input_video.read_bytes()).hexdigest(),
        geometry=row["media_spec"],
    )
    bundle = build_bundle(
        context,
        tags,
        s.get("condition_latents")[0].cpu(),
        s.get("audio_condition_latents")[0].cpu(),
        torch.zeros(
            1, 24, video_latent_num_frames(padded_frames, 17, 5), height // 16, width // 16
        ),
        torch.zeros(2 * audio_latent_num_frames(padded_frames), 32),
        provenance,
    )
    del bundle["target_video"], bundle["target_audio"]
    torch.save(bundle, row["inference_cache"])
    (case_dir / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    print("SOURCE_ONLY_CACHE_READY", flush=True)


if __name__ == "__main__":
    main()
