"""Prepare synchronized source media for the Qwen thinker."""

import json
import math
import subprocess
from fractions import Fraction

import av
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize


def read_source(path):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames,avg_frame_rate:format=duration",
        "-of", "json", str(path),
    ])
    metadata = json.loads(probe)
    if not metadata["streams"]:
        raise ValueError(f"No video stream in {path}")
    stream = metadata["streams"][0]
    total = int(stream["nb_read_frames"])
    fps = float(Fraction(stream["avg_frame_rate"]))
    duration = float(metadata["format"]["duration"])
    if total < 2 or fps <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("The source must have at least two frames and a positive duration.")

    # Qwen samples at 2 FPS, in pairs for its temporal patches.
    count = int(min(total, 768, max(4, total / fps * 2))) // 2 * 2
    indices = set(torch.linspace(0, total - 1, count).round().long().tolist())
    frames = []
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in indices:
                frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")))
    if len(frames) != count:
        raise ValueError(f"Decoded {len(frames)} of {count} requested video frames.")
    pixels = torch.stack(frames).permute(0, 3, 1, 2)
    height, width = pixels.shape[-2:]
    # Qwen uses 14-pixel patches with 2x2 spatial merging.
    factor = 28
    max_pixels = min(262144, int(128000 * factor**2 * 0.9 * 2 / count))
    size = smart_resize(height, width, factor=factor, min_pixels=128 * factor**2,
                        max_pixels=max_pixels)
    video = resize(pixels, size, InterpolationMode.BICUBIC, antialias=True).float()

    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    audio = np.frombuffer(pcm, dtype="<f4").copy()
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("The source must include a decodable audio track.")
    return video, audio, duration
