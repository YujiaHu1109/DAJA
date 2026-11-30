"""Target-only padding masks for native 17-frame chunks and 800-sample audio hops."""

import math

import torch


def target_masks(valid_seconds, video_latent_shape, audio_rows, fps=24, rate=32000):
    _, _, frames, height, width = video_latent_shape
    # Each independent causal 17-pixel-frame chunk produces five temporal tokens
    # at endpoints 0,4,8,12,16; native VAE drops the final three tokens overall.
    pixel_endpoint = torch.arange(frames) // 5 * 17 + torch.arange(frames) % 5 * 4
    valid_pixels = math.floor(valid_seconds * fps + 1e-6)
    video = (pixel_endpoint < valid_pixels).float().repeat_interleave((height // 2) * (width // 2))
    if audio_rows % 2:
        raise ValueError("Expected native channel-major stereo audio rows")
    hops = audio_rows // 2
    audio = (((torch.arange(hops) + 1) * 800) <= math.floor(valid_seconds * rate)).float().repeat(2)
    if not video.any() or not audio.any():
        raise ValueError("Empty valid latent region")
    return video, audio


def require_bundle_masks(bundle):
    provenance = bundle["provenance"]
    if provenance.get("padding", {}).get("seconds", 0) > 0:
        for key in ("video_valid_mask", "audio_valid_mask"):
            if key not in bundle:
                raise ValueError(f"Padded bundle lacks {key}")
