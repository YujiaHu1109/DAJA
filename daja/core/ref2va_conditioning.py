"""Build Ref2VA token layouts and flow-matching inputs."""

from types import SimpleNamespace

import torch

LAYOUT_KEYS = ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")


def build_bundle(
    context,
    text_token_tags,
    source_video_latent,
    source_audio_rows,
    target_video_latent,
    target_audio_rows,
    provenance,
):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3Ref2VAPrepareLayoutStep,
        patchify_video_latents,
    )

    reference = SimpleNamespace(kind="video", has_audio=True)
    _, _, frames, height, width = target_video_latent.shape
    if target_audio_rows.ndim != 2 or target_audio_rows.shape[0] % 2:
        raise ValueError("Audio must be official channel-major stereo latent rows [2*T,32]")
    values = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        text_token_tags.cpu(),
        [reference],
        [source_video_latent.cpu()],
        [source_audio_rows.cpu()],
        frames,
        height,
        width,
        target_audio_rows.shape[0] // 2,
        (1, 2, 2),
        2,
        2,
        0,
    )
    return {
        "format": "h3_ref2va_pair_v1",
        "provenance": provenance,
        "context": context.detach().cpu(),
        "source_video": patchify_video_latents(source_video_latent, (1, 2, 2))
        .unsqueeze(0)
        .detach()
        .cpu(),
        "source_audio": source_audio_rows.unsqueeze(0).detach().cpu(),
        "target_video": patchify_video_latents(target_video_latent, (1, 2, 2))
        .unsqueeze(0)
        .detach()
        .cpu(),
        "target_audio": target_audio_rows.unsqueeze(0).detach().cpu(),
        "layout": dict(zip(LAYOUT_KEYS, values[:5])),
        "num_condition_video_rows": values[5],
        "num_condition_audio_rows": values[6],
    }


def validate_bundle(bundle, smoke=False):
    if bundle.get("format") != "h3_ref2va_pair_v1":
        raise ValueError("Unsupported cache format")
    provenance = bundle["provenance"]
    required = (
        "source_video",
        "target_video",
        "source_sha256",
        "target_sha256",
        "model_revision",
        "prompt_sha256",
        "real_media_encoded",
    )
    if any(not provenance.get(key) for key in required):
        raise ValueError("Cache lacks real-media/weight/prompt provenance")
    if provenance.get("smoke_only", False) != smoke:
        raise ValueError("Smoke cache must never enter formal training, or vice versa")
    for key in ("context", "source_video", "source_audio", "target_video", "target_audio"):
        t = bundle[key]
        if t.ndim != 3 or t.shape[0] != 1 or not torch.isfinite(t).all():
            raise ValueError(f"Invalid {key} tensor")
    assert bundle["source_video"].shape[1] == bundle["num_condition_video_rows"]
    assert bundle["source_audio"].shape[1] == bundle["num_condition_audio_rows"]


def prepare_forward(bundle, device, video_t=0.5, audio_t=0.5, seed=42):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

    from .flow_matching import noised_target

    gen = torch.Generator().manual_seed(seed)

    def noise(x):
        return torch.randn(x.shape, generator=gen).to(device)

    source_v = bundle["source_video"].to(device).float()
    source_a = bundle["source_audio"].to(device).float()
    target_v = bundle["target_video"].to(device).float()
    target_a = bundle["target_audio"].to(device).float()
    noisy_v, velocity_v = noised_target(target_v, noise(target_v), video_t)
    noisy_a, velocity_a = noised_target(target_a, noise(target_a), audio_t)
    # Ref2VA conditions on the source video at t = 0.999.
    source_v = 0.999 * source_v + 0.001 * noise(source_v)
    layout = {
        key: (value.float() if key == "position_ids" else value).to(device)
        for key, value in bundle["layout"].items()
    }
    timestep, timestep_indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        bundle["layout"]["video_indices"],
        bundle["layout"]["audio_indices"],
        bundle["num_condition_video_rows"],
        bundle["num_condition_audio_rows"],
        bundle["layout"]["text_indices"].numel(),
        video_t,
        audio_t,
        0.999,
        1.0,
    )
    return (
        dict(
            hidden_states=torch.cat([source_v, noisy_v], 1),
            audio_hidden_states=torch.cat([source_a, noisy_a], 1),
            encoder_hidden_states=bundle["context"].to(device),
            timestep=timestep.to(device),
            timestep_indices=timestep_indices.to(device),
            return_dict=False,
            **layout,
        ),
        velocity_v,
        velocity_a,
    )
