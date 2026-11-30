import torch


def paired_timesteps(u, video_shift=12.0, audio_shift=3.0):
    if not 0 < u < 1:
        raise ValueError("Noise draw must lie in (0,1)")
    return tuple(1 - s * u / (1 + (s - 1) * u) for s in (video_shift, audio_shift))


def noised_target(clean, noise, t):
    """H3 data-ward time: t=0 noise, t=1 data; velocity = data - noise."""
    return t * clean + (1 - t) * noise, clean - noise


def modality_loss(prediction, target, reference_rows, valid_mask=None):
    """Target-only normalized MSE. Reference rows receive no direct flow loss."""
    prediction = prediction[:, reference_rows:].float()
    if prediction.shape != target.shape or not target.numel():
        raise ValueError(f"Target shape mismatch: {prediction.shape} vs {target.shape}")
    errors = (prediction - target.float()).square()
    if valid_mask is None:
        return errors.mean()
    mask = valid_mask.to(device=errors.device, dtype=errors.dtype)
    if mask.ndim == 1:
        mask = mask[None, :, None]
    if mask.ndim == 2:
        mask = mask[:, :, None]
    if mask.shape[:2] != errors.shape[:2] or mask.shape[-1] not in (1, errors.shape[-1]):
        raise ValueError("Invalid target-only loss mask shape")
    if not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
        raise ValueError("Loss mask must be finite and within [0,1]")
    mask = mask.expand_as(errors)
    if mask.sum() <= 0:
        raise ValueError("No valid supervision remains after padding mask")
    return (errors * mask).sum() / mask.sum()


def av_loss(
    video_prediction,
    audio_prediction,
    video_target,
    audio_target,
    reference_video_rows,
    reference_audio_rows,
    audio_weight=1.0,
    video_weight=0.0,
    video_valid_mask=None,
    audio_valid_mask=None,
):
    lv = modality_loss(video_prediction, video_target, reference_video_rows, video_valid_mask)
    la = modality_loss(audio_prediction, audio_target, reference_audio_rows, audio_valid_mask)
    return {"audio_loss": la, "video_loss": lv, "total_loss": audio_weight * la + video_weight * lv}
