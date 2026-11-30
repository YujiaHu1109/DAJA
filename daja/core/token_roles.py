"""Packed token roles in H3 Ref2VA sequences."""

import torch

TEXT, SOURCE_VIDEO, SOURCE_AUDIO, TARGET_VIDEO, TARGET_AUDIO, PADDING = range(6)


def token_roles(bundle):
    layout = bundle["layout"]
    n = layout["token_tags"].numel()
    roles = torch.full((n,), PADDING, dtype=torch.long)
    vi = layout["video_indices"].cpu()
    ai = layout["audio_indices"].cpu()
    ti = layout["text_indices"].cpu()
    all_indices = torch.cat([vi, ai, ti])
    assert all_indices.numel() == n and torch.unique(all_indices).numel() == n
    nv = bundle["num_condition_video_rows"]
    na = bundle["num_condition_audio_rows"]
    roles[ti] = TEXT
    roles[vi[:nv]] = SOURCE_VIDEO
    roles[ai[:na]] = SOURCE_AUDIO
    roles[vi[nv:]] = TARGET_VIDEO
    roles[ai[na:]] = TARGET_AUDIO
    for key, indices in [("video_valid_mask", vi[nv:]), ("audio_valid_mask", ai[na:])]:
        if key in bundle:
            valid = bundle[key].cpu().reshape(-1)
            assert valid.numel() == indices.numel()
            roles[indices[valid <= 0]] = PADDING
    assert (roles == TARGET_AUDIO).any()
    return roles
