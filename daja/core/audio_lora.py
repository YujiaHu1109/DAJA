"""Independent source and target audio Q/K/V/O LoRAs on H3 packed tokens."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .token_roles import PADDING, SOURCE_AUDIO, TARGET_AUDIO
from .token_roles import token_roles as base_roles


def token_roles(bundle):
    roles = base_roles(bundle)
    padding = bundle.get("provenance", {}).get("padding", {})
    if padding.get("loss_mask_required", False) or bundle.get("provenance", {}).get(
        "audio_only", False
    ):
        ai = bundle["layout"]["audio_indices"].cpu()
        na = bundle["num_condition_audio_rows"]
        source = ai[:na]
        valid = bundle["audio_valid_mask"].cpu().reshape(-1)
        # Refuse to infer a source mask if the layouts do not match.
        if valid.numel() != source.numel() or bundle["source_audio"].shape[1] != valid.numel():
            raise ValueError(
                "Padded source requires an explicit compatible source-audio validity mask"
            )
        roles[source[valid <= 0]] = PADDING
    return roles


class DualAudioGatedLinear(nn.Module):
    def __init__(self, base, rank=16, alpha=16):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("Expected an unfused nn.Linear projection")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        for role in ("source", "target"):
            a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
            b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            setattr(self, f"lora_{role}_A", a)
            setattr(self, f"lora_{role}_B", b)
        self.register_buffer("source_gate", None, persistent=False)
        self.register_buffer("target_gate", None, persistent=False)

    def delta(self, x, role):
        gate = getattr(self, f"{role}_gate")
        if gate is None or gate.shape != (1, x.shape[1], 1):
            raise ValueError("Explicit audio role gate is missing or has an incorrect shape")
        a = getattr(self, f"lora_{role}_A")
        b = getattr(self, f"lora_{role}_B")
        return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype)) * self.scale * gate

    def forward(self, x):
        return self.base(x) + self.delta(x, "source") + self.delta(x, "target")


def install_dual_audio_lora(model, rank=16, alpha=16):
    model.requires_grad_(False)
    modules = []
    names = []
    for i, block in enumerate(model.transformer_blocks):
        if block.attn.fused_projections:
            raise ValueError("Fused QKV is unsupported")
        if not all(
            isinstance(x, nn.Linear)
            for x in (block.attn.to_q, block.attn.to_k, block.attn.to_v, block.attn.to_out[0])
        ):
            raise TypeError("Expected unfused, unmodified Q/K/V/O linear projections")
        block.attn.to_q = DualAudioGatedLinear(block.attn.to_q, rank, alpha)
        block.attn.to_k = DualAudioGatedLinear(block.attn.to_k, rank, alpha)
        block.attn.to_v = DualAudioGatedLinear(block.attn.to_v, rank, alpha)
        block.attn.to_out[0] = DualAudioGatedLinear(block.attn.to_out[0], rank, alpha)
        modules.extend([block.attn.to_q, block.attn.to_k, block.attn.to_v, block.attn.to_out[0]])
        names.extend(
            [
                f"transformer_blocks.{i}.attn.to_q",
                f"transformer_blocks.{i}.attn.to_k",
                f"transformer_blocks.{i}.attn.to_v",
                f"transformer_blocks.{i}.attn.to_out.0",
            ]
        )
    if len(modules) != 200:
        raise ValueError("Expected 50 H3 layers and 200 Q/K/V/O projections")

    def set_gates(_model, args, kwargs):
        roles = kwargs.pop("h3_token_roles", None)
        if roles is None or roles.ndim != 1 or roles.numel() != kwargs["token_tags"].numel():
            raise ValueError("Explicit matching packed token roles are required")
        roles = roles.to(modules[0].base.weight.device)
        source = (roles == SOURCE_AUDIO)[None, :, None]
        target = (roles == TARGET_AUDIO)[None, :, None]
        for module in modules:
            module.source_gate = source
            module.target_gate = target
        return args, kwargs

    model.register_forward_pre_hook(set_gates, with_kwargs=True)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert params and all(".lora_" in n for n in params)
    groups = {
        role: sum(p.numel() for n, p in params.items() if f".lora_{role}_" in n)
        for role in ("source", "target")
    }
    assert groups["source"] == groups["target"] and sum(groups.values()) == sum(
        p.numel() for p in params.values()
    )
    return dict(
        modules=names,
        rank=rank,
        alpha=alpha,
        dropout=0,
        trainable_names=list(params),
        trainable_parameters=sum(groups.values()),
        trainable_by_role=groups,
        frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        gate="independent SOURCE_AUDIO and TARGET_AUDIO Q/K/V/O; other tokens base only",
    )
