import json
from pathlib import Path

import torch


def load_transformer(checkpoint):
    """Load the complete H3 transformer on the process's first visible GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; install a CUDA-enabled PyTorch build and allocate GPUs"
        )
    import diffusers
    from accelerate import init_empty_weights
    from accelerate.utils import load_checkpoint_in_model, set_module_tensor_to_device
    from diffusers import MiniMaxH3Transformer3DModel

    device = "cuda:0"
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    with init_empty_weights():
        model = MiniMaxH3Transformer3DModel.from_config(config)
    mapping = {"": device}
    load_checkpoint_in_model(
        model,
        str(checkpoint),
        device_map=mapping,
        dtype=torch.bfloat16,
        keep_in_fp32_modules=model._keep_in_fp32_modules,
    )
    # Accelerate 1.12 honors keep_in_fp32_modules only for dtype=float16,
    # not bfloat16. Restore original FP32 bytes from the checkpoint; casting
    # already-rounded BF16 weights back to FP32 is not an adequate fix.
    from safetensors import safe_open

    indices = list(Path(checkpoint).glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise RuntimeError(f"Expected one real safetensors index, found {indices}")
    weight_map = json.loads(indices[0].read_text())["weight_map"]
    fp32_names = [
        name
        for name, _ in model.named_parameters()
        if any(part in model._keep_in_fp32_modules for part in name.split("."))
    ]
    groups = {}
    for name in fp32_names:
        if name not in weight_map:
            raise RuntimeError(f"Required FP32 parameter missing from checkpoint: {name}")
        groups.setdefault(weight_map[name], []).append(name)
    for filename, names in groups.items():
        with safe_open(str(Path(checkpoint) / filename), framework="pt", device="cpu") as shard:
            for name in names:
                original = shard.get_tensor(name)
                if original.dtype != torch.float32:
                    raise RuntimeError(
                        f"Expected original FP32 H3 parameter: {name} {original.dtype}"
                    )
                set_module_tensor_to_device(
                    model, name, device, value=original, dtype=torch.float32
                )
    named = dict(model.named_parameters())
    assert fp32_names and all(named[name].dtype == torch.float32 for name in fp32_names)
    assert all(p.dtype == torch.bfloat16 for name, p in named.items() if name not in fp32_names)
    if any(p.device != torch.device(device) for p in named.values()):
        raise RuntimeError(f"Expected all transformer weights on {device}")
    for name, buffer in list(model.named_buffers()):
        if buffer.is_meta:
            raise RuntimeError(f"Unmaterialized buffer {name}")
        if buffer.device != torch.device(device):
            set_module_tensor_to_device(model, name, device, value=buffer)
    model.set_attention_backend("native")
    model.enable_gradient_checkpointing()
    model.train()
    return model, {
        "diffusers": diffusers.__file__,
        "device_map": mapping,
        "checkpoint": str(checkpoint),
        "backend": "native",
        "original_fp32_parameters_restored": fp32_names,
        "fp32_parameter_count": sum(named[name].numel() for name in fp32_names),
        "mixed_precision_verified": True,
    }
