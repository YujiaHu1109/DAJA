"""Single-node data-parallel training with a complete model on each GPU."""

import os
import sys
import json
import random
import time
import signal
import math
import hashlib
from pathlib import Path
from datetime import timedelta
from contextlib import nullcontext

R = Path(os.environ["DAJA_TRAIN_ROOT"]).resolve()
rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
# Set visibility before importing torch; supports GPU indices or UUIDs.
visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
if len(visible) != world or len(set(visible)) != world or not 0 <= rank < world:
    raise RuntimeError("Expected one distinct visible GPU per training rank")
if (
    int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world
    or int(os.environ.get("LOCAL_RANK", "-1")) != rank
):
    raise RuntimeError("Only single-node training is supported")
gpu = visible[rank]
os.environ["CUDA_VISIBLE_DEVICES"] = gpu
import torch
import torch.distributed as dist
from daja.core.audio_lora import install_dual_audio_lora, token_roles
from daja.core.checkpoint import adapter_state
from daja.core.cuda_utils import load_transformer
from daja.core.ref2va_conditioning import prepare_forward
from daja.training.data import load_approved_cache
from daja.core.flow_matching import paired_timesteps, modality_loss

cfg = json.loads(Path(os.environ["DAJA_TRAIN_CONFIG"]).read_text())
cfg["max_steps"] = int(os.environ["DAJA_MAX_STEPS"])
cfg["model"] = os.environ["H3_MODEL_ROOT"]
cfg["offload_activations"] = os.environ.get("DAJA_OFFLOAD_ACTIVATIONS") == "1"
torch.set_num_threads(3)
torch.manual_seed(cfg["seed"])
torch.cuda.set_device(0)
dist.init_process_group(
    "gloo", init_method="env://", rank=rank, world_size=world, timeout=timedelta(minutes=60)
)
nccl_group = dist.new_group(backend="nccl", timeout=timedelta(minutes=60))
if os.environ.get("H3_COMM_SMOKE") == "1":
    v = torch.tensor([float(rank + 1)], device="cuda:0")
    dist.all_reduce(v, op=dist.ReduceOp.SUM, group=nccl_group)
    v.div_(world)
    assert abs(v.item() - (world + 1) / 2) < 1e-6
    metadata = [None] * world
    dist.all_gather_object(metadata, rank)
    assert metadata == list(range(world))
    print(
        json.dumps(
            {
                "comm_smoke": "ok",
                "rank": rank,
                "allocated_devices": [gpu],
                "mean": v.item(),
            }
        ),
        flush=True,
    )
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0)


def event(x):
    print(json.dumps({"rank": rank, **x}), flush=True)


def rows(name):
    manifest = Path(os.environ["DAJA_DATA_DIR"]) / name
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    for record in records:
        record["latent_cache"] = str((manifest.parent / record["latent_cache"]).resolve())
    return records


audio = rows("audio_train.jsonl")
av = rows("av_train.jsonl")
val = rows("av_validation.jsonl")
assert audio and av and val
model, runtime = load_transformer(Path(cfg["model"]) / "transformer_ref")
report = install_dual_audio_lora(model, 64, 64)
assert (
    report["trainable_parameters"] == 321126400
    and report["trainable_by_role"] == {"source": 160563200, "target": 160563200}
    and len(report["modules"]) == 200
)
named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
params = [p for _, p in named]
shapes = [(n, list(p.shape), str(p.dtype)) for n, p in named]
layout = hashlib.sha256(json.dumps(shapes).encode()).hexdigest()
layouts = [None] * world
dist.all_gather_object(layouts, layout)
assert len(set(layouts)) == 1
optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0, foreach=False)
rng = random.Random(cfg["seed"] + rank)
(R / "runtime").mkdir(exist_ok=True)
(R / "runtime" / f"rank{rank}.json").write_text(
    json.dumps(
        {
            "rank": rank,
            "allocated_devices": [gpu],
            "runtime": runtime,
            "lora": report,
        }
    )
)


def get_bundle(row, kind):
    if kind == "av":
        return load_approved_cache(row)
    b = torch.load(row["latent_cache"], map_location="cpu", weights_only=True)
    assert b["format"] == "h3_audio_only_v1" and b["provenance"]["real_media_encoded"]
    assert (
        b["provenance"]["id"] == row["id"]
        and b["provenance"]["prompt_sha256"]
        == hashlib.sha256(row["h3_prompt"].encode()).hexdigest()
    )
    assert (
        b["source_video"].shape == b["target_video"].shape == (1, 0, 96)
        and b["layout"]["video_indices"].numel() == 0
        and b["num_condition_video_rows"] == 0
    )
    return b


def loss_for(b, seed, u, kind):
    vt, at = paired_timesteps(u, 12.0, 3.0)
    inputs, tv, ta = prepare_forward(b, "cuda:0", vt, at, seed)
    inputs["h3_token_roles"] = token_roles(b)
    padding = b.get("provenance", {}).get("padding", {})
    if kind == "av" and (padding.get("loss_mask_required") or padding.get("seconds", 0)):
        assert "audio_valid_mask" in b and "video_valid_mask" in b, "padded sample missing masks"
    if kind != "av":
        assert "audio_valid_mask" in b, "audio-only sample missing mask"
    offload = cfg["offload_activations"] and kind == "av" and torch.is_grad_enabled()
    with torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext():
        pv, pa = model(**inputs)
    la = modality_loss(pa, ta, b["num_condition_audio_rows"], b.get("audio_valid_mask"))
    lv = (
        modality_loss(pv, tv, b["num_condition_video_rows"], b.get("video_valid_mask"))
        if kind == "av"
        else torch.zeros((), device=la.device)
    )
    return la, lv, la + cfg["video_loss_weight"] * lv


def norm_by_role():
    result = {}
    for projection in ("to_q", "to_k", "to_v", "to_out.0"):
        for role in ("source", "target"):
            total = 0.0
            for n, p in named:
                if f".attn.{projection}." in n and f".lora_{role}_" in n and p.grad is not None:
                    total += float(p.grad.detach().float().square().sum().cpu())
            result[f"{projection}_{role}"] = math.sqrt(total)
    return result


def sync_gradients():
    # Average adapter gradients across GPUs. Gloo carries the run metadata.
    bucket = []
    size = 0
    limit = 4 * 1024 * 1024

    def flush():
        nonlocal bucket, size
        if not bucket:
            return
        buf = torch.cat(
            [p.grad.detach().reshape(-1).to(device="cuda:0", dtype=torch.float32) for p in bucket]
        )
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=nccl_group)
        buf.div_(world)
        offset = 0
        for p in bucket:
            count = p.numel()
            p.grad.copy_(
                buf[offset : offset + count]
                .reshape(p.shape)
                .to(device=p.device, dtype=p.grad.dtype)
            )
            offset += count
        bucket = []
        size = 0

    for p in params:
        if p.grad is None:
            raise RuntimeError("Missing trainable gradient")
        if bucket and size + p.numel() > limit:
            flush()
        bucket.append(p)
        size += p.numel()
    flush()


def digest_params():
    h = hashlib.sha256()
    for n, p in named:
        h.update(n.encode())
        h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


stop = False


def handle(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, handle)
signal.signal(signal.SIGINT, handle)
dist.barrier()
event(
    {
        "event": "START",
        "allocated_devices": [gpu],
        "trainable": sum(p.numel() for p in params),
        "global_batch": world,
    }
)
for step in range(1, cfg["max_steps"] + 1):
    start = time.monotonic()
    kind = "av" if step % 5 == 0 else "audio_only"
    pool = av if kind == "av" else audio
    row = pool[rng.randrange(len(pool))]
    bundle = get_bundle(row, "av" if kind == "av" else "audio")
    optimizer.zero_grad(set_to_none=True)
    u = max(0.0001, min(0.9999, rng.random()))
    audio_loss, video_loss, loss = loss_for(bundle, rng.randrange(2**31), u, kind)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("nonfinite loss")
    if step == 5:
        vg = torch.autograd.grad(video_loss, params, retain_graph=True, allow_unused=True)
        vn = math.sqrt(
            sum(float(x.detach().float().square().sum().cpu()) for x in vg if x is not None)
        )
        assert math.isfinite(vn) and vn > 0, "video loss has no LoRA gradient"
        vv = [None] * world
        dist.all_gather_object(vv, vn)
        if rank == 0:
            (R / "video_gradient_audit.json").write_text(
                json.dumps(
                    {
                        "step": step,
                        "video_loss_to_lora_grad_norm_by_rank": vv,
                        "video_weight": cfg["video_loss_weight"],
                    }
                )
            )
        del vg
    loss.backward()
    raw_norms = norm_by_role() if step == 1 else None
    if raw_norms is not None:
        assert all(math.isfinite(v) and v > 0 for v in raw_norms.values())
    if world > 1:
        sync_gradients()
    norm = math.sqrt(sum(float(p.grad.detach().float().square().sum().cpu()) for p in params))
    assert math.isfinite(norm) and norm > 0
    scale = min(1.0, 1.0 / (norm + 1e-6))
    for p in params:
        p.grad.mul_(scale)
    warm = cfg["warmup_steps"]
    lr = cfg["learning_rate"] * (
        step / warm
        if step <= warm
        else 0.5 * (1 + math.cos(math.pi * (step - warm) / (cfg["max_steps"] - warm)))
    )
    for group in optimizer.param_groups:
        group["lr"] = lr
    if step == 1:
        watched = {
            role: next(
                p
                for n, p in named
                if f".lora_{role}_" in n and p.grad is not None and bool((p.grad != 0).any())
            )
            for role in ("source", "target")
        }
        before = {role: p.detach().clone() for role, p in watched.items()}
    optimizer.step()
    torch.cuda.synchronize()
    if step == 1:
        update = {
            role: float((p.detach() - before[role]).abs().sum().cpu())
            for role, p in watched.items()
        }
        assert all(math.isfinite(v) and v > 0 for v in update.values())
        hashes = [None] * world
        dist.all_gather_object(hashes, digest_params())
        assert len(set(hashes)) == 1, "replica divergence after first update"
        audits = [None] * world
        dist.all_gather_object(
            audits,
            {
                "rank": rank,
                "grad_norms": raw_norms,
                "optimizer_update_l1": update,
                "parameter_sha256": hashes[rank],
            },
        )
        if rank == 0:
            (R / "first_step_audit.json").write_text(
                json.dumps(
                    {"step": 1, "global_batch": world, "replicas_identical": True, "ranks": audits},
                    indent=2,
                )
            )
    losses = [None] * world
    dist.all_gather_object(
        losses,
        {
            "audio": float(audio_loss.detach().cpu()),
            "video": float(video_loss.detach().cpu()),
            "total": float(loss.detach().cpu()),
        },
    )
    if rank == 0:
        record = {
            "step": step,
            "sample_type": kind,
            "audio_loss": sum(x["audio"] for x in losses) / world,
            "video_loss": sum(x["video"] for x in losses) / world if kind == "av" else None,
            "weighted_video_loss": (
                cfg["video_loss_weight"] * sum(x["video"] for x in losses) / world
                if kind == "av"
                else None
            ),
            "total_loss": sum(x["total"] for x in losses) / world,
            "rank_losses": losses,
            "grad_norm": norm,
            "lr": lr,
            "seconds": time.monotonic() - start,
            "wall_time": time.time(),
            "global_batch": world,
        }
        with (R / f"train_dp{world}.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
        event(record)
    if step == 1 or step % cfg["checkpoints_every"] == 0 or step == cfg["max_steps"]:
        states = [None] * world
        dist.all_gather_object(
            states,
            {
                "rank": rank,
                "python_rng": rng.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
        )
        if rank == 0:
            checkpoint_dir = R / f"checkpoints_dp{world}"
            checkpoint_dir.mkdir(exist_ok=True)
            p = checkpoint_dir / f"step_{step:05}.pt"
            assert not p.exists()
            tmp = p.with_suffix(".partial")
            torch.save(
                {
                    "step": step,
                    "adapter": adapter_state(model),
                    "optimizer": optimizer.state_dict(),
                    "rng_states": states,
                    "config": cfg,
                    "adapter_type": f"dual_audio_QKVO_dp{world}_mp1",
                },
                tmp,
            )
            os.replace(tmp, p)
        dist.barrier()
    if step % cfg["av_validation_every"] == 0 or step == cfg["max_steps"]:
        if rank == 0:
            model.eval()
            values = []
            with torch.no_grad():
                for j, row in enumerate(val):
                    b = get_bundle(row, "av")
                    for k, u0 in enumerate((0.25, 0.5, 0.75)):
                        values.append(
                            tuple(float(x.cpu()) for x in loss_for(b, 123456 + j * 3 + k, u0, "av"))
                        )
            assert all(math.isfinite(x) for row in values for x in row)
            with (R / f"validation_dp{world}.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "step": step,
                            "audio_loss": sum(x[0] for x in values) / len(values),
                            "video_loss": sum(x[1] for x in values) / len(values),
                            "total_loss": sum(x[2] for x in values) / len(values),
                            "values": values,
                        }
                    )
                    + "\n"
                )
            model.train()
        dist.barrier()
    del loss, audio_loss, video_loss, bundle
    if stop:
        raise RuntimeError("Stopped by signal; existing checkpoints preserved")
if rank == 0:
    (R / f"completed_dp{world}.json").write_text(
        json.dumps({"step": cfg["max_steps"], "stopped": False, "global_batch": world})
    )
dist.barrier()
dist.destroy_process_group()
