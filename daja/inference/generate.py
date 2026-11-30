"""Denoise on one GPU and save audio-video latents for decoding."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    audio_latent_num_frames,
    video_latent_num_frames,
)

from daja.core.audio_lora import install_dual_audio_lora, token_roles
from daja.core.checkpoint import load_adapter
from daja.core.cuda_utils import load_transformer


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
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    assert args.steps == 50
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    rows = json.loads((input_dir / "portable.json").read_text())
    assert len(rows) >= 1
    requested_step = os.environ.get("H3_CHECKPOINT_STEP")
    result_dir = run_dir / "results" / args.variant
    result_dir.mkdir(parents=True, exist_ok=False)
    write(
        result_dir / "progress.json", {"phase": "loading_model", "completed": 0, "total": len(rows)}
    )
    model, runtime = load_transformer(model_dir / "transformer_ref")
    report = install_dual_audio_lora(model, 64, 64)
    assert report["trainable_parameters"] == 321126400 and len(report["modules"]) == 200
    checkpoint = torch.load(
        Path(os.environ["H3_ADAPTER_PATH"]), map_location="cpu", weights_only=True
    )
    expected_step = int(checkpoint["step"])
    if requested_step is not None and expected_step != int(requested_step):
        raise ValueError("Adapter checkpoint step does not match --checkpoint-step")
    assert len(checkpoint["adapter"]) == 800
    load_adapter(model, checkpoint["adapter"])
    del checkpoint
    digest = hashlib.sha256()
    with Path(os.environ["H3_ADAPTER_PATH"]).open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    adapter_digest = digest.hexdigest()
    model.eval()
    model.requires_grad_(False)
    model.disable_gradient_checkpointing()
    write(
        result_dir / "run.json",
        {
            "variant": args.variant,
            "checkpoint_step": expected_step,
            "adapter_sha256": adapter_digest,
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
            "sampling_steps": 50,
            "seed": 42,
            "source_only": True,
            "target_values_used": False,
            "runtime": runtime,
            "case_ids": [r["id"] for r in rows],
        },
    )
    print("MODEL_READY", args.variant, flush=True)
    for idx, row in enumerate(rows):
        start = time.time()
        case = result_dir / row["case_dir"]
        case.mkdir()
        data = input_dir / "cases" / row["case_dir"]
        b = torch.load(data / "source_only.pt", map_location="cpu", weights_only=True)
        assert (
            b["provenance"]["inference_only"]
            and not b["provenance"]["target_values_used"]
            and not ({"target_video", "target_audio"} & set(b))
        )
        assert (
            b["provenance"]["prompt_sha256"]
            == hashlib.sha256(row["h3_prompt"].encode()).hexdigest()
        )
        (case / "prompt.txt").write_text(row["h3_prompt"])
        roles = token_roles(b)
        spec = row["media_spec"]
        nf = spec["num_frames"]
        h = spec["height"] // 16
        w = spec["width"] // 16
        lf = video_latent_num_frames(nf, 17, 5)
        na = audio_latent_num_frames(nf)
        nv = b["num_condition_video_rows"]
        nr = b["num_condition_audio_rows"]
        assert (
            b["layout"]["video_indices"].numel() - nv == lf * (h // 2) * (w // 2)
            and b["layout"]["audio_indices"].numel() - nr == na * 2
        )
        rng = torch.Generator().manual_seed(42)
        vnoise = patchify_video_latents(torch.randn((1, 24, lf, h, w), generator=rng), (1, 2, 2))
        anoise = torch.randn((2 * na, 32), generator=rng)
        source_v = 0.999 * b["source_video"][0].float() + 0.001 * torch.randn(
            b["source_video"][0].shape, generator=rng
        )
        v = torch.cat([source_v, vnoise]).to("cuda:0")
        au = torch.cat([b["source_audio"][0].float(), anoise]).to("cuda:0")
        layout = {
            k: (x.float() if k == "position_ids" else x).to("cuda:0")
            for k, x in b["layout"].items()
        }
        context = b["context"].to("cuda:0")
        vs = MiniMaxH3Scheduler.from_pretrained(model_dir / "scheduler", local_files_only=True)
        ads = MiniMaxH3Scheduler.from_pretrained(
            model_dir / "audio_scheduler", local_files_only=True
        )
        vs.set_timesteps(args.steps + 1, device="cuda:0")
        ads.set_timesteps(args.steps + 1, device="cuda:0")
        assert len(vs.timesteps) == len(ads.timesteps) == args.steps
        with torch.inference_mode():
            for step, (vt, at) in enumerate(
                zip(vs.timesteps.cpu().tolist(), ads.timesteps.cpu().tolist())
            ):
                ts, ti = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                    b["layout"]["video_indices"],
                    b["layout"]["audio_indices"],
                    nv,
                    nr,
                    b["layout"]["text_indices"].numel(),
                    vt,
                    at,
                    max(vt, 0.999),
                    1.0,
                )
                tick = time.time()
                pv, pa = model(
                    hidden_states=v[None],
                    audio_hidden_states=au[None],
                    encoder_hidden_states=context,
                    timestep=ts.to("cuda:0"),
                    timestep_indices=ti.to("cuda:0"),
                    return_dict=False,
                    h3_token_roles=roles,
                    **layout,
                )
                v[nv:] = vs.step(pv[0, nv:].float(), vs.timesteps[step], v[nv:], return_dict=False)[
                    0
                ]
                au[nr:] = ads.step(
                    pa[0, nr:].float(), ads.timesteps[step], au[nr:], return_dict=False
                )[0]
                assert torch.isfinite(v).all() and torch.isfinite(au).all()
                torch.cuda.synchronize()
                progress = {
                    "phase": "denoising",
                    "completed": idx,
                    "total": len(rows),
                    "variant": args.variant,
                    "id": row["id"],
                    "sampling_step": step + 1,
                    "sampling_steps": 50,
                    "seconds": time.time() - tick,
                }
                write(result_dir / "progress.json", progress)
                print(json.dumps(progress), flush=True)
            zv = (
                v[nv:]
                .reshape(1, lf, h // 2, w // 2, 24, 1, 2, 2)
                .permute(0, 4, 1, 5, 2, 6, 3, 7)
                .reshape(1, 24, lf, h, w)
                .contiguous()
                .cpu()
            )
            za = au[nr:].reshape(2, na, 32).permute(0, 2, 1).contiguous().cpu()
            assert torch.isfinite(zv).all() and torch.isfinite(za).all()
            torch.save(
                {
                    "video": zv,
                    "audio": za,
                    "id": row["id"],
                    "variant": args.variant,
                    "step": expected_step,
                    "seed": 42,
                    "elapsed_seconds": time.time() - start,
                },
                case / "generated_latents.pt",
            )
        write(
            result_dir / "progress.json",
            {
                "phase": "latent_complete",
                "completed": idx + 1,
                "total": len(rows),
                "variant": args.variant,
                "id": row["id"],
            },
        )
        del v, au, vnoise, anoise, source_v, layout, context, b, pv, pa, zv, za
        torch.cuda.empty_cache()
    write(
        result_dir / "progress.json",
        {
            "phase": "denoising_finished",
            "completed": len(rows),
            "total": len(rows),
            "variant": args.variant,
        },
    )


if __name__ == "__main__":
    main()
