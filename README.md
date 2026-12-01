# Decoupled Adaptation, Joint Alteration: Instruction-Guided Audio-Video Editing Made Simple

<br>

<a href="https://arxiv.org/abs/2611.41728"><img src="https://img.shields.io/badge/arXiv%20paper-2611.41728-b31b1b.svg" alt="arXiv"></a>
<a href="https://yujiahu1109.github.io/DAJA/"><img src="https://img.shields.io/badge/GitHub-Pages-blue.svg?logo=github" alt="Project Page"></a>
<a href="https://huggingface.co/Cicici1109/DAJA"><img src="https://img.shields.io/badge/🤗_HuggingFace-Model-ffbd45.svg" alt="Hugging Face Model"></a>

> **Decoupled Adaptation, Joint Alteration: Instruction-Guided Audio-Video Editing Made Simple**
> <br>
> Yujia Hu and [Songhua Liu](https://huage001.github.io)
> <br>
> Shanghai Jiao Tong University

**DAJA** edits objects and their sounds from a single instruction while preserving the rest of the scene. We freeze a pretrained audio-video model and train adapters on its source and target audio tokens, using audio-only editing pairs and a small set of paired audio-video examples. A two-stage planner identifies which objects and sounds an edit affects, then translates that analysis into a generation prompt. On a 180-case benchmark, DAJA improves both visual and audio editing fidelity over the pretrained model.

https://github.com/user-attachments/assets/ff3f2979-99c0-4e8c-81ec-2d100be0e603

*Turn on the sound and wear headphones to hear the edits.*

## Installation

From the repository root on a Linux machine with NVIDIA GPUs, install PyTorch for CUDA 12.8 and the project dependencies.

```bash
conda create -n daja -c conda-forge python=3.13 ffmpeg pip -y
conda activate daja
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Checkpoints

Download the [MiniMax-H3 Ref2VA backbone](https://huggingface.co/MiniMaxAI/MiniMax-H3) and the [DAJA adapter](https://huggingface.co/Cicici1109/DAJA).

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include 'model_index.json' --include 'modular_model_index.json' --include 'LICENSE' \
  --include 'transformer_ref/*' --include 'text_encoder/*' \
  --include 'tokenizer/*' --include 'processor/*' \
  --include 'vae/*' --include 'audio_vae/*' \
  --include 'scheduler/*' --include 'audio_scheduler/*' \
  --local-dir weights/MiniMax-H3
```

```bash
hf auth login
hf download Cicici1109/DAJA daja_h3_lora.pt --local-dir weights/DAJA
```

## Inference

Start with a source video and an editing instruction. First write an H3 Ref2VA prompt with DAJA’s two-stage planner, a model API, or your own agent. Then pass the source video and prompt to DAJA to generate the edited video and soundtrack.

### Prepare the source clip

DAJA generates video at H3’s native 24 FPS. If your source clip uses a different frame rate, resample it to a constant 24 FPS before inference to preserve its timing.

<details>
<summary>Convert a clip to 24 FPS with FFmpeg</summary>

```bash
ffmpeg -i source.mp4 -map 0:v:0 -map 0:a:0 -vf fps=24 \
  -c:v libx264 -crf 18 -c:a aac -b:a 192k source_24fps.mp4
```

</details>

### Prepare the edit prompt

#### Two-stage edit planning

For an `add`, `remove`, or `replace` instruction, [Qwen3-Omni-30B-A3B-Thinking](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Thinking) analyzes the source frames and soundtrack to identify what should change and what should stay. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) turns that analysis into an H3 prompt using three reference examples. Both models run sequentially on one GPU in BF16.

Download the two checkpoints once, then run the planner on your clip.

```bash
hf download Qwen/Qwen3-Omni-30B-A3B-Thinking --local-dir weights/Qwen3-Omni-30B-A3B-Thinking
hf download Qwen/Qwen3-8B --local-dir weights/Qwen3-8B
```

```bash
CUDA_VISIBLE_DEVICES=0 python -m daja.plan \
  --video source_24fps.mp4 --edit-type add \
  --instruction "Add a ringing alarm clock on the table. Preserve the rest of the scene and its sounds." \
  --output runs/plan
```

The planner saves the source analysis to `runs/plan/analysis.json` and the generated prompt to `runs/plan/h3_prompt.txt`. To use existing local checkpoints, pass their directories with `--thinker` and `--writer`.

#### Use a model API or your own agent

You can also give the source clip and instruction to a multimodal model API or your own agent. Ask it to describe the visual edit, the sound edit, and the content to preserve, following the six-section format in the [H3 writing guide](daja/planning/prompts/writing.md). The [alarm clock example](examples/alarm_clock.txt) shows a complete prompt. Save the response as a plain-text file, such as `edit_prompt.txt`.

### Generate the edited video

Pass the prompt file to `daja.infer`. The example uses the local planner’s output. For an API or agent prompt, change the argument to `--prompt edit_prompt.txt`. The default resolution is **1344 × 768**.

```bash
CUDA_VISIBLE_DEVICES=0 python -m daja.infer \
  --model weights/MiniMax-H3 --adapter weights/DAJA/daja_h3_lora.pt \
  --video source_24fps.mp4 --prompt runs/plan/h3_prompt.txt --output runs/hd
```

For a quick **576 × 320** preview, add `--resolution low` and set `--output runs/low`. Note that each run writes the edited video to `results/lora/case/pred.mp4` under its output directory.

## Data preparation

Each example pairs a source with its edited target and an H3 prompt. Group addition, removal, and replacement examples by modality. For audio-only pairs, encode the two soundtracks into an `h3_audio_only_v1` cache with zero video tokens. For audio-video pairs, encode both clips with their soundtracks into an `h3_ref2va_pair_v1` cache. The trainer reads these precomputed caches.

```text
data/
├── audio_train.jsonl       # Audio-only training pairs
├── av_train.jsonl          # Audio-video training pairs
├── av_validation.jsonl     # Held-out audio-video pairs
└── caches/
    ├── audio/remove_bark.pt
    ├── av/add_alarm.pt
    └── av/replace_bell.pt
```

Write one JSON object per pair. Use the same `id` and exact prompt text used to encode the cache. Relative `latent_cache` paths resolve from the manifest directory.

**Audio-only row**

```json
{"id":"remove_bark","latent_cache":"caches/audio/remove_bark.pt","h3_prompt":"<full H3 prompt used during encoding>"}
```

**Audio-video row**  
Both audio-video manifests also require `training_approved: true` and a nonempty `review_evidence` describing the actual review.

```json
{"id":"add_alarm","latent_cache":"caches/av/add_alarm.pt","h3_prompt":"<full H3 prompt used during encoding>","training_approved":true,"review_evidence":"<review note for this pair>"}
```

Keep all three manifests nonempty and use separate source clips for training and validation. See the [cache loader](daja/training/data.py) and [Ref2VA cache layout](daja/core/ref2va_conditioning.py) for tensor fields.

## Training

Train rank-64 Q/K/V/O audio adapters from H3 Base using target-audio flow matching. Each GPU holds a complete model and processes one example per update. The eight GPUs below train one adapter together with a global batch size of eight. Each cycle draws four audio-only batches and one audio-video batch.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m daja.train \
  --model weights/MiniMax-H3 --data data --output runs/train --steps 1000
```

## Acknowledgements

DAJA builds on [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [Diffusers](https://github.com/huggingface/diffusers). The backbone is distributed under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).

## Citation

```bibtex
@misc{hu2026daja,
  title  = {Decoupled Adaptation, Joint Alteration: Instruction-Guided Audio-Video Editing Made Simple},
  author = {Hu, Yujia and Liu, Songhua},
  year   = {2026},
  eprint = {2611.41728},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url    = {https://arxiv.org/abs/2611.41728}
}
```
