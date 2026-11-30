import json

import torch
from transformers import (
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeProcessor,
)

from . import PROMPTS
from .media import read_source


def analyze(model_dir, source, instruction):
    video, audio, duration = read_source(source)
    guide = (PROMPTS / "thinking.md").read_text(encoding="utf-8")
    messages = [{"role": "user", "content": [
        {"type": "video", "video": str(source), "fps": 2.0, "max_pixels": 262144},
        {"type": "text", "text": guide + "\n编辑指令：" + instruction},
    ]}]
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_dir, local_files_only=True)
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(
        text=text, audio=[audio], videos=[video], use_audio_in_video=True,
        padding=True, return_tensors="pt",
    ).to("cuda:0", torch.bfloat16)

    config = Qwen3OmniMoeConfig.from_pretrained(model_dir, local_files_only=True)
    config.enable_audio_output = False
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        model_dir, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    torch.manual_seed(20261105)
    with torch.inference_mode():
        output = model.thinker.generate(
            **inputs, use_audio_in_video=True, do_sample=False,
            max_new_tokens=4096, eos_token_id=processor.tokenizer.eos_token_id,
            return_dict_in_generate=False,
        )
    tokens = output[0, inputs.input_ids.shape[1]:]
    if len(tokens) == 4096 and tokens[-1].item() != processor.tokenizer.eos_token_id:
        raise ValueError("Thinking reached the token limit before completing its analysis.")
    answer = processor.tokenizer.decode(tokens, skip_special_tokens=True)
    final = answer.rsplit("</think>", 1)[-1].strip()
    if final.startswith("```") and final.endswith("```"):
        final = final.partition("\n")[2][:-3].strip()
    analysis = json.loads(final)
    fields = ("video_content", "audio_content", "video_changes", "audio_changes", "uncertainty")
    if not isinstance(analysis, dict) or not all(
        isinstance(analysis.get(key), str) and analysis[key].strip() for key in fields
    ):
        raise ValueError("Thinking returned an incomplete source analysis.")
    return analysis, duration
