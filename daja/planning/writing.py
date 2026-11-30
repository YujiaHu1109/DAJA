import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from daja.core import H3_PROMPT_SECTIONS

from . import PROMPTS


def write_prompt(model_dir, instruction, edit_type, analysis, duration):
    guide = (PROMPTS / "writing.md").read_text(encoding="utf-8")
    examples = json.loads((PROMPTS / "demonstrations.json").read_text(encoding="utf-8"))
    case = {
        "instruction": instruction,
        "edit_type": edit_type,
        "reference_metadata": {
            "video_label": "<Video 1>",
            "audio_label": "<Audio 1>",
            "source_audio_enabled": True,
            "target_duration_seconds": duration,
        },
        "analysis": analysis,
    }
    messages = [
        {"role": "system", "content": guide},
        *examples,
        {"role": "user", "content": json.dumps(case, ensure_ascii=False, indent=2)},
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    torch.manual_seed(20261109)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=3072, do_sample=False, use_cache=True)
    tokens = output[0, inputs.input_ids.shape[1]:]
    if len(tokens) == 3072 and tokens[-1].item() != tokenizer.eos_token_id:
        raise ValueError("Writing reached the token limit before completing the prompt.")
    answer = tokenizer.decode(tokens, skip_special_tokens=True)
    answer = answer.rsplit("</think>", 1)[-1].strip().removesuffix("```").rstrip()
    pattern = r"^(" + "|".join(H3_PROMPT_SECTIONS) + r"):[ \t]*"
    headings = list(re.finditer(pattern, answer, re.MULTILINE))
    if tuple(h[1] for h in headings) != H3_PROMPT_SECTIONS:
        raise ValueError("Writing returned an incomplete or out-of-order H3 prompt.")
    for heading, end in zip(headings, [h.start() for h in headings[1:]] + [len(answer)]):
        if not answer[heading.end():end].strip():
            raise ValueError(f"Writing returned an empty {heading[1]} section.")
    return answer[headings[0].start():].strip()
