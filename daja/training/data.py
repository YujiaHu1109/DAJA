import hashlib

import torch

from daja.core.ref2va_conditioning import validate_bundle


def require_training_approval(row):
    """Read the review fields stored alongside an audio-video training pair."""
    prompt = row.get("h3_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("H3_PROMPT_REQUIRED: approved prompt text must be nonempty")
    if row.get("training_approved") is not True:
        raise ValueError(f"TRAINING_APPROVAL_REQUIRED: {row.get('id')}")
    evidence = row.get("review_evidence")
    if isinstance(evidence, str):
        valid = bool(evidence.strip())
    elif isinstance(evidence, (dict, list)):
        valid = bool(evidence)
    else:
        valid = False
    if not valid:
        raise ValueError(f"REVIEW_EVIDENCE_REQUIRED: {row.get('id')}")


def load_approved_cache(row):
    require_training_approval(row)
    prompt = row["h3_prompt"]
    bundle = torch.load(row["latent_cache"], map_location="cpu", weights_only=True)
    validate_bundle(bundle, smoke=False)
    from daja.core.temporal_validity import require_bundle_masks

    require_bundle_masks(bundle)
    if bundle["provenance"]["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
        raise ValueError("Prompt/cache mismatch")
    return bundle
