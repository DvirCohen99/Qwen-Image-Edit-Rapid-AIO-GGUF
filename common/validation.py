"""Validate all public inference inputs before spending GPU time."""
import math
import random
from common.selection import polygons, selection_mask
from common.garment import garment_mask
from common.imgcodec import b64_to_pil, pil_to_b64, output_size

MAX_SEED = 2**31 - 1

def _number(value, name, minimum, maximum, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value) if integer else float(value)

def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    prompt = payload.get("prompt")
    negative = payload.get("negative_prompt", " ")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("prompt must be 1–4000 characters")
    if not isinstance(negative, str) or len(negative) > 4000:
        raise ValueError("negative_prompt must be a string of at most 4000 characters")
    images = payload.get("images")
    if not isinstance(images, list) or not 1 <= len(images) <= 3:
        raise ValueError("Provide 1–3 input images")
    # Validate and normalize inputs before GPU allocation.
    normalized = []
    primary_size = None
    for encoded in images:
        img = b64_to_pil(encoded)
        output_size(img.size)
        if primary_size is None:
            primary_size = img.size
        normalized.append(pil_to_b64(img))
    images = normalized
    seed = payload.get("seed")
    if seed is None:
        seed = random.randint(0, MAX_SEED)
    shapes = polygons(payload.get("selection"))
    garment = payload.get("garment_mask")
    target = payload.get("mask_target", "garment")
    if target not in ("garment", "background", "skin", "portrait"):
        raise ValueError("Invalid smart selection target")
    skin_target = target in ("skin", "portrait")
    if "mask_target" in payload and garment is None:
        raise ValueError("A smart selection requires a mask")
    if garment is not None:
        if shapes:
            raise ValueError("Use one selection mode")
        garment_mask(garment, kind="skin" if skin_target else "garment")
    default_profile = "precision" if skin_target else ("realism" if garment else "preview")
    profile = payload.get("quality_profile", default_profile)
    if profile not in ("preview", "realism", "precision"):
        raise ValueError("Invalid quality profile")
    if skin_target and profile != "precision":
        raise ValueError("Skin selection requires precision")
    if profile != "preview" and not garment:
        if not shapes or not selection_mask(primary_size, shapes)[0].getbbox():
            raise ValueError("Select a region for the chosen quality profile")
    skin = payload.get("skin_mask")
    if skin is not None:
        if profile != "precision" or garment is not None:
            raise ValueError("Skin detail requires a manual precision edit")
        garment_mask(skin, kind="skin")
    return {
        "prompt": prompt.strip(), "images": images, "selection": shapes,
        **({"skin_mask": skin} if skin is not None else {}),
        "quality_profile": profile,
        **({"garment_mask": garment, "mask_target": target} if garment is not None else {}),
        "negative_prompt": negative.strip() or " ",
        "seed": _number(seed, "seed", 0, MAX_SEED, True),
        "true_cfg_scale": _number(payload.get("true_cfg_scale", 1.0), "true_cfg_scale", 1, 10),
        "num_inference_steps": _number(payload.get("num_inference_steps", 4), "num_inference_steps", 1, 28, True),
        "num_images": _number(payload.get("num_images", 1), "num_images", 1, 4, True),
    }
