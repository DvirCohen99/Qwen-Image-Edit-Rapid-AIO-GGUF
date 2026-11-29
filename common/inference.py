"""GPU inference for Qwen-Image-Edit Rapid AIO.

Default model: Phr00t/Qwen-Image-Edit-Rapid-AIO — an FP8 all-in-one
checkpoint (transformer with Lightning/Rapid merges baked in, so 4 steps and
CFG 1.0 are enough). Only the transformer is taken from the AIO file; the
text encoder, VAE and processor come from the base Qwen/Qwen-Image-Edit-2511
repository. FP8 weights are kept in FP8 storage with bfloat16 compute via
diffusers layerwise casting.

GGUF checkpoints (e.g. Phil2Sat/Qwen-Image-Edit-Rapid-AIO-GGUF) are also
supported: point MODEL_URL at a .gguf file.

Configuration via environment variables:
  MODEL_URL  - Hugging Face blob URL of the checkpoint (.safetensors or .gguf)
  GGUF_URL   - legacy alias for MODEL_URL
  BASE_REPO  - base pipeline repo (default Qwen/Qwen-Image-Edit-2511)
  LOW_VRAM   - set to any value to enable model CPU offload
"""

import os
import re
import gc
import logging
import time

log = logging.getLogger(__name__)

DEFAULT_MODEL_URL = (
    "https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO"
    "/blob/main/v23/Qwen-Rapid-AIO-NSFW-v23.safetensors"
)
DEFAULT_BASE_REPO = "Qwen/Qwen-Image-Edit-2511"

BASE_REVISION = "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"
AIO_REVISION = "691024f438640508f8aa86414863fc15edfb8a84"

MAX_IMAGES_IN = 3
MAX_IMAGES_OUT = 4
MAX_STEPS = 28


_AIO_PREFIX = "model.diffusion_model."


def _parse_hf_url(url: str):
    """Split an hf.co blob/resolve URL into (repo_id, revision, filename)."""
    m = re.match(
        r"https?://huggingface\.co/([^/]+/[^/]+)/(?:blob|resolve)/([^/]+)/(.+?)(?:\?.*)?$",
        url,
    )
    if not m:
        raise ValueError(f"not a huggingface.co file URL: {url}")
    return m.group(1), m.group(2), m.group(3)


def _load_transformer(model_url: str, base_repo: str):
    import torch
    from diffusers import QwenImageTransformer2DModel

    if _parse_hf_url(model_url)[2].lower().endswith(".gguf"):
        from diffusers import GGUFQuantizationConfig

        return QwenImageTransformer2DModel.from_single_file(
            model_url,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            config=base_repo,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
        )

    # FP8 all-in-one safetensors (ComfyUI checkpoint layout). The transformer
    # keys are diffusers-style names under a "model.diffusion_model." prefix,
    # so load them directly: strip the prefix, skip marker keys, and assign
    # keeping the checkpoint's FP8 storage dtype. diffusers' from_single_file
    # mis-detects this multi-component file and leaves meta tensors behind.
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    repo_id, revision, filename = _parse_hf_url(model_url)
    if repo_id == "Phr00t/Qwen-Image-Edit-Rapid-AIO" and revision == "main" and filename == _parse_hf_url(DEFAULT_MODEL_URL)[2]:
        revision = AIO_REVISION
    path = hf_hub_download(repo_id, filename, revision=revision)

    config = QwenImageTransformer2DModel.load_config(base_repo, subfolder="transformer",
                                                     revision=BASE_REVISION if base_repo == DEFAULT_BASE_REPO else None)
    with init_empty_weights(include_buffers=False):
        transformer = QwenImageTransformer2DModel.from_config(config)

    state = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith(_AIO_PREFIX):
                continue
            name = key[len(_AIO_PREFIX):]
            if name.startswith("__"):  # marker keys like __index_timestep_zero__
                continue
            state[name] = f.get_tensor(key)

    missing, unexpected = transformer.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if not k.endswith("_extra_state")]
    if missing:
        raise RuntimeError(
            f"AIO checkpoint is missing {len(missing)} transformer keys, "
            f"e.g. {missing[:3]}"
        )
    if unexpected:
        print(f"[inference] ignoring {len(unexpected)} unexpected keys: {unexpected[:3]}")

    # Layerwise-casting hooks only attach to Linear/Conv layers, and both the
    # default skip patterns and the model class's own
    # _skip_layerwise_casting_patterns exclude further modules (anything named
    # *norm*, pos_embed, ...). All of those compute directly on their stored
    # weights, which the AIO keeps in FP8 — upcast exactly that set to bf16
    # (it is tiny), leaving the bulk of the model in FP8 behind cast hooks.
    import torch.nn as nn

    try:
        from diffusers.hooks.layerwise_casting import DEFAULT_SKIP_MODULES_PATTERN

        skip_patterns = list(DEFAULT_SKIP_MODULES_PATTERN)
    except ImportError:
        skip_patterns = ["pos_embed", "patch_embed", "norm"]
    skip_patterns += list(getattr(transformer, "_skip_layerwise_casting_patterns", None) or [])

    hooked_types = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    for name, module in transformer.named_modules():
        skipped = any(re.search(p, name) for p in skip_patterns)
        if not skipped and isinstance(module, hooked_types):
            continue
        for param in module.parameters(recurse=False):
            if param.dtype == torch.float8_e4m3fn:
                param.data = param.data.to(torch.bfloat16)

    transformer.enable_layerwise_casting(
        storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16
    )
    return transformer


def load_pipeline(device: str = "cuda"):
    import torch
    from diffusers import QwenImageEditPlusPipeline

    model_url = (
        os.environ.get("MODEL_URL")
        or os.environ.get("GGUF_URL")
        or DEFAULT_MODEL_URL
    )
    base_repo = os.environ.get("BASE_REPO") or DEFAULT_BASE_REPO

    transformer = _load_transformer(model_url, base_repo)
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        base_repo, transformer=transformer, torch_dtype=torch.bfloat16,
        revision=BASE_REVISION if base_repo == DEFAULT_BASE_REPO else None
    )
    if os.environ.get("LOW_VRAM", "").strip().lower() in {"1", "true", "yes", "on"}:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=None)
    return pipe


def run_edit(
    pipe,
    images,
    prompt: str,
    negative_prompt: str = " ",
    seed: int = 0,
    true_cfg_scale: float = 1.0,
    num_inference_steps: int = 4,
    num_images: int = 1,
    progress=None,
    latent_grid=16,
    pipeline_options=None,
):
    import torch

    from common.imgcodec import normalize_input, output_size

    images = [normalize_input(img) for img in images[:MAX_IMAGES_IN]]
    num_inference_steps = max(1, min(int(num_inference_steps), MAX_STEPS))
    num_images = max(1, min(int(num_images), MAX_IMAGES_OUT))

    # One output per forward pass bounds peak VRAM. Keep the requested
    # settings and seed; never silently reduce resolution or step count.
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    outputs = []
    started = time.monotonic()
    try:
        with torch.inference_mode():
            width, height = output_size(images[0].size, grid=latent_grid)
            for index in range(num_images):
                def step_end(pipeline, step, timestep, tensors):
                    complete = index * num_inference_steps + step + 1
                    if progress:
                        progress("decoding" if step + 1 == num_inference_steps else "editing",
                                 completed=complete, total=num_images * num_inference_steps)
                    return tensors
                if progress:
                    progress("editing", completed=index * num_inference_steps,
                             total=num_images * num_inference_steps)
                result = pipe(
                    image=images,
                    prompt=prompt,
                    negative_prompt=(negative_prompt or " ") if true_cfg_scale > 1 else None,
                    width=width, height=height,
                    callback_on_step_end=step_end if progress else None,
                    num_inference_steps=num_inference_steps,
                    true_cfg_scale=float(true_cfg_scale),
                    num_images_per_prompt=1,
                    generator=generator,
                    **(pipeline_options or {}),
                )
                outputs.extend(result.images)
    except torch.cuda.OutOfMemoryError:
        log.warning("CUDA OOM: steps=%d outputs=%d", num_inference_steps, num_images)
    else:
        log.info("Edit complete: %.2fs, steps=%d, outputs=%d, sizes=%s",
                 time.monotonic() - started, num_inference_steps, len(outputs),
                 [img.size for img in outputs])
        return outputs

    # Leave the exception scope before clearing memory so traceback references
    # do not keep GPU allocations alive. Do not retry on a possibly dirty pipe.
    outputs.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raise RuntimeError("GPU memory exhausted; retry with one output image.")
