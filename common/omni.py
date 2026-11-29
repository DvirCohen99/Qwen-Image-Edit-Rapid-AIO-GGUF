"""The BF16 ChatR Omni + Turbo engine, for isolated research evaluation."""
from pathlib import Path
import json
import os

BASE_REPO = "Qwen/Qwen-Image-2.1"
BASE_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"
OMNI_REPO = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"
OMNI_FOLDER = "qwen-image-2.1-step90000-BF16"
TURBO_REPO = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1"
TURBO_FILE = "chatrlabs-omni-turbo-8step-fp32.safetensors"
STEPS = 8
CFG = 1.0
LATENT_GRID = 32


def _cache_manifest():
    return Path(os.environ["HF_HOME"]) / "chatr-omni-bf16-turbo-v1.json"


def cache_models():
    """Populate the cache on CPU. The GPU loader only opens local files."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    omni_revision = api.model_info(OMNI_REPO).sha
    turbo_revision = api.model_info(TURBO_REPO).sha
    base = snapshot_download(
        BASE_REPO, revision=BASE_REVISION,
        allow_patterns=["model_index.json", "scheduler/*", "processor/*",
                        "text_encoder/*", "tokenizer/*", "vae/*"],
        max_workers=4,
    )
    omni = snapshot_download(
        OMNI_REPO, revision=omni_revision,
        allow_patterns=[f"{OMNI_FOLDER}/*"], max_workers=4,
    )
    turbo = hf_hub_download(TURBO_REPO, TURBO_FILE, revision=turbo_revision)
    transformer = Path(omni) / OMNI_FOLDER
    if not transformer.joinpath("config.json").is_file() or not list(transformer.glob("*.safetensors")):
        raise RuntimeError("Incomplete ChatR BF16 transformer")
    manifest = _cache_manifest()
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "base": base, "transformer": str(transformer), "turbo": turbo,
        "omni_revision": omni_revision, "turbo_revision": turbo_revision,
    }))
    temporary.replace(manifest)
    return {"base_revision": BASE_REVISION, "omni_revision": omni_revision,
            "turbo_revision": turbo_revision}


def load_pipeline():
    import torch
    from diffusers import (
        FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline,
        QwenImage21Transformer2DModel,
    )

    assets = json.loads(_cache_manifest().read_text())
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        assets["transformer"], torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe = QwenImage21Pipeline.from_pretrained(
        assets["base"], transformer=transformer, torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    adapter = Path(assets["turbo"])
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name, adapter_name="turbo")
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift_terminal=None)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe
