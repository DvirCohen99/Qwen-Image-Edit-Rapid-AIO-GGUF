"""Modal deployment for Qwen-Image-Edit Rapid AIO (GGUF).

Deploy with:  modal deploy modal_app.py
Warm up with: modal run modal_app.py::warmup

Serves (on one https://<workspace>--qwen-image-edit-rapid-web.modal.run URL):
  /            Gradio web UI
  /v1/edit     JSON API: {prompt, images: [b64 png/jpeg, ...], seed?,
                          negative_prompt?, true_cfg_scale?,
                          num_inference_steps?, num_images?}
               -> {images: [b64 png, ...], seed}
  /health      liveness check

Deploy-time environment variables (all optional, baked in at deploy):
  MODAL_GPU        GPU type for inference (default L40S)
  MODEL_URL        which checkpoint to serve (.safetensors AIO or .gguf;
                   default Phr00t Rapid AIO v23)
  BASE_REPO        base diffusers repo (default Qwen/Qwen-Image-Edit-2511)
  LOW_VRAM         enable CPU offload (for smaller GPUs)
  HF_TOKEN         Hugging Face token for downloads (not usually needed)
  MODAL_AUTH_TOKEN if set, /v1/edit requires "Authorization: Bearer <token>"
                   and the web UI requires login (user: "user", password: token)
"""

import os
import hmac

import modal

APP_NAME = "qwen-image-edit-rapid"
CACHE_DIR = "/cache"
GPU_TYPE = os.environ.get("MODAL_GPU") or "L40S"
GPU_CPU = float(os.environ.get("MODAL_CPU") or "4")
GPU_MEMORY = int(os.environ.get("MODAL_MEMORY_MIB") or "49152")
GPU_IDLE = int(os.environ.get("MODAL_GPU_IDLE_SECONDS") or "60")
if not 0.125 <= GPU_CPU <= 32 or not 8192 <= GPU_MEMORY <= 262144 or not 2 <= GPU_IDLE <= 3600:
    raise ValueError("Invalid Modal resource configuration")

MAX_SEED = 2**31 - 1

hf_cache = modal.Volume.from_name(f"{APP_NAME}-hf-cache", create_if_missing=True)

# Deploy-time configuration forwarded into the containers.
model_env = {
    k: v
    for k in ("MODEL_URL", "GGUF_URL", "BASE_REPO", "LOW_VRAM", "HF_TOKEN")
    if (v := os.environ.get(k))
}
model_secret = modal.Secret.from_dict(model_env)
web_secret = modal.Secret.from_dict(
    {"MODAL_AUTH_TOKEN": os.environ.get("MODAL_AUTH_TOKEN", "")}
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "torchvision",
        "diffusers>=0.36.0",
        "transformers>=4.55.0",
        "accelerate>=1.2.0",
        "gguf>=0.13.0",
        "safetensors>=0.4.5",
        "sentencepiece",
        "pillow",
        "huggingface_hub",
    )
    .env({"HF_HOME": CACHE_DIR})
    .add_local_python_source("common")
)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("gradio==5.50.0", "fastapi[standard]", "pillow")
    .add_local_python_source("common")
)

app = modal.App(APP_NAME)


@app.cls(
    image=gpu_image,
    gpu=GPU_TYPE,
    min_containers=0,
    max_containers=1,  # bound GPU cost and model concurrency
    cpu=GPU_CPU,
    memory=GPU_MEMORY,  # host RAM, distinct from GPU VRAM
    volumes={CACHE_DIR: hf_cache},
    secrets=[model_secret],
    startup_timeout=3600,
    timeout=600,
    scaledown_window=GPU_IDLE,
)
class Model:
    @modal.enter()
    def load(self):
        from common.inference import load_pipeline

        import logging
        import time
        import torch

        start = time.monotonic()
        self.pipe = load_pipeline()
        self.load_seconds = time.monotonic() - start
        info = torch.cuda.get_device_properties(0)
        logging.getLogger(__name__).info(
            "Model ready: GPU=%s, VRAM=%.2f GiB, load=%.2fs",
            info.name, info.total_memory / 2**30, self.load_seconds,
        )
        hf_cache.commit()  # persist freshly downloaded weights right away

    @modal.method()
    def generate(self, payload: dict) -> dict:
        return self._generate(payload)

    def _generate(self, payload: dict) -> dict:
        from common.imgcodec import b64_to_pil, pil_to_b64
        from common.inference import run_edit

        images = [b64_to_pil(s) for s in payload["images"]]
        seed = int(payload.get("seed") or 0)
        outputs = run_edit(
            self.pipe,
            images,
            prompt=payload["prompt"],
            negative_prompt=payload.get("negative_prompt") or " ",
            seed=seed,
            true_cfg_scale=float(payload.get("true_cfg_scale") or 1.0),
            num_inference_steps=int(payload.get("num_inference_steps") or 4),
            num_images=int(payload.get("num_images") or 1),
        )
        return {"images": [pil_to_b64(img) for img in outputs], "seed": seed}

    @modal.method()
    def benchmark(self, payload: dict) -> dict:
        """Private diagnostic method; no public HTTP route."""
        import time
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        result = self._generate(payload)
        torch.cuda.synchronize()
        properties = torch.cuda.get_device_properties(0)
        result["metrics"] = {
            "gpu": properties.name,
            "vram_gib": properties.total_memory / 2**30,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "elapsed_seconds": time.monotonic() - start,
            "load_seconds": self.load_seconds,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        }
        return result


def _validated(payload: dict) -> dict:
    from common.validation import validate_payload
    return validate_payload(payload)


@app.function(
    image=web_image,
    min_containers=0,
    max_containers=1,  # UI job cache is process-local
    cpu=0.5,
    memory=1024,
    secrets=[web_secret],
    timeout=1800,
    scaledown_window=60,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    import fastapi
    from gradio.routes import mount_gradio_app

    from common.imgcodec import b64_to_pil, pil_to_b64
    from common.ui import build_ui

    auth_token = os.environ.get("MODAL_AUTH_TOKEN", "").strip()
    if not auth_token:
        raise RuntimeError("Set MODAL_AUTH_TOKEN before deploying to protect your compute quota.")
    api = fastapi.FastAPI(title="Qwen Image Edit Rapid AIO GGUF")

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.post("/v1/edit")
    def edit(payload: dict, request: fastapi.Request):
        if auth_token:
            if not hmac.compare_digest(request.headers.get("authorization", "").encode(), f"Bearer {auth_token}".encode()):
                raise fastapi.HTTPException(status_code=401, detail="invalid token")
        try:
            payload = _validated(payload)
        except (ValueError, TypeError, OverflowError) as e:
            raise fastapi.HTTPException(status_code=422, detail=str(e))
        try:
            return Model().generate.remote(payload)
        except Exception:
            import logging
            logging.exception("Remote inference failed")
            raise fastapi.HTTPException(status_code=503, detail="Inference unavailable; retry later")

    def edit_fn(images, prompt, negative_prompt, seed, true_cfg_scale, num_inference_steps, num_images):
        payload = {
            "images": [pil_to_b64(img) for img in images],
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "true_cfg_scale": true_cfg_scale,
            "num_inference_steps": num_inference_steps,
            "num_images": num_images,
        }
        result = Model().generate.remote(_validated(payload))
        return [b64_to_pil(s, output=True) for s in result["images"]]

    demo = build_ui(edit_fn, subtitle="_Running on [Modal](https://modal.com)._")
    gradio_auth = ("user", auth_token) if auth_token else None
    return mount_gradio_app(api, demo, path="/", auth=gradio_auth)


@app.local_entrypoint()
def warmup():
    """Trigger model download + one tiny generation so real users get warm starts."""
    import base64
    import io

    from PIL import Image

    img = Image.new("RGB", (512, 512), (120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    result = Model().generate.remote(
        {
            "images": [b64],
            "prompt": "add a small red circle in the center",
            "seed": 0,
            "num_inference_steps": 1,
            "num_images": 1,
        }
    )
    print(f"warmup OK — got {len(result['images'])} image(s) back")


@app.local_entrypoint()
def benchmark(image_path: str, prompt: str = "Change the lighting to soft natural daylight", steps: int = 4, seed: int = 42, output_dir: str = "benchmark-results"):
    """Run a controlled, private GPU benchmark with a user-provided test image."""
    import json
    from pathlib import Path
    from PIL import Image
    from common.imgcodec import normalize_input, pil_to_b64, b64_to_pil

    with Image.open(image_path) as img:
        image = pil_to_b64(normalize_input(img))
    payload = _validated({"images": [image], "prompt": prompt, "seed": seed,
                          "num_inference_steps": steps, "num_images": 1})
    result = Model().benchmark.remote(payload)
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{GPU_TYPE.replace(':', '-')}-{steps}steps-{seed}"
    for i, encoded in enumerate(result["images"]):
        b64_to_pil(encoded, output=True).save(folder / f"{stem}-{i}.png")
    metrics = result["metrics"]
    metrics.update({"steps": steps, "seed": seed, "gpu_config": GPU_TYPE,
                    "cpu": GPU_CPU, "host_memory_mib": GPU_MEMORY})
    (folder / f"{stem}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
