"""Modal deployment for Qwen-Image-Edit Rapid AIO (GGUF).

Deploy with:  modal deploy modal_app.py
Warm up with: modal run modal_app.py::warmup

Serves (on one https://<workspace>--qwen-image-edit-rapid-web.modal.run URL):
  /            standalone private Photo Studio PWA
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
import time

import modal

PRODUCTION_APP = "qwen-image-edit-rapid"
GARMENT_POC = os.getenv("STUDIO_GARMENT_POC") == "1"
APP_NAME = "qwen-image-edit-garment-poc" if GARMENT_POC else PRODUCTION_APP
CACHE_DIR = "/cache"
GPU_TYPE = os.environ.get("MODAL_GPU") or "L40S"
GPU_CPU = float(os.environ.get("MODAL_CPU") or "4")
GPU_MEMORY = int(os.environ.get("MODAL_MEMORY_MIB") or "49152")
GPU_IDLE = 12 if GARMENT_POC else int(os.environ.get("MODAL_GPU_IDLE_SECONDS") or "30")
if not 0.125 <= GPU_CPU <= 32 or not 8192 <= GPU_MEMORY <= 262144 or not 2 <= GPU_IDLE <= 3600:
    raise ValueError("Invalid Modal resource configuration")

MAX_SEED = 2**31 - 1

hf_cache = modal.Volume.from_name(f"{PRODUCTION_APP}-hf-cache", create_if_missing=True)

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
        "torch==2.15.0",
        "torchvision==0.29.2",
        "diffusers==0.43.0",
        "transformers==5.24.1",
        "accelerate==1.16.0",
        "gguf==0.19.0",
        "safetensors==0.8.0",
        "sentencepiece",
        "pillow==13.0.0",
        "huggingface_hub==2.5.0",
    )
    .env({"HF_HOME": CACHE_DIR})
    .add_local_python_source("common")
)

studio_assets = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]", "pillow")
    .apt_install("ca-certificates", "curl")
    .add_local_file("scripts/fetch_garment_assets.sh", "/tmp/fetch_garment_assets.sh", copy=True)
    .run_commands("bash /tmp/fetch_garment_assets.sh /opt/studio-garments")
)

web_image = (
    studio_assets.env({"STUDIO_RELEASE": os.getenv("STUDIO_REVISION") or os.getenv("GITHUB_SHA", "local")})
    .add_local_dir("studio_web", remote_path="/studio_web")
    .add_local_python_source("common")
)

job_image = (
    studio_assets.apt_install("libgl1", "libglib2.0-0", "libportaudio2")
    .pip_install("mediapipe==0.10.32")
    .run_commands(
        "python -c 'from mediapipe.tasks.python import BaseOptions, vision; "
        "options = vision.ImageSegmenterOptions(base_options=BaseOptions("
        "model_asset_path=\"/opt/studio-garments/garment.tflite\")); "
        "vision.ImageSegmenter.create_from_options(options).close()'"
    )
    .add_local_python_source("common")
)

app = modal.App(APP_NAME)
records = modal.Dict.from_name(APP_NAME + "-studio-jobs-v1", create_if_missing=True)


def report(key, stage, **fields):
    if key:
        records["progress/" + key] = {"stage": stage, "updated": time.time(), **fields}



@app.cls(
    image=gpu_image,
    gpu=GPU_TYPE,
    min_containers=0,
    max_containers=1,  # bound GPU cost and model concurrency
    cpu=GPU_CPU,
    memory=GPU_MEMORY,  # host RAM, distinct from GPU VRAM
    volumes={CACHE_DIR: hf_cache},
    secrets=[model_secret],
    retries=0,
    startup_timeout=120 if GARMENT_POC else 600,
    timeout=120 if GARMENT_POC else 600,
    scaledown_window=GPU_IDLE,
)
class Model:
    pipe = None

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
    def generate(self, payload: dict, key: str = "") -> dict:
        return self._measured(payload, key)

    def _generate(self, payload: dict, key: str = "") -> dict:
        from common.imgcodec import b64_to_pil, pil_to_b64
        from common.inference import run_edit

        report(key, "preparing")
        images = [b64_to_pil(s) for s in payload["images"]]
        seed = int(payload.get("seed") or 0)
        original = images[0]
        prompt = payload["prompt"]
        garment = payload.get("garment_mask")
        target = payload.get("mask_target", "garment") if garment else "manual"
        profile = payload.get("quality_profile", "preview")
        local = bool(garment) or profile != "preview"
        hints = {}
        if local:
            from common.garment import GARMENT_GUIDANCE, garment_mask, prepare_garment
            from common.selection import selection_mask

            raster = (garment_mask(garment, kind="skin" if target in ("skin", "portrait") else "garment")
                      if garment else selection_mask(original.size, payload["selection"])[0])
            box, images[0], mask = prepare_garment(original, raster, portrait=target == "portrait")
            hints = {"quality_profile": profile, "roi_size": list(images[0].size)}
            if target == "garment":
                prompt += GARMENT_GUIDANCE
            if target == "portrait":
                prompt += (
                    "\nKeep the photographed face, expression and camera perspective. Render skin with "
                    "the same photographic texture scale as the source, fine irregular detail, subtle color "
                    "variation and light falloff that follows the contours of the face. Preserve the requested "
                    "lighting change, including its direction and natural shadows."
                )
                hints["portrait_conditioning"] = True
                hints["portrait_box"] = list(box)
        automatic = payload.get("automatic_photo_scope")
        if automatic == "scene":
            from common.photo_routing import SCENE_LIGHT_GUIDANCE

            prompt += SCENE_LIGHT_GUIDANCE
        if automatic:
            hints["automatic_photo_scope"] = automatic
        outputs = run_edit(
            self.pipe,
            images,
            prompt=prompt,
            negative_prompt=payload.get("negative_prompt") or " ",
            seed=seed,
            true_cfg_scale=float(payload.get("true_cfg_scale") or 1.0),
            num_inference_steps=int(payload.get("num_inference_steps") or 4),
            num_images=int(payload.get("num_images") or 1),
            progress=(lambda stage, **info: report(key, stage, **info)) if key else None,
        )
        report(key, "saving")
        if local:
            from common.garment import composite_garment, inspect_local_edit

            outputs = [composite_garment(original, img, box, mask, target=target,
                                         preserve_texture=profile == "precision")
                       for img in outputs]
            hints["reviews"] = [inspect_local_edit(original, img, box, mask) for img in outputs]
            if automatic == "portrait":
                from common.photo_routing import portrait_in_standard_frame

                outputs = [portrait_in_standard_frame(original, img, raster) for img in outputs]
        elif payload.get("selection"):
            from common.selection import apply_selection
            outputs = [apply_selection(images[0], img, payload["selection"]) for img in outputs]
        return {"images": [pil_to_b64(img) for img in outputs], "sizes": [list(img.size) for img in outputs],
                "seed": seed, "edit_metrics": hints}

    @modal.method()
    def benchmark(self, payload: dict) -> dict:
        """Private diagnostic method; no public HTTP route."""
        return self._measured(payload)

    def _measured(self, payload, key=""):
        import resource
        import torch
        import importlib.metadata
        cold = self.pipe is None
        if cold:
            report(key, "loading")
            self.load()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        result = self._generate(payload, key)
        torch.cuda.synchronize()
        from common.inference import DEFAULT_MODEL_URL, _parse_hf_url
        properties = torch.cuda.get_device_properties(0)
        result["metrics"] = {
            "gpu": properties.name,
            "vram_gib": properties.total_memory / 2**30,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "elapsed_seconds": time.monotonic() - start,
            "load_seconds": self.load_seconds if cold else 0.0,
            "cold": cold,
            "cpu_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            "packages": {name: importlib.metadata.version(name) for name in
                         ("diffusers", "transformers", "accelerate", "torchvision", "safetensors", "pillow", "gguf", "huggingface-hub")},
            "model": _parse_hf_url(os.getenv("MODEL_URL") or os.getenv("GGUF_URL") or DEFAULT_MODEL_URL)[2],
            "base": os.getenv("BASE_REPO") or "Qwen/Qwen-Image-Edit-2511",
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "scheduler": type(self.pipe.scheduler).__name__,
            "sizes": result.pop("sizes"),
            **result.pop("edit_metrics"),
        }
        return result


def _validated(payload: dict) -> dict:
    from common.validation import validate_payload
    return validate_payload(payload)


@app.function(image=job_image, max_containers=1, min_containers=0, retries=0,
              cpu=0.5, memory=1024, timeout=1500)
def process_job(payload: dict, key: str):
    # Cancel and start race on a single durable atomic insert, before GPU allocation.
    if not records.put("decision/" + key, "run", skip_if_exists=True):
        # Includes platform re-delivery. Spending again would violate idempotency.
        return {}
    records["call/" + key] = modal.current_function_call_id()
    start = time.monotonic()
    try:
        if payload.get("mask_target") == "portrait":
            from common.garment import garment_mask
            from common.imgcodec import b64_to_pil, pil_to_b64
            from common.skin_match import limit_portrait_selection, visible_skin

            report(key, "preparing")
            original = b64_to_pil(payload["images"][0])
            requested = garment_mask(payload["garment_mask"], kind="skin")
            try:
                selected = limit_portrait_selection(requested, visible_skin(original, face_only=True))
            except ValueError as exc:
                report(key, "failed", error=str(exc))
                return {}
            payload = {**payload, "garment_mask": pil_to_b64(selected)}
        else:
            from common.photo_routing import automatic_scope, configure_automatic_photo

            scope = automatic_scope(payload)
            if scope:
                report(key, "preparing")
                try:
                    payload = configure_automatic_photo(payload, scope)
                except Exception:
                    import logging

                    logging.exception("Automatic photo preparation unavailable")
        report(key, "allocating")
        result = Model().generate.remote(payload, key)
        refine_photo_skin(payload, result)
    except Exception as exc:
        import logging
        logging.exception("Studio inference failed for %s", key)
        message = ("אין די זיכרון בכרטיס הגרפי." if "memory" in str(exc).lower()
                   else "העיבוד בשרת נכשל.")
        report(key, "failed", error=message)
        raise
    report(key, "done", count=len(result["images"]), seconds=round(time.monotonic() - start, 2), metrics=result["metrics"])
    return result


def refine_photo_skin(payload, result):
    import logging

    try:
        from common.skin_match import refine_result_skin

        refine_result_skin(payload, result)
    except Exception:
        # Keep a valid model render deliverable if the optional CPU runtime fails.
        logging.exception("Photographic skin refinement could not be completed")


@app.function(image=web_image, min_containers=0, max_containers=1, cpu=0.5,
              memory=1536, secrets=[web_secret], timeout=1800, scaledown_window=15)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    from common.budget import read_snapshot
    from common.studio_api import build_api
    from common.studio_jobs import StudioJobs

    jobs = StudioJobs(records, lambda payload, key: process_job.spawn(payload, key).object_id,
                      lambda call_id: modal.FunctionCall.from_id(call_id).get(timeout=0))
    # SHA-256 verifier of the owner’s random device-link token.
    device_digest = "137f8bee9cf5a1129688a30527a733c37bb455277672eaaeb489e2e20fe07b25"
    return build_api(jobs, os.environ.get("MODAL_AUTH_TOKEN", "").strip(), "/studio_web",
                     release=os.getenv("STUDIO_RELEASE"),
                     device_digest=device_digest,
                     read_budget=lambda: read_snapshot(records),
                     garment_assets="/opt/studio-garments")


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


@app.local_entrypoint()
def acceptance():
    """One real photo through the release HTTP surface. No automatic resubmission on failure."""
    from scripts.acceptance import run
    run(web.get_web_url(), os.environ["MODAL_AUTH_TOKEN"], os.environ["STUDIO_REVISION"])


@app.local_entrypoint()
def verify_studio_browser():
    """Play the exact mobile editing flow once against an ephemeral release."""
    from scripts.release_browser import run
    run(web.get_web_url(), os.environ["MODAL_AUTH_TOKEN"], os.environ["STUDIO_REVISION"])

if GARMENT_POC:
    @app.local_entrypoint()
    def verify_garment():
        from scripts.garment_poc import run

        run(web.get_web_url(), os.environ["MODAL_AUTH_TOKEN"], os.environ["STUDIO_REVISION"])
