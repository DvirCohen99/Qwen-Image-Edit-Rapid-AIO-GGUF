# Qwen Image Edit — Rapid AIO Web UI

A private, Hebrew-first mobile photo studio
for [Phr00t/Qwen-Image-Edit-Rapid-AIO](https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO)
— a Lightning-merged FP8 build of Qwen-Image-Edit-2511 that edits images in
**~4 inference steps** with CFG 1.0. Default checkpoint: **v23 NSFW**.

Only the transformer is taken from the AIO checkpoint (loaded with
`safetensors.safe_open plus strict missing-key checks`, FP8 storage with bf16 compute
via layerwise casting); the text encoder / VAE / processor come from the base
`Qwen/Qwen-Image-Edit-2511` repo. No ComfyUI needed. GGUF checkpoints (e.g.
[Phil2Sat/Qwen-Image-Edit-Rapid-AIO-GGUF](https://huggingface.co/Phil2Sat/Qwen-Image-Edit-Rapid-AIO-GGUF))
are also supported via `MODEL_URL`.

## Architecture — two independent deployments

- **Modal** (complete: UI + inference): a GPU backend (default: one L40S,
  scales to zero when idle) serving the standalone RTL PWA **and** a JSON API at
  `https://<workspace>--qwen-image-edit-rapid-web.modal.run`.
- **Hugging Face Space** (complete: UI + inference): the existing Gradio app
  running the model directly on the Space via **ZeroGPU** (requires PRO).
  The Space can instead be deployed as a thin client for the Modal backend
  (`SPACE_MODE=remote`).
- **GitHub Actions** deploys both — everything can be done from a phone
  browser. There is also `scripts/deploy_via_hf.py` for environments where
  the Modal CLI cannot connect (it sets up a private "deployer" Space that
  runs `modal deploy` from Hugging Face infrastructure).

## Deploy (works entirely from a phone)

### 1. Get tokens

- **Modal**: sign up at [modal.com](https://modal.com), then go to
  **Settings → API Tokens → New Token**. Copy the token ID (`ak-…`) and secret
  (`as-…`).
- **Hugging Face**: [Settings → Access Tokens](https://huggingface.co/settings/tokens)
  → create a token with **Write** access.

### 2. Add them to this GitHub repo

**Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Value |
|---|---|
| `MODAL_TOKEN_ID` | `ak-…` |
| `MODAL_TOKEN_SECRET` | `as-…` |
| `HF_TOKEN` | your write token |
| `MODAL_AUTH_TOKEN` | **required for Modal**: a strong private password — protects the backend API & Modal UI |

The Modal studio signs a 24-hour, HttpOnly, Secure, same-site session cookie after password login. The deployed JavaScript bundle contains no credential. API clients may continue using the Bearer header. The optional remote Gradio Space also requires login.

### Deploy and verify

A push to main deploys the studio to Modal. A manual workflow dispatch can additionally deploy the legacy Space. The Modal deployment step checks that the live health endpoint reports the deployed commit and that anonymous access is denied. Opening the page or reading health does not allocate a GPU.

The first request loads the weights from the persistent HF cache or downloads them if missing. The GPU has a five-second configured idle window by default. Actual shutdown time and startup are billable. Automatic warmup is disabled.

### Optional repository *variables*

**Settings → Secrets and variables → Actions → Variables**:

| Variable | Default | Purpose |
|---|---|---|
| `HF_SPACE_ID` | `<you>/qwen-image-edit-rapid` | Space name |
| `SPACE_MODE` | `local` | `local` = ZeroGPU inference on the Space; `remote` = thin client for Modal |
| `MODAL_GPU` | `L40S` | e.g. `A100-80GB`, `L4` (with `LOW_VRAM=1`) |
| `MODEL_URL` | Phr00t AIO `v23 NSFW` | HF blob URL of another checkpoint (.safetensors AIO or .gguf) |
| `BASE_REPO` | `Qwen/Qwen-Image-Edit-2511` | base pipeline repo |
| `LOW_VRAM` | *(unset)* | set to `1` to enable CPU offload on smaller GPUs (Modal) |
| `MODAL_ENDPOINT_URL` | *(unset)* | backend URL for `SPACE_MODE=remote` |

## API

```bash
curl -X POST "https://<workspace>--qwen-image-edit-rapid-web.modal.run/v1/edit" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $MODAL_AUTH_TOKEN" \
  -d '{
        "prompt": "make the sky a dramatic sunset",
        "images": ["<base64-encoded png or jpeg>"],
        "num_inference_steps": 4,
        "true_cfg_scale": 1.0
      }'
```

Response: `{"images": ["<base64 png>", …], "seed": 123}`. Up to 3 input images
and 4 outputs per request. Omit `seed` for a random one.

## Run locally (GPU with ~40 GB VRAM, or less with `LOW_VRAM=1`)

```bash
pip install -r requirements.txt
python app.py            # local inference
# or use a remote backend:
# Set MODAL_AUTH_TOKEN in the environment first.
MODAL_ENDPOINT_URL=https://…modal.run python app.py
```

## Inference and architecture decisions

| Choice | Reason and tradeoff |
| --- | --- |
| Standalone PWA on the existing Modal CPU service | Supports direct gallery/camera selection, upload bytes, durable request IDs, IndexedDB history and native share. No separate frontend host. The existing Gradio UI is retained for local/Space deployments. |
| One L40S, FP8 transformer storage, BF16 computation | Preserves the integrated Rapid weights. The Qwen base supplies the VAE, processor, and text encoder. GGUF and CPU offloading remain explicit alternatives. Quantization changes precision and offload adds transfers. Neither has proven lower cost per successful image on this release. |
| Four steps, true CFG 1, one output | Author's starting point. Negative guidance is active only above CFG 1. The current Diffusers scheduler differs from the author's ComfyUI Euler ancestral/beta recommendation. No unsupported equivalence or optimality claim. |
| Built-in attention, cached weights, zero minimum containers | Avoids extra kernels, snapshots, automatic retries, warmups and substitute hardware. The diagnostic records actual GPU/package versions, host RSS and CUDA allocated/reserved memory. CUDA counters cover PyTorch allocations, rather than total device utilization. |
| Server-owned job, device-owned history | Browser tabs do not own inference. The stable key and separate start/cancel claim prevent duplicate dispatch and permit cancellation before the GPU is requested. Active inference cannot be cancelled from the studio. |

The API accepts up to three JPEG/PNG/WebP images, 25 MP per image, 24 MiB of base64 text per image, input aspect up to 8:1. It honors EXIF, converts tagged color to sRGB and drops metadata before sending normalized PNGs to the GPU. Inputs above a 2048-pixel long edge are downscaled. Output is approximately one megapixel on the primary image's aspect-ratio grid. The mobile UI shows original, prepared and planned output dimensions. Unsupported files fail before GPU allocation. Browser history holds the original file; clear individual edits on a shared device.

Optional polygon selections keep the source raster outside the marked region after resizing to the output grid. They do not require an extra model invocation.

The authenticated jobs endpoint accepts an immutable 32-lowercase-hex request ID. POST again with identical input reattaches, while changed input receives HTTP 409. The CPU coordinator stores progress separately from the job claim. A request with ambiguous dispatch is never resubmitted automatically. After 30 minutes without a progress event it is marked stalled. Four active requests are admitted per active gateway. Modal stores spawned-call results for up to seven days; the application also enforces a seven-day retrieval limit. Local deletion removes the history entry in that browser. The older Gradio path uses a bounded one-hour disk cache and has different recovery behavior.

## Verification and rollback

CPU tests exercise concurrent requests, cancellation, reconnect, quota admission, corrupt files, unauthorized requests, EXIF and lossless output. Browser tests check six widths, submission, refresh, offline recovery, comparison, reuse and downloads. The release check is opt-in per commit and reads current workspace billing before one end-to-end GPU request. It stores the source, result, visual comparison, revision and measured timings as an Actions artifact. An additional explicit photo-suite marker runs fixed-seed visual comparisons on licensed and synthetic inputs after another allowance check. A re-run of the CI job never automatically repeats paid inference.

Generate the twelve visual test cases with `python scripts/quality_cases.py /tmp/qwen-qa` (requires scikit-image 0.25.2 and Pillow). The coffee photograph is CC0 by Rachel Michetti, courtesy of Pikolo Espresso Bar. The additional fixtures are local derivatives or generated swatches. Portrait testing takes an explicitly permission-cleared source via `--consented-portrait`. For a repeat edit, use the actual output of the color case. Change just one setting between A/B runs and keep the input, prompt and seed fixed. Rate each applicable category from 1–5 only after viewing the full-size PNGs. Portrait weights are realism 30%, identity 25%, instruction 20%, details 15%, anatomy 10%. For still life use realism 45%, instruction 30%, details 25%. Record missing cases as untested.

The Modal workspace usage limit and net spend limit govern the bill. A zero net spend limit prevents out-of-pocket spending. The diagnostic also refuses to start with over $27 metered in the current cycle or a nonzero billed amount. Price reference for one L40S with four cores and 48 GiB is about $2.52/hour plus web/coordinator time. Idle and cold-start seconds count. Diagnostic metered usage is not a guarantee of the final invoice.

For rollback, select the last known-good deployment in Modal → App → Deployment History → Rollback. Revert the release in GitHub before the next deploy. Check the live `/health` revision, anonymous denial on `/v1/jobs/<id>`, and verify the login page. Reverting the deployment does not require deleting the model cache or generated files.

References: [Phr00t v23](https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO), [Qwen 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), [Diffusers pipeline](https://huggingface.co/docs/diffusers/api/pipelines/qwenimage), [GGUF](https://huggingface.co/docs/diffusers/quantization/gguf), [Modal jobs](https://modal.com/docs/guide/job-queue), [budgets](https://modal.com/docs/guide/budgets), [pricing](https://modal.com/pricing), [rollback](https://modal.com/docs/guide/managing-deployments), [QA photo license](https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.coffee).
