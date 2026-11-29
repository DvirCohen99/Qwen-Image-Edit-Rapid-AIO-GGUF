"""One GPU render through the browser. Refresh, compare and export the same job."""
import hashlib
import json
from pathlib import Path
import re
import time

from PIL import Image, ImageChops, ImageOps
from playwright.sync_api import expect, sync_playwright
from skimage import data

# Outline only the glazed exterior of the CC0 coffee-cup image (Rachel Michetti).
OUTLINE = [
    (.29,.29),(.31,.38),(.35,.45),(.40,.49),(.49,.51),(.56,.48),
    (.62,.405),(.674,.28),(.66,.43),(.63,.51),(.59,.575),(.54,.622),
    (.485,.65),(.415,.636),(.363,.584),(.32,.49),
]


def run(endpoint, password, revision, *, omni=False):
    if not endpoint:
        raise RuntimeError("Modal did not expose the candidate endpoint")
    root = Path("benchmark-results")
    root.mkdir(exist_ok=True)
    original = Image.fromarray(data.coffee())
    original_path = root / "original.png"
    original.save(original_path)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        profile = playwright.devices["Pixel 7"]
        device = browser.new_context(**profile, accept_downloads=True, reduced_motion="reduce")
        response = device.request.get(endpoint + "/health", timeout=120000)
        assert response.ok and response.json()["release"] == revision
        assert device.request.get(endpoint + "/session").status == 401
        if omni:
            assert device.request.get(endpoint + "/v1/budget").status == 401
        page = device.new_page()
        page.set_default_timeout(30000)
        jobs, stages = [], []
        page.on("request", lambda request: jobs.append(request.url)
                if request.method == "POST" and "/v1/jobs/" in request.url else None)

        def track(response):
            if response.request.method == "GET" and re.search(r"/v1/jobs/[a-f0-9]{32}$", response.url) and response.ok:
                state = response.json()
                stage = (state["stage"], state.get("completed"))
                if not stages or stages[-1] != stage:
                    stages.append(stage)
                    print("Browser status:", stage, flush=True)
        page.on("response", track)
        page.goto(endpoint, timeout=120000)
        page.locator("#pass").fill(password)
        page.locator("#auth button[type=submit]").click()
        expect(page.locator("#workspace")).to_be_visible()
        if omni:
            assert device.request.get(endpoint + "/v1/budget", timeout=30000).ok
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#pick").set_input_files(original_path)
        expect(page.locator("#dimensions")).to_contain_text("1248×832")
        page.locator("#area summary").click()
        page.locator("#draw").click()
        canvas = page.locator("#outline")
        box = canvas.bounding_box()
        for x, y in OUTLINE:
            canvas.click(position={"x":x*box["width"],"y":y*box["height"]})
        page.locator("#closeShape").click()
        section = page.locator("#seed").locator("xpath=ancestor::details")
        section.locator("summary").click()
        page.locator("#seed").fill("42")
        if omni:
            page.locator("#steps").fill("8")
        page.locator("#prompt").fill(
            "Change only the red ceramic exterior of the espresso cup to deep cobalt blue glaze. "
            "Preserve the original espresso, the white inner rim, the red saucer, the spoon, "
            "the reflections and the composition."
        )
        page.locator("#permission").check()
        started = time.monotonic()
        with page.expect_response(lambda r: r.request.method=="POST" and "/v1/jobs/" in r.url, timeout=120000) as event:
            page.locator("#submit").evaluate("(button) => { button.click(); button.click(); }")
        registered = event.value
        assert registered.status == 202
        job_url = registered.url
        job_id = registered.json()["id"]
        page.reload(timeout=120000)
        expect(page.locator("#result")).to_be_visible(timeout=460000)
        state = device.request.get(job_url, timeout=30000).json()
        assert state["id"] == job_id and state["stage"] == "done" and state["count"] == 1
        assert state["seed"] == 42
        assert len(jobs) == 1, f"Expected one edit submission, saw {len(jobs)}"
        expect(page.locator("#meta")).to_contain_text("1248×832")
        page.locator("#compare").click()
        expect(page.locator("#slide")).to_be_visible()
        page.locator("#resultTools summary").click()
        page.locator("#side").click()
        expect(page.locator("#viewer")).to_have_class("side")
        response = device.request.get(job_url + "/output/0", timeout=30000)
        assert response.ok
        output = root / "edited.png"
        output.write_bytes(response.body())
        anchor = page.locator("#download")
        expect(anchor).to_have_attribute("href", re.compile("^blob:"))
        # Exercise the real download control without an unreliable headless mobile hit test.
        with page.expect_download(timeout=15000) as download:
            anchor.evaluate("(button) => button.click()")
        assert Path(download.value.path()).read_bytes() == output.read_bytes()
        wall_seconds = round(time.monotonic() - started, 2)
        page.screenshot(path=str(root / "mobile-result.png"), full_page=True, timeout=10000)
        if omni:
            try:
                portrait_eval(device, endpoint, root)
            except Exception as exc:
                print("OMNI_PORTRAIT_INCOMPLETE", type(exc).__name__, str(exc), flush=True)
        browser.close()

    with Image.open(output) as edited:
        edited.load()
        assert edited.format=="PNG" and edited.size==(1248,832)
        untouched = (0,0,200,180)
        reference = original.resize(edited.size, Image.Resampling.LANCZOS).convert("RGB")
        assert ImageChops.difference(reference.crop(untouched), edited.convert("RGB").crop(untouched)).getbbox() is None
        comparison=Image.new("RGB",(960,320))
        for index,image in enumerate((original,edited)):
            comparison.paste(ImageOps.contain(image,(480,320)),(index*480,0))
        comparison.save(root/"comparison.jpg",quality=93)
    metrics = state["metrics"]
    metrics.update(revision=revision, request_count=len(jobs), states=stages, seed=42,
                   steps=metrics.get("steps", 4), wall_seconds=wall_seconds,
                   output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (root/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print("RELEASE_BROWSER_METRICS", json.dumps(metrics), flush=True)


def portrait_eval(device, endpoint, root):
    """Second controlled edit, on the public-domain NASA astronaut test photo."""
    import base64
    import io
    import uuid

    original = Image.fromarray(data.astronaut())
    path = root / "portrait-original.png"
    original.save(path)
    job_url = endpoint + "/v1/jobs/" + uuid.uuid4().hex
    request = {
        "images": [base64.b64encode(path.read_bytes()).decode()],
        "prompt": "Change only the background to a neutral pale gray studio wall. "
                  "Preserve the face, expression, skin texture, hair, hand, orange flight suit and pose exactly.",
        "seed": 42, "num_inference_steps": 8, "true_cfg_scale": 1, "num_images": 1,
    }
    start = time.monotonic()
    response = device.request.post(job_url, data=request, timeout=30000)
    assert response.status == 202
    while time.monotonic() - start < 185:
        response = device.request.get(job_url, timeout=10000)
        assert response.ok
        state = response.json()
        if state["stage"] == "done":
            response = device.request.get(job_url + "/output/0", timeout=15000)
            if response.ok:
                break
            if response.status != 425:
                raise RuntimeError(f"Portrait download returned {response.status}")
        if state["stage"] in ("failed", "cancelled"):
            raise RuntimeError(f"Portrait edit failed: {state.get('error', state['stage'])}")
        time.sleep(1)
    else:
        raise TimeoutError("Portrait evaluation deadline passed")
    output = root / "portrait-edited.png"
    output.write_bytes(response.body())
    with Image.open(io.BytesIO(response.body())) as result:
        result.load()
        assert result.format == "PNG" and result.size == (1024,1024)
        sheet = Image.new("RGB", (800,400))
        for i, image in enumerate((original, result)):
            sheet.paste(ImageOps.contain(image.convert("RGB"), (400,400)), (400*i,0))
        sheet.save(root/"portrait-comparison.jpg", quality=92)
    metrics = state["metrics"]
    metrics["wall_seconds"] = round(time.monotonic()-start,2)
    (root/"portrait-metrics.json").write_text(json.dumps(metrics, indent=2))
    print("OMNI_PORTRAIT_METRICS", json.dumps(metrics), flush=True)
