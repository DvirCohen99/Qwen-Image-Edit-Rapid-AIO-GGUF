"""A fixed-Seed clothing replacement A/B through the candidate's mobile browser flow."""
import base64
import io
import json
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageOps
from playwright.sync_api import expect, sync_playwright
from skimage import data

PROMPT = (
    "Replace the orange outer astronaut suit with a navy blue matte cotton flight jacket. "
    "Keep the same silhouette, posture and coverage. Preserve the face, hands, hair, collar ring, "
    "helmet, setting and light direction."
)


def run(endpoint, password, revision):
    root = Path("benchmark-results")
    root.mkdir(exist_ok=True)
    original = Image.fromarray(data.astronaut())  # NASA public domain, Eileen Collins.
    original_path = root / "garment-original.png"
    original.save(original_path)
    results = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        device = browser.new_context(**playwright.devices["Pixel 7"], accept_downloads=True)
        health = device.request.get(endpoint + "/health", timeout=90000)
        assert health.ok and health.json()["release"] == revision
        page = device.new_page()
        page.set_default_timeout(25000)
        page.goto(endpoint)
        page.locator("#pass").fill(password)
        page.locator("#auth button[type=submit]").click()
        expect(page.locator("#workspace")).to_be_visible()
        page.locator("#pick").set_input_files(original_path)
        page.locator("#seed").locator("xpath=ancestor::details/summary").click()
        page.locator("#seed").fill("42")
        page.locator("#prompt").fill(PROMPT)
        page.locator("#permission").check()

        # Generate the mask before spending any GPU time; reuse it after the baseline.
        page.locator("#area summary").click()
        page.locator("#garment").click()
        expect(page.locator("#garmentStatus")).to_contain_text("הקש על הבגד", timeout=65000)
        canvas = page.locator("#outline")
        bounds = canvas.bounding_box()
        canvas.click(position={"x": .35 * bounds["width"], "y": .74 * bounds["height"]})
        expect(page.locator("#garmentStatus")).to_contain_text("הבגד המסומן יוחלף")
        expect(page.locator("#dimensions bdi").last).to_have_text("512×512")
        # Keep the ready mask in the UI until the first job has completed.
        page.locator("#prompt").scroll_into_view_if_needed()

        def render(mode):
            started = time.monotonic()
            with page.expect_response(lambda res: res.request.method == "POST" and
                                      "/v1/jobs/" in res.url, timeout=45000) as posted:
                page.locator("#submit").evaluate("(button)=>{button.click();button.click()}")
            response = posted.value
            assert response.status == 202, response.status
            expect(page.locator("#result")).to_be_visible(timeout=150000)
            state = device.request.get(response.url).json()
            assert state["stage"] == "done" and state["seed"] == 42 and state["count"] == 1
            downloaded = device.request.get(response.url + "/output/0")
            assert downloaded.ok
            file = root / f"garment-{mode}.png"
            with page.expect_download() as event:
                page.locator("#download").evaluate("(button)=>button.click()")
            event.value.save_as(file)
            assert file.read_bytes() == downloaded.body()
            results[mode] = {**state["metrics"], "wall_seconds": round(time.monotonic() - started, 2)}
            return response.request.post_data_json

        scoped = render("local")
        assert scoped["garment_mask"]
        base_mask = Image.open(io.BytesIO(base64.b64decode(scoped["garment_mask"]))).convert("L")
        page.locator("#original").evaluate("(button)=>button.click()")
        expect(page.locator("#preview")).to_be_visible()
        page.locator("#prompt").fill(PROMPT)
        page.locator("#resetShape").evaluate("(button)=>button.click()")
        baseline = render("baseline")
        assert not baseline.get("garment_mask")
        browser.close()

    local = Image.open(root / "garment-local.png").convert("RGB")
    baseline_image = Image.open(root / "garment-baseline.png").convert("RGB")
    assert local.size == original.size
    mask = base_mask.resize(original.size, Image.Resampling.NEAREST)
    difference = ImageChops.difference(local, original)
    assert difference.getbbox(), "No garment pixels changed"
    outside = ImageChops.multiply(difference, ImageChops.invert(mask).convert("RGB"))
    assert outside.getbbox() is None, "Pixels outside the accepted mask changed"
    results["local"]["exterior_pixels_changed"] = 0
    results["mask_coverage"] = round(mask.histogram()[255] / (mask.width * mask.height), 4)
    results["revision"] = revision
    sheet = Image.new("RGB", (1200, 400))
    for index, image in enumerate((original, baseline_image, local)):
        sheet.paste(ImageOps.contain(image, (400, 400)), (400 * index, 0))
    sheet.save(root / "garment-comparison.jpg", quality=90)
    (root / "garment-metrics.json").write_text(json.dumps(results, indent=2))
    print("GARMENT_POC", json.dumps(results), flush=True)
