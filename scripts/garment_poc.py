"""Compare matched mobile-browser edits at a fixed Seed on a temporary Modal app."""
import base64
import io
import json
import os
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageOps
from playwright.sync_api import expect, sync_playwright
from skimage import data

from common.selection import selection_mask


def cases():
    astronaut = Image.fromarray(data.astronaut())  # Eileen Collins, NASA.
    with Image.open(os.environ["STUDIO_FULL_BODY_FIXTURE"]) as source:
        full_body = ImageOps.exif_transpose(source).convert("RGB")
    return [
        ("half-body", astronaut, "Replace the orange outer astronaut suit with a navy matte cotton "
         "flight jacket. Keep coverage, face, collar ring, helmet, and studio light.", (.35, .74), None),
        ("close-up", astronaut.crop((112, 20, 360, 300)),
         "Change only the background to neutral light gray matching the existing studio illumination. "
         "Preserve the face, hair, clothing, and expression.", None,
         [(.63, .01), (.99, .01), (.99, .59), (.79, .49), (.76, .38), (.87, .18)]),
        ("full-body", full_body,
         "Replace the visible coat with a dark charcoal wool coat of the same length and fit. "
         "Keep the photograph in black and white. Preserve the person, pose, camera, and setting.",
         None, [(.39, .26), (.61, .24), (.68, .39), (.64, .73), (.31, .76), (.32, .41)]),
        ("low-light", ImageEnhance.Brightness(astronaut).enhance(.60),
         "Lift the shadows on the person's face slightly, keeping the original light direction, "
         "skin texture, expression and color.", None,
         [(.43, .17), (.57, .17), (.60, .25), (.56, .34), (.47, .35), (.42, .29)]),
        ("fabric", astronaut.crop((20, 246, 335, 490)),
         "Change the orange cloth to red cotton twill with subtle woven texture and natural wrinkles. "
         "Preserve the existing cut, patches, seams and studio light.", None,
         [(.04, .13), (.86, .11), (.80, .45), (.60, .95), (.07, .95)]),
    ]


def run(endpoint, password, revision):
    root = Path("benchmark-results")
    root.mkdir(exist_ok=True)
    reports = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        device = browser.new_context(**playwright.devices["Pixel 7"], accept_downloads=True)
        health = device.request.get(endpoint + "/health", timeout=90000)
        assert health.ok and health.json()["release"] == revision
        page = device.new_page()
        page.set_default_timeout(22000)
        page.goto(endpoint)
        page.locator("#pass").fill(password)
        page.locator("#auth button[type=submit]").click()
        expect(page.locator("#workspace")).to_be_visible()
        advanced = page.locator("#seed").locator("xpath=ancestor::details")
        advanced.locator("summary").click()

        def render(name, mode):
            started = time.monotonic()
            with page.expect_response(lambda res: res.request.method == "POST" and
                                      "/v1/jobs/" in res.url, timeout=40000) as posted:
                page.locator("#submit").evaluate("(button)=>{button.click();button.click()}")
            response = posted.value
            assert response.status == 202, response.status
            expect(page.locator("#result")).to_be_visible(timeout=130000)
            state = device.request.get(response.url).json()
            assert state["stage"] == "done" and state["seed"] == 42 and state["count"] == 1
            page.wait_for_function("document.querySelector('#download').href.startsWith('blob:')")
            output = root / f"{name}-{mode}.png"
            with page.expect_download() as event:
                page.locator("#download").evaluate("(button)=>button.click()")
            event.value.save_as(output)
            assert output.read_bytes() == device.request.get(response.url + "/output/0").body()
            return {**state["metrics"], "wall_seconds": round(time.monotonic() - started, 2)}, response.request.post_data_json

        for name, original, prompt, seed_point, outline in cases():
            original_path = root / f"{name}-original.png"
            original.save(original_path)
            if page.locator("#files button").count():
                page.locator("#files button").first.evaluate("(button)=>button.click()")
            page.locator("#pick").set_input_files(original_path)
            page.locator("#qualityProfile").select_option("precision")
            page.locator("#seed").fill("42")
            page.locator("#prompt").fill(prompt)
            page.locator("#permission").check()
            if not page.locator("#area").evaluate("(panel)=>panel.open"):
                page.locator("#area summary").click()
            if seed_point:
                page.locator("#garment").click()
                expect(page.locator("#garmentStatus")).to_contain_text("הקש על הבגד", timeout=65000)
            else:
                page.locator("#draw").click()
            canvas = page.locator("#outline")
            frame = canvas.bounding_box()
            for x, y in [seed_point] if seed_point else outline:
                canvas.click(position={"x": x * frame["width"], "y": y * frame["height"]})
            if seed_point:
                expect(page.locator("#garmentStatus")).to_contain_text("הבגד המסומן יוחלף")
            else:
                page.locator("#closeShape").click()
            local_metrics, scoped = render(name, "local")
            if name == "half-body":
                expect(page.locator("#result")).to_have_attribute("data-pose-review", "done", timeout=25000)
            if seed_point:
                with Image.open(io.BytesIO(base64.b64decode(scoped["garment_mask"]))) as encoded:
                    mask = encoded.convert("L").resize(original.size, Image.Resampling.NEAREST)
            else:
                mask = selection_mask(original.size, scoped["selection"])[0]
            mask.save(root / f"{name}-mask.png")

            page.locator("#original").evaluate("(button)=>button.click()")
            expect(page.locator("#result")).to_be_hidden()
            page.locator("#resetShape").evaluate("(button)=>button.click()")
            page.locator("#qualityProfile").select_option("preview")
            baseline_metrics, baseline = render(name, "baseline")
            assert not baseline.get("garment_mask") and not baseline["selection"]
            assert scoped["prompt"] == baseline["prompt"]
            page.locator("#original").evaluate("(button)=>button.click()")
            expect(page.locator("#result")).to_be_hidden()

            local = Image.open(root / f"{name}-local.png").convert("RGB")
            assert local.size == original.size
            delta = ImageChops.difference(local, original)
            assert delta.getbbox(), f"{name}: No pixels changed"
            exterior = mask.point([255] + [0] * 255).convert("RGB")
            assert ImageChops.multiply(delta, exterior).getbbox() is None
            local_metrics["exterior_pixels_changed"] = 0
            reports[name] = {"local": local_metrics, "baseline": baseline_metrics}
            sheet = Image.new("RGB", (1050, 350))
            baseline_image = Image.open(root / f"{name}-baseline.png").convert("RGB")
            for index, image in enumerate((original, baseline_image, local)):
                sheet.paste(ImageOps.contain(image, (350, 350)), (350 * index, 0))
            sheet.save(root / f"{name}-comparison.jpg", quality=90)
            print("REALISM_CASE", name, json.dumps(reports[name]), flush=True)
        browser.close()
    (root / "garment-metrics.json").write_text(json.dumps({"revision": revision, "cases": reports}, indent=2))
