"""Compare matched mobile-browser edits at a fixed Seed on a temporary Modal app."""
import base64
import io
import json
import os
import re
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps, ImageStat
from playwright.sync_api import expect, sync_playwright
from skimage import data

from common.imgcodec import output_size
from common.selection import selection_mask


def cases():
    if os.getenv("STUDIO_PORTRAIT_POC") in ("1", "auto"):
        with Image.open(Path(os.environ["STUDIO_BASELINE_RESULTS"]) / "low-light-original.png") as source:
            portrait = source.convert("RGB")
        return [("low-light", portrait,
                 "Lift the shadows on the person's face slightly, keeping the original light direction, "
                 "skin texture, expression and color.", (.44, .25), None, "portrait")]
    astronaut = Image.fromarray(data.astronaut())  # Eileen Collins, NASA.
    with Image.open(os.environ["STUDIO_FULL_BODY_FIXTURE"]) as source:
        full_body = ImageOps.exif_transpose(source).convert("RGB")
    return [
        ("half-body", astronaut, "Replace the orange outer astronaut suit with a navy matte cotton "
         "flight jacket. Keep coverage, face, collar ring, helmet, and studio light.", (.35, .74), None, "garment"),
        ("close-up", astronaut.crop((112, 20, 360, 300)),
         "Change only the background to neutral light gray matching the existing studio illumination. "
         "Preserve the face, hair, clothing, and expression.", (.94, .44), None, "background"),
        ("full-body", full_body,
         "Replace the visible coat with a dark charcoal wool coat of the same length and fit. "
         "Keep the photograph in black and white. Preserve the person, pose, camera, and setting.",
         (.674, .675),
         [(.585, .566), (.682, .561), (.719, .611), (.718, .728), (.750, .89), (.701, .934),
          (.577, .934), (.552, .841), (.572, .665), (.512, .689), (.495, .655), (.562, .627)], "garment"),
        ("low-light", ImageEnhance.Brightness(astronaut).enhance(.60),
         "Lift the shadows on the person's face slightly, keeping the original light direction, "
         "skin texture, expression and color.", None,
         [(.43, .17), (.57, .17), (.60, .25), (.56, .34), (.47, .35), (.42, .29)], "manual"),
        ("fabric", astronaut.crop((20, 246, 335, 490)),
         "Change the orange cloth to red cotton twill with subtle woven texture and natural wrinkles. "
         "Preserve the existing cut, patches, seams and studio light.", (.33, .33),
         [(.13, .01), (.32, .01), (.46, .14), (.67, .22), (.87, .16), (.995, .06),
          (.995, .37), (.89, .48), (.79, .64), (.79, .94), (.62, .94), (.56, .82),
          (.45, .86), (.41, .99), (.20, .99), (.08, .82), (.00, .67), (.025, .35)], "garment"),
    ]


def run(endpoint, password, revision):
    root = Path("benchmark-results")
    root.mkdir(exist_ok=True)
    reports = {}
    automatic_portrait = os.getenv("STUDIO_PORTRAIT_POC") == "auto"
    baseline_root = Path(os.environ["STUDIO_BASELINE_RESULTS"]) if os.getenv("STUDIO_BASELINE_RESULTS") else None
    cached = json.loads((baseline_root / "garment-metrics.json").read_text())["cases"] if baseline_root else {}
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

        def render(name, mode):
            started = time.monotonic()
            page.locator("#submit").evaluate("(button)=>{button.click();button.click()}")
            for _ in range(20):
                job_id = page.evaluate("() => localStorage.getItem('qwen.current')")
                if job_id:
                    break
                page.wait_for_timeout(200)
            else:
                raise RuntimeError("The browser job ID was not saved locally")
            settings = page.evaluate(
                "async id => (await (await import('/history.js')).database('get', id)).options", job_id)
            job_url = endpoint + "/v1/jobs/" + job_id
            started_wait = time.monotonic()
            stage = None
            while time.monotonic() - started_wait < 205:
                admitted = device.request.get(job_url, timeout=12000)
                if admitted.ok:
                    state = admitted.json()
                    if state["stage"] != stage:
                        stage = state["stage"]
                        print("BROWSER_EDIT_STAGE", name, stage, flush=True)
                    if stage == "done":
                        break
                    if stage in ("failed", "cancelled"):
                        raise RuntimeError(f"Browser edit {stage}: {state.get('error', '')}")
                else:
                    assert admitted.status == 404, admitted.status
                page.wait_for_timeout(850)
            else:
                raise RuntimeError(f"Browser edit stuck in stage {stage}")
            # Reload only once the edit is durable, leaving the upload and dispatch intact.
            if not page.locator("#result").is_visible():
                page.reload()
            expect(page.locator("#result")).to_be_visible(timeout=30000)
            assert state["stage"] == "done" and state["seed"] == 42 and state["count"] == 1
            expect(page.locator("#download")).to_have_attribute("href", re.compile(r"^blob:"))
            output = root / f"{name}-{mode}.png"
            with page.expect_download() as event:
                page.locator("#download").evaluate("(button)=>button.click()")
            event.value.save_as(output)
            assert output.read_bytes() == device.request.get(job_url + "/output/0").body()
            return {**state["metrics"], "wall_seconds": round(time.monotonic() - started, 2)}, settings

        wanted = os.getenv("STUDIO_TEST_CASES", "").split()
        for name, original, prompt, seed_point, outline, target in cases():
            if wanted and name not in wanted:
                continue
            original_path = root / f"{name}-original.png"
            original.save(original_path)
            if page.locator("#files button").count():
                page.locator("#files button").first.evaluate("(button)=>button.click()")
            page.locator("#pick").set_input_files(original_path)
            if not advanced.evaluate("(panel)=>panel.open"):
                advanced.locator("summary").click()
            if automatic_portrait:
                expect(page.locator("#qualityProfile")).to_have_value("preview")
            else:
                page.locator("#qualityProfile").select_option("precision")
            page.locator("#seed").fill("42")
            page.locator("#prompt").fill(prompt)
            page.locator("#permission").check()
            if not automatic_portrait and not page.locator("#area").evaluate("(panel)=>panel.open"):
                page.locator("#area summary").click()
            canvas = page.locator("#outline")

            def tap(points):
                frame = canvas.bounding_box()
                for x, y in points:
                    canvas.click(position={"x": x * frame["width"], "y": y * frame["height"]})

            if seed_point and not automatic_portrait:
                page.locator("#smartTarget").select_option(target)
                page.locator("#garment").click()
                status = page.locator("#garmentStatus")
                try:
                    choose = {"background": "הקש על הרקע", "portrait": "הקש על הפנים"}
                    feedback = {"background": "הרקע המסומן יוחלף", "portrait": "עור הפנים מסומן"}
                    expect(status).to_contain_text(choose.get(target, "הקש על הבגד"), timeout=40000)
                    tap([seed_point])
                    expect(status).to_contain_text(feedback.get(target, "הבגד המסומן יוחלף"), timeout=3000)
                except AssertionError:
                    if not outline:
                        raise
                    seed_point = None
            if not seed_point and not automatic_portrait:
                page.locator("#draw").click()
                tap(outline)
                page.locator("#closeShape").click()
            local_metrics, scoped = render(name, "local")
            if name == "half-body":
                expect(page.locator("#result")).to_have_attribute("data-pose-review", "done", timeout=25000)
            if automatic_portrait:
                assert scoped["quality_profile"] == "preview" and not scoped.get("garment_mask")
                assert not scoped["selection"] and local_metrics.get("automatic_photo_scope") == "portrait"
                mask = Image.new("L", original.size)
                mask.paste(255, tuple(local_metrics["portrait_box"]))
            elif seed_point:
                with Image.open(io.BytesIO(base64.b64decode(scoped["garment_mask"]))) as encoded:
                    mask = encoded.convert("L").resize(original.size, Image.Resampling.NEAREST)
            else:
                mask = selection_mask(original.size, scoped["selection"])[0]
            mask.save(root / f"{name}-mask.png")

            page.locator("#original").evaluate("(button)=>button.click()")
            expect(page.locator("#result")).to_be_hidden()
            if baseline_root:
                old_source = Image.open(baseline_root / f"{name}-original.png").convert("RGB")
                assert ImageChops.difference(old_source, original).getbbox() is None
                baseline_metrics = cached[name]["baseline"]
                baseline_path = baseline_root / f"{name}-baseline.png"
                if target == "portrait":
                    baseline_metrics = cached[name]["local"]
                    baseline_path = baseline_root / f"{name}-local.png"
            else:
                page.locator("#resetShape").evaluate("(button)=>button.click()")
                if not advanced.evaluate("(panel)=>panel.open"):
                    advanced.locator("summary").click()
                page.locator("#qualityProfile").select_option("preview")
                baseline_metrics, baseline = render(name, "baseline")
                assert not baseline.get("garment_mask") and not baseline["selection"]
                assert scoped["prompt"] == baseline["prompt"]
                baseline_path = root / f"{name}-baseline.png"
                page.locator("#original").evaluate("(button)=>button.click()")
                expect(page.locator("#result")).to_be_hidden()

            local = Image.open(root / f"{name}-local.png").convert("RGB")
            if automatic_portrait:
                assert local.size == output_size(original.size)
                original = original.resize(local.size, Image.Resampling.LANCZOS)
                mask = mask.resize(local.size, Image.Resampling.NEAREST)
            else:
                assert local.size == original.size
            delta = ImageChops.difference(local, original)
            assert delta.getbbox(), f"{name}: No pixels changed"
            exterior = mask.point([255] + [0] * 255).convert("RGB")
            assert ImageChops.multiply(delta, exterior).getbbox() is None
            if name == "half-body":
                assert delta.crop((198, 91, 246, 151)).getbbox() is None, "Face pixels changed"
                local_metrics["face_region_pixels_changed"] = 0
            local_metrics["selection_target"] = scoped.get("mask_target", "manual")
            local_metrics["exterior_pixels_changed"] = 0
            reports[name] = {"local": local_metrics, "baseline": baseline_metrics}
            sheet = Image.new("RGB", (1050, 350))
            baseline_image = Image.open(baseline_path).convert("RGB")
            if target == "portrait":
                assert local_metrics.get("portrait_conditioning")
                if not automatic_portrait:
                    assert scoped["mask_target"] == "portrait"
                recorded_mask = Image.open(baseline_root / f"{name}-mask.png").convert("L")
                recorded_mask = recorded_mask.resize(mask.size, Image.Resampling.NEAREST)
                baseline_image = baseline_image.resize(local.size, Image.Resampling.LANCZOS)
                common_region = ImageChops.multiply(mask, recorded_mask)
                common_region = common_region.filter(ImageFilter.MinFilter(9)).point([0] * 128 + [255] * 128)
                assert common_region.histogram()[255] > 100
                local_metrics["portrait_comparison"] = portrait_comparison(original, baseline_image, local, common_region)
                face = common_region.getbbox() if automatic_portrait else mask.getbbox()
                for index, image in enumerate((original, baseline_image, local)):
                    close = image.crop(face)
                    sheet.paste(ImageOps.contain(close, (350, 350)), (350 * index, 0))
            else:
                for index, image in enumerate((original, baseline_image, local)):
                    sheet.paste(ImageOps.contain(image, (350, 350)), (350 * index, 0))
            sheet.save(root / f"{name}-comparison.jpg", quality=90)
            print("REALISM_CASE", name, json.dumps(reports[name]), flush=True)
        browser.close()
    assert reports, "No evaluation cases ran"
    (root / "garment-metrics.json").write_text(json.dumps({"revision": revision, "cases": reports}, indent=2))


def portrait_comparison(source, baseline, candidate, region):
    def detail(image):
        luma = image.convert("L")
        return ImageChops.subtract(luma, luma.filter(ImageFilter.GaussianBlur(2.1)), offset=128)

    def error(reference, edit):
        return ImageStat.Stat(ImageChops.difference(reference, detail(edit)), region).mean[0]

    source_detail = detail(source)
    source_brightness = ImageStat.Stat(source.convert("L"), region).mean[0]
    before = ImageStat.Stat(baseline.convert("L"), region).mean[0] - source_brightness
    after = ImageStat.Stat(candidate.convert("L"), region).mean[0] - source_brightness
    return {"baseline_detail_error": round(error(source_detail, baseline), 3),
            "candidate_detail_error": round(error(source_detail, candidate), 3),
            "baseline_shadow_lift": round(before, 2), "candidate_shadow_lift": round(after, 2)}
