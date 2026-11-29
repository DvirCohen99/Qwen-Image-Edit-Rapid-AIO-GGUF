"""Run against tests/mobile_fixture.py only. Set BROWSER_BIN for system Chromium."""
import base64
import io
import os
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright, expect

def run():
    base=os.getenv("FIXTURE_URL","http://127.0.0.1:8765")
    stream=io.BytesIO()
    Image.new("RGB",(96,64),"red").save(stream,"PNG")
    with sync_playwright() as pw:
        engine=os.getenv("BROWSER_ENGINE","chromium")
        browser=getattr(pw,engine).launch(executable_path=os.getenv("BROWSER_BIN") or None)
        ctx=browser.new_context(viewport={"width":390,"height":844},has_touch=True, is_mobile=True,accept_downloads=True)
        page=ctx.new_page()
        errors=[]
        page.on("pageerror",lambda error: errors.append(str(error)))
        page.goto(base)
        manifest = ctx.request.get(base + "/manifest.webmanifest").json()
        assert manifest["display"] == "standalone" and manifest["start_url"] == "/"
        expect(page.locator("#install")).to_be_hidden()
        page.locator("#studioMenu summary").click()
        expect(page.locator("#install")).to_be_visible()
        page.locator("#studioMenu summary").click()
        expect(page.locator("#budget")).to_be_hidden()
        page.locator("#pass").fill("Dv")
        page.locator("#auth button[type=submit]").click()
        expect(page.locator("#loginError")).to_contain_text("הקישור הפרטי")
        page.goto("about:blank")
        page.goto(base + "/#device=" + "A"*43)
        expect(page.locator("#deviceHint")).to_be_visible()
        assert not page.evaluate("location.hash")
        page.locator("#pass").fill("Dv")
        page.locator("#togglePass").click()
        expect(page.locator("#pass")).to_have_attribute("type", "text")
        page.locator("#togglePass").click()
        page.locator("#auth button[type=submit]").click()
        expect(page.locator("#workspace")).to_be_visible()
        expect(page.locator("#budgetAmount")).to_have_text("$27.84")
        page.locator("#budget summary").click()
        expect(page.locator("#budgetUsage")).to_contain_text("$2.16")
        expect(page.locator("#budgetUpdated")).to_contain_text("עודכן")
        page.locator("#studioMenu summary").click()
        page.locator("#exit").click()
        page.locator("#pass").fill("Dv")
        page.locator("#auth button[type=submit]").click()
        expect(page.locator("#workspace")).to_be_visible()
        # Simulate an installed copy that does not inherit browser cookies/storage.
        with browser.new_context(viewport={"width":390,"height":844}, has_touch=True, is_mobile=True) as app:
            installed = app.new_page()
            installed.add_init_script("Object.defineProperty(navigator,'standalone',{value:true})")
            installed.goto(base)
            expect(installed.locator("#install")).to_be_hidden()
            installed.locator("#pass").fill("Dv")
            installed.locator("#auth button[type=submit]").click()
            expect(installed.locator("#pairLink")).to_be_visible()
            installed.locator("#pairLink").fill("https://other.invalid/#device=" + "A"*43)
            installed.locator("#auth button[type=submit]").click()
            expect(installed.locator("#loginError")).to_contain_text("קישור הכניסה הפרטי המלא")
            assert not app.cookies()
            installed.locator("#pairLink").fill(base + "/#device=" + "A"*43)
            installed.locator("#auth button[type=submit]").click()
            expect(installed.locator("#workspace")).to_be_visible()
            assert installed.locator("#pairLink").input_value() == ""
            installed.reload()
            expect(installed.locator("#workspace")).to_be_visible()
        for width in [320,360,390,430,768,1440]:
            page.set_viewport_size({"width":width,"height":860})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),width
            for selector in ["#submit","#pick","#camera","#prompt"]:
                box=page.locator(selector).bounding_box()
                assert box and box["x"]>=0 and box["x"]+box["width"]<=width+1,(width,selector,box)
        page.set_viewport_size({"width":390,"height":844})
        expect(page.locator("#pickLabel")).to_have_text("בחירת תמונה")
        assert page.locator("#stage").bounding_box()["height"] <= 176
        assert page.locator("#submit").bounding_box()["y"] < 730
        screenshot_dir = os.getenv("BROWSER_SCREENSHOTS")
        if screenshot_dir:
            Path(screenshot_dir).mkdir(exist_ok=True)
            page.screenshot(path=str(Path(screenshot_dir) / "mobile-home.png"))
        page.locator("#pick").set_input_files({"name":"test.png","mimeType":"image/png","buffer":stream.getvalue()})
        expect(page.locator("#dimensions bdi").last).to_have_text("1248×832")
        expect(page.locator("#pickLabel")).to_have_text("הוספת ייחוס")
        page.locator("#area summary").click()
        page.locator("#draw").click()
        for x,y in [(30,25),(85,24),(70,80)]:
            page.locator("#outline").click(position={"x":x,"y":y})
        page.locator("#closeShape").click()
        expect(page.locator("#vertices")).to_contain_text("1")
        page.locator("#resetShape").click()
        page.route("**/garment-assets/vision_bundle.mjs", lambda route: route.fulfill(
            content_type="text/javascript",
            body="""export const FilesetResolver = {forVisionTasks: async () => ({})};
export const ImageSegmenter = {createFromOptions: async () => ({
  segment() {
    const labels = new Uint8Array(256 * 256);
    for (let y = 100; y < 156; y++) {
      labels.fill(2, y * 256 + 32, y * 256 + 64);
      labels.fill(3, y * 256 + 104, y * 256 + 152);
      labels.fill(2, y * 256 + 192, y * 256 + 224);
    }
    return {categoryMask: {width: 256, height: 256, getAsUint8Array: () => labels}, close() {}};
  },
})};"""))
        page.locator("#smartTarget").select_option("skin")
        page.locator("#garment").click()
        expect(page.locator("#garmentStatus")).to_contain_text("הקש על העור")
        canvas = page.locator("#outline")
        box = canvas.bounding_box()
        canvas.click(position={"x": box["width"] / 2, "y": box["height"] / 2})
        expect(page.locator("#garmentStatus")).to_contain_text("העור הגלוי מסומן")
        posts = []
        page.on("request", lambda request: posts.append(request.post_data_json)
                if request.method == "POST" and "/v1/jobs/" in request.url else None)
        page.locator("#prompt").fill("Change red to blue")
        page.locator("#improve").click()
        expect(page.locator("#prompt")).to_have_value("Change red to blue")
        page.locator("#apply").click()
        assert "Preserve" in page.locator("#prompt").input_value()
        page.locator("#permission").check()
        if screenshot_dir:
            page.screenshot(path=str(Path(screenshot_dir) / "editor.png"), full_page=True)
        initial=ctx.request.get(base+"/fixture/count/calls").json()
        page.locator("#submit").evaluate("(button)=>{button.click();button.click()}")
        expect(page.locator("#timeline [aria-current=step]")).to_be_visible()
        assert page.locator("#status").get_attribute("data-phase") == "working"
        if screenshot_dir:
            page.locator("#status").screenshot(path=str(Path(screenshot_dir) / "loading.png"))
        page.reload()
        ctx.set_offline(True)
        expect(page.locator("#network")).to_contain_text("אין חיבור")
        ctx.set_offline(False)
        expect(page.locator("#result")).to_be_visible(timeout=25000)
        assert len(posts) == 1 and posts[0]["mask_target"] == "skin"
        assert posts[0]["quality_profile"] == "precision"
        with Image.open(io.BytesIO(base64.b64decode(posts[0]["garment_mask"]))) as encoded:
            mask = encoded.convert("L")
            assert [mask.getpixel((x, 128)) for x in (50, 80, 128, 175, 205)] == [255, 0, 255, 0, 255]
        expect(page.locator("#preview")).to_be_visible()
        expect(page.locator("#meta bdi")).to_have_text("96×64")
        page.locator("#processingDetails summary").click()
        expect(page.locator("#processingInfo")).to_contain_text("fixture-checkpoint")
        page.locator("#processingDetails summary").click()
        assert page.locator("#viewer").bounding_box()["height"] < 300
        if screenshot_dir:
            page.locator("#result").screenshot(path=str(Path(screenshot_dir) / "result.png"))
        for width in (320,360,390,430,768,1440):
            page.set_viewport_size({"width":width,"height":860})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),width
        page.locator("#compare").click()
        expect(page.locator("#slide")).to_be_visible()
        expect(page.locator("#side")).to_be_hidden()
        page.locator("#resultTools summary").click()
        page.locator("#side").click()
        expect(page.locator("#viewer")).to_have_class("side")
        page.locator("#zoom").click()
        expect(page.locator("#viewer")).to_have_class("zoom")
        with page.expect_download() as info: page.locator("#download").click()
        with Image.open(info.value.path()) as image:
            assert image.format=="PNG" and image.size==(96,64) and image.getpixel((0,0))==(0,0,255)
        page.locator("#reuseSeed").click()
        assert page.locator("#seed").input_value()
        page.locator("#continue").click()
        expect(page.locator("#dimensions")).to_contain_text("96×64")
        expect(page.locator("#prompt")).to_have_value("")
        page.locator("#studioMenu summary").click()
        page.locator("#openHistory").click()
        page.locator("#entries").get_by_text("פתיחה",exact=True).click()
        expect(page.locator("#result")).to_be_visible()
        page.locator("#studioMenu summary").click()
        page.locator("#openHistory").click()
        page.locator("#entries").get_by_text("מחיקה מהמכשיר",exact=True).click()
        expect(page.locator(".entry")).to_have_count(0)
        assert ctx.request.get(base+"/fixture/count/calls").json()==initial+1
        assert not errors,errors
        print(f"{engine}: 6 viewports; authenticated upload, duplicate click, refresh, offline recovery, PNG, comparisons, seed, reuse, history passed")
        browser.close()

if __name__=="__main__":
    run()
