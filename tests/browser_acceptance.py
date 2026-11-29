"""Run against tests/mobile_fixture.py only. Set BROWSER_BIN for system Chromium."""
import io
import os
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
        expect(page.locator("#install")).to_be_visible()
        page.locator("#pass").fill("fixture-only")
        page.locator("#auth button").click()
        expect(page.locator("#workspace")).to_be_visible()
        for width in [320,360,390,430,768,1440]:
            page.set_viewport_size({"width":width,"height":860})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),width
            for selector in ["#submit","#pick","#camera","#prompt"]:
                box=page.locator(selector).bounding_box()
                assert box and box["x"]>=0 and box["x"]+box["width"]<=width+1,(width,selector,box)
        page.set_viewport_size({"width":390,"height":844})
        page.locator("#pick").set_input_files({"name":"test.png","mimeType":"image/png","buffer":stream.getvalue()})
        expect(page.locator("#dimensions")).to_contain_text("1248×832")
        page.locator("#area summary").click()
        page.locator("#draw").click()
        for x,y in [(30,25),(85,24),(70,80)]:
            page.locator("#outline").click(position={"x":x,"y":y})
        page.locator("#closeShape").click()
        expect(page.locator("#vertices")).to_contain_text("1")
        page.locator("#prompt").fill("Change red to blue")
        page.locator("#improve").click()
        expect(page.locator("#prompt")).to_have_value("Change red to blue")
        page.locator("#apply").click()
        assert "Preserve" in page.locator("#prompt").input_value()
        page.locator("#permission").check()
        initial=ctx.request.get(base+"/fixture/count/calls").json()
        page.locator("#submit").evaluate("(button)=>{button.click();button.click()}")
        expect(page.locator("#phase")).to_contain_text("ממתין")
        page.reload()
        ctx.set_offline(True)
        expect(page.locator("#network")).to_contain_text("אין חיבור")
        ctx.set_offline(False)
        expect(page.locator("#result")).to_be_visible(timeout=25000)
        for width in (320,360,390,430,768,1440):
            page.set_viewport_size({"width":width,"height":860})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),width
        page.locator("#compare").click()
        expect(page.locator("#slide")).to_be_visible()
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
        page.locator("#openHistory").click()
        page.locator("#entries").get_by_text("פתיחה",exact=True).click()
        expect(page.locator("#result")).to_be_visible()
        page.locator("#openHistory").click()
        page.locator("#entries").get_by_text("מחיקה מהמכשיר",exact=True).click()
        expect(page.locator(".entry")).to_have_count(0)
        assert ctx.request.get(base+"/fixture/count/calls").json()==initial+1
        assert not errors,errors
        print(f"{engine}: 6 viewports; authenticated upload, duplicate click, refresh, offline recovery, PNG, comparisons, seed, reuse, history passed")
        browser.close()

if __name__=="__main__":
    run()
