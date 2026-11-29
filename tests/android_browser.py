"""Exercise the real Android browser process on an Android emulator via CDP."""
import os
import io
import base64
from PIL import Image
import subprocess
from playwright.sync_api import sync_playwright, expect


def adb(*args):
    subprocess.run(["adb",*args],check=True)


with sync_playwright() as pw:
    browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9222")
    ctx = browser.contexts[0]
    page = ctx.new_page()
    page.goto("http://127.0.0.1:8765/")
    expect(page.locator("#pass")).to_be_visible()
    page.locator("#pass").fill("Dv")
    page.locator("#auth button[type=submit]").click()
    expect(page.locator("#pairLink")).to_be_visible()
    page.locator("#pairLink").fill("http://127.0.0.1:8765/#device=" + "A"*43)
    page.locator("#pairLink").blur()
    page.locator("#auth button[type=submit]").click()
    expect(page.locator("#workspace")).to_be_visible()
    assert "Android" in page.evaluate("navigator.userAgent")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    prompt = page.locator("#prompt")
    prompt.fill("שימור האור")
    # Finish typing before using the controls below the editor, as on the device.
    prompt.blur()
    data = io.BytesIO()
    Image.new("RGB",(96,64),"red").save(data,"PNG")
    page.locator("#pick").evaluate("""(input, b64) => {
        const transfer = new DataTransfer();
        transfer.items.add(new File([Uint8Array.from(atob(b64),c=>c.charCodeAt(0))],"camera.png",{type:"image/png"}));
        input.files=transfer.files;input.dispatchEvent(new Event("change",{bubbles:true}));
    }""",base64.b64encode(data.getvalue()).decode())
    expect(page.locator("#dimensions")).to_contain_text("1248×832")
    permission = page.locator("#permission")
    permission.evaluate("(input) => input.scrollIntoView({block: 'center', behavior: 'instant'})")
    permission.check()
    page.locator("#submit").click()
    expect(page.locator("#status")).to_be_visible()
    adb("shell","input","keyevent","KEYCODE_HOME")
    adb("shell","input","keyevent","KEYCODE_SLEEP")
    adb("shell","input","keyevent","KEYCODE_WAKEUP")
    adb("shell","wm","dismiss-keyguard")
    adb("shell","monkey","-p",os.environ["ANDROID_BROWSER"],"1")
    page.reload()
    expect(page.locator("#prompt")).to_have_value("שימור האור")
    expect(page.locator("#result")).to_be_visible(timeout=30000)
    expect(page.locator("#download")).to_be_visible()
    print(os.environ["ANDROID_BROWSER"],browser.version,"Android upload, screen lock, restored result and draft passed")
