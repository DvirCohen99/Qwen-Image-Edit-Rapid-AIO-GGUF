"""Exercise the real Android browser process on an Android emulator via CDP."""
import os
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
    page.locator("#pass").fill("fixture-only")
    page.locator("#auth button").click()
    expect(page.locator("#workspace")).to_be_visible()
    assert "Android" in page.evaluate("navigator.userAgent")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#prompt").fill("שימור האור")
    adb("shell","input","keyevent","KEYCODE_HOME")
    adb("shell","input","keyevent","KEYCODE_SLEEP")
    adb("shell","input","keyevent","KEYCODE_WAKEUP")
    adb("shell","wm","dismiss-keyguard")
    adb("shell","monkey","-p",os.environ["ANDROID_BROWSER"],"1")
    page.reload()
    expect(page.locator("#prompt")).to_have_value("שימור האור")
    print(os.environ["ANDROID_BROWSER"],browser.version,"Android resume and draft passed")
