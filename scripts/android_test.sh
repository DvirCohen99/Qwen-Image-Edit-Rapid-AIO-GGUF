set -eu
adb reverse tcp:8765 tcp:8765
test_browser() {
    export ANDROID_BROWSER="$1"
    adb shell am set-debug-app --persistent "$ANDROID_BROWSER"
    adb shell "echo 'chrome --disable-fre --no-first-run --disable-default-browser-promo --remote-debugging-port=9222' > /data/local/tmp/chrome-command-line"
    adb shell am start -a android.intent.action.VIEW -d http://127.0.0.1:8765/ -p "$ANDROID_BROWSER"
    adb forward tcp:9222 "localabstract:$2"
    for i in $(seq 1 35); do
        if curl -fsS http://127.0.0.1:9222/json/version >/dev/null 2>&1; then break; fi
        sleep 1
    done
    python tests/android_browser.py
    adb shell am force-stop "$ANDROID_BROWSER"
    adb forward --remove tcp:9222
}
test_browser com.android.chrome chrome_devtools_remote
adb install -r /tmp/brave-x64.apk
test_browser com.brave.browser chrome_devtools_remote
