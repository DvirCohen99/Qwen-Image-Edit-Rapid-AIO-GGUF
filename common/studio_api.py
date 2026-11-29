"""Single-user, same-origin mobile studio with a time-limited HttpOnly session."""
import base64
import hashlib
import hmac
import json
import secrets
import re
import time
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from common.studio_jobs import JobError

BODY_LIMIT = 72 * 1024 * 1024
SESSION_AGE = 86400
DEVICE_AGE = 90 * 86400
DEVICE_PIN = b"Dv"
INVITE_PATTERN = re.compile(r"[a-zA-Z0-9_-]{43}")


def build_api(jobs, password, assets, secure=True, release=None, device_digest=None, read_budget=None,
              garment_assets=None):
    if not password or password.encode() == DEVICE_PIN:
        raise RuntimeError("Studio credential is required")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    if garment_assets:
        app.mount('/garment-assets', StaticFiles(directory=garment_assets), name='garment-assets')
    asset_dir = Path(assets)
    secret = password.encode()

    def sign(message):
        return hmac.new(secret, ("studio-session/" + message).encode(), hashlib.sha256).hexdigest()

    def signed_cookie(kind, age):
        payload = f"{int(time.time()) + age}.{secrets.token_hex(16)}"
        return f"{payload}.{sign(kind + '/' + payload)}"

    def valid_cookie(value, kind):
        try:
            payload, signature = value.rsplit(".", 1)
            expiry, _nonce = payload.split(".", 1)
            return int(expiry) > time.time() and hmac.compare_digest(
                signature, sign(kind + "/" + payload)
            )
        except (ValueError, TypeError):
            return False

    device_kind = f"device/{device_digest}"

    def authorize(request):
        cookie = request.cookies.get("studio", "")
        if valid_cookie(cookie, "session"):
            return
        # Preserve sessions issued by the previous release until their original expiry.
        try:
            expiry, signature = cookie.split(".")
            if int(expiry) > time.time() and hmac.compare_digest(signature, sign(expiry)):
                return
        except (ValueError, TypeError):
            pass
        supplied = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(supplied, b"Bearer " + secret):
            raise HTTPException(401, "יש להיכנס לסטודיו")

    @app.middleware("http")
    async def protect(request, call_next):
        if request.method not in ("GET", "HEAD") and request.headers.get("sec-fetch-site") == "cross-site":
            return Response(status_code=403)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"})
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] += "; script-src 'self' 'wasm-unsafe-eval'"
        elif request.url.path.startswith("/garment-assets/"):
            response.headers["Cache-Control"] = "public, max-age=86400"
        return response

    @app.exception_handler(JobError)
    async def job_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=exc.code)

    async def read_body(request, limit=BODY_LIMIT):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > limit:
                raise HTTPException(413, "הקבצים גדולים מדי")
            data.extend(chunk)
        try:
            result = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(422, "הבקשה אינה תקינה")
        if not isinstance(result, dict):
            raise HTTPException(422, "הבקשה אינה תקינה")
        return result

    @app.get("/health")
    def health():
        return {"status": "ok", "release": release}

    @app.post("/session")
    async def login(request: Request):
        data = await read_body(request, 8192)
        value = data.get("password")
        value = value.encode() if isinstance(value, str) else b""
        invite = data.get("deviceInvite")
        enroll = bool(
            device_digest and isinstance(invite, str) and INVITE_PATTERN.fullmatch(invite)
            and hmac.compare_digest(hashlib.sha256(invite.encode()).hexdigest(), device_digest)
        )
        device = bool(device_digest and valid_cookie(request.cookies.get("studio_device", ""), device_kind))
        pin = hmac.compare_digest(value, DEVICE_PIN)
        if not hmac.compare_digest(value, secret) and not (pin and (device or enroll)):
            if pin and device_digest:
                raise HTTPException(401, "כדי לחבר את הסטודיו, פתח את ״חיבור האפליקציה״ והדבק את הקישור הפרטי.")
            raise HTTPException(401, "הקוד או הסיסמה שגויים")
        response = Response(status_code=204)
        response.set_cookie("studio", signed_cookie("session", SESSION_AGE), max_age=SESSION_AGE,
                            secure=secure, httponly=True, samesite="strict")
        if enroll and pin:
            response.set_cookie("studio_device", signed_cookie(device_kind, DEVICE_AGE), max_age=DEVICE_AGE,
                                secure=secure, httponly=True, samesite="strict")
        return response

    @app.get("/session")
    def session(request: Request):
        authorize(request)
        return {"authenticated": True}

    @app.get("/v1/budget")
    def budget(request: Request):
        authorize(request)
        snapshot = read_budget() if read_budget else None
        if snapshot is None:
            raise HTTPException(503, "יתרת Modal אינה זמינה כרגע.")
        return snapshot

    @app.delete("/session")
    def logout():
        response = Response(status_code=204)
        response.delete_cookie("studio")
        return response

    @app.post("/v1/jobs/{key}", status_code=202)
    async def submit(key: str, request: Request):
        authorize(request)
        payload = await read_body(request)
        try:
            return await run_in_threadpool(jobs.submit, key, payload)
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(422, "בדוק את התמונות, ההוראה והגדרות העיבוד")

    @app.get("/v1/jobs/{key}")
    def status(key: str, request: Request):
        authorize(request)
        return jobs.status(key)

    @app.delete("/v1/jobs/{key}")
    def cancel(key: str, request: Request):
        authorize(request)
        return jobs.cancel(key)

    @app.get("/v1/jobs/{key}/output/{index}")
    def output(key: str, index: int, request: Request):
        authorize(request)
        result = jobs.output(key)
        if not 0 <= index < len(result["images"]):
            raise HTTPException(404)
        return Response(base64.b64decode(result["images"][index]), media_type="image/png")

    @app.post("/v1/edit")
    async def legacy(request: Request):
        authorize(request)
        payload = await read_body(request)
        key = request.headers.get("Idempotency-Key", secrets.token_hex(16))
        try:
            state = await run_in_threadpool(jobs.submit, key, payload)
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(422, "Invalid image or settings")
        import asyncio
        while state["stage"] not in ("done", "failed", "cancelled"):
            await asyncio.sleep(2)
            state = await run_in_threadpool(jobs.status, key)
        if state["stage"] != "done":
            raise HTTPException(503, "Edit failed")
        for _ in range(10):
            try:
                return await run_in_threadpool(jobs.output, key)
            except JobError as exc:
                if exc.code != 425:
                    raise
                await asyncio.sleep(1)
        raise HTTPException(503, "Result unavailable")

    @app.get("/")
    def index():
        return FileResponse(asset_dir / "index.html")

    @app.get("/{name}")
    def asset(name: str):
        if name not in {"studio.css", "studio.js", "history.js", "selection.js", "garment.js", "sw.js", "manifest.webmanifest", "icon.png", "icon512.png"}:
            raise HTTPException(404)
        return FileResponse(asset_dir / name)

    return app
