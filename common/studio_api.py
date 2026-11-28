"""Single-user, same-origin mobile studio with a time-limited HttpOnly session."""
import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from common.studio_jobs import JobError

BODY_LIMIT = 72 * 1024 * 1024


def build_api(jobs, password, assets, secure=True, release=None):
    if not password:
        raise RuntimeError("Studio credential is required")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    asset_dir = Path(assets)
    secret = password.encode()

    def sign(message):
        return hmac.new(secret, ("studio-session/" + message).encode(), hashlib.sha256).hexdigest()

    def authorize(request):
        cookie = request.cookies.get("studio", "")
        try:
            expiry, signature = cookie.split(".")
            if int(expiry) > time.time() and hmac.compare_digest(signature, sign(expiry)):
                return
        except (ValueError, UnicodeError, TypeError):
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
        if not isinstance(value, str) or not hmac.compare_digest(value.encode(), secret):
            raise HTTPException(401, "סיסמה שגויה")
        expiry = str(int(time.time()) + 86400)
        response = Response(status_code=204)
        response.set_cookie("studio", expiry + "." + sign(expiry), max_age=86400,
                            secure=secure, httponly=True, samesite="strict")
        return response

    @app.get("/session")
    def session(request: Request):
        authorize(request)
        return {"authenticated": True}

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
        if name not in {"studio.css", "studio.js", "history.js", "selection.js", "sw.js", "manifest.webmanifest", "icon.png", "icon512.png"}:
            raise HTTPException(404)
        return FileResponse(asset_dir / name)

    return app
