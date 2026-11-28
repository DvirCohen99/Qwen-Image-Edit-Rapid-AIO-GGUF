"""Single-process bounded GPU queue and disk-backed completed results.

JOB_STORE_DIR must point to private, writable storage. Results survive process
restarts on the same filesystem, not ephemeral container replacement.
"""
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

log = logging.getLogger(__name__)

class QueueFull(RuntimeError):
    pass

class JobStore:
    def __init__(self, directory=None, capacity=4, ttl=3600, max_finished=32):
        self.root = Path(directory or os.environ.get("JOB_STORE_DIR") or
                         Path.home() / ".cache" / "qwen-image-edit" / "jobs")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.ttl = ttl
        self.max_finished = max_finished
        self.lock = threading.RLock()
        self.slots = threading.BoundedSemaphore(capacity)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-edit")
        # A configured directory is exclusively owned by one web process.
        for path in self.root.glob("*.json"):
            try:
                job = self._read(path.stem)
                if job and job.get("status") in ("queued", "running"):
                    self.set(path.stem, status="error", error="Server restarted; submit the edit again.")
            except (OSError, ValueError):
                log.warning("Skipping unreadable job metadata")
        self.prune()

    def _path(self, job_id):
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            return None
        return self.root / (job_id + ".json")

    def _read(self, job_id):
        path = self._path(job_id)
        if path is None:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def set(self, job_id, **fields):
        with self.lock:
            path = self._path(job_id)
            if path is None:
                raise ValueError("Invalid job ID")
            job = self._read(job_id) or {}
            source = fields.pop("source", None)
            if source is not None:
                name = f"{job_id}-source.png"
                tmp = self.root / (name + ".tmp")
                source.save(tmp, format="PNG")
                os.replace(tmp, self.root / name)
                fields["source_file"] = name
            images = fields.pop("images", None)
            if images is not None:
                names = []
                for i, img in enumerate(images):
                    name = f"{job_id}-{i}.png"
                    tmp = self.root / (name + ".tmp")
                    img.save(tmp, format="PNG")
                    os.replace(tmp, self.root / name)
                    names.append(name)
                fields["files"] = names
            job.update(fields, updated=time.time())
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(job), encoding="utf-8")
            os.replace(tmp, path)

    def get(self, job_id, *, include_images=True, include_source=False):
        with self.lock:
            self.prune()
            try:
                job = self._read(job_id)
                if job and job["status"] == "done" and include_images:
                    images = []
                    for name in job.get("files", []):
                        with Image.open(self.root / name) as img:
                            images.append(img.copy())
                    job["images"] = images
                if job and include_source and job.get("source_file"):
                    with Image.open(self.root / job["source_file"]) as img:
                        job["source"] = img.copy()
                return job
            except (OSError, ValueError, KeyError):
                log.warning("Stored result could not be restored")
                return {"status": "error", "error": "Stored result is unavailable. Submit the edit again."}

    def prune(self):
        with self.lock:
            finished = []
            for path in self.root.glob("*.json"):
                try:
                    job = self._read(path.stem)
                    if job and job.get("status") in ("done", "error"):
                        finished.append((job["updated"], path))
                except (OSError, ValueError):
                    continue
            finished.sort(reverse=True)
            now = time.time()
            for i, (updated, path) in enumerate(finished):
                if i >= self.max_finished or now - updated > self.ttl:
                    for image in self.root.glob(path.stem + "-*"):
                        image.unlink(missing_ok=True)
                    path.unlink(missing_ok=True)

    def close(self):
        self.executor.shutdown(wait=True)

    def submit(self, job_id, seed, worker, *args):
        if not self.slots.acquire(blocking=False):
            raise QueueFull("The edit queue is full. Try again after an active edit finishes.")
        try:
            self.prune()
            self.set(job_id, status="queued", seed=seed, error=None)
            def run():
                try:
                    self.set(job_id, status="running")
                    worker(job_id, *args)
                except Exception:
                    log.exception("Image edit job failed")
                    self.set(job_id, status="error", error="Generation failed. Retry or check server logs.")
                finally:
                    self.slots.release()
                    self.prune()
            self.executor.submit(run)
        except Exception:
            self.slots.release()
            raise
