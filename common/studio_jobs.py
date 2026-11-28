"""Durable request admission. Metadata and GPU progress have independent writers."""
import hashlib
import json
import re
import threading
import time

from common.validation import validate_payload

KEY = re.compile(r"[a-f0-9]{32}")
TTL = 7 * 86400
STALL = 30 * 60


class JobError(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class StudioJobs:
    def __init__(self, records, spawn, result):
        self.records = records
        self.spawn = spawn
        self.result = result
        self.lock = threading.Lock()

    def submit(self, key, body):
        if not KEY.fullmatch(key):
            raise JobError(422, "מזהה בקשה לא תקין")
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with self.lock:
            previous = self.records.get(key)
            if previous:
                if previous["digest"] != digest:
                    raise JobError(409, "המזהה שייך לעריכה אחרת")
                return self.status(key)
            payload = validate_payload(body)
            now = time.time()
            # Only the web function admits requests, one container, including legacy API requests.
            active = [i for i in self.records.get("active", []) if self.status(i, missing_ok=True)["stage"] not in
                      ("done", "failed", "cancelled", "expired")]
            if len(active) >= 4:
                raise JobError(429, "התור מלא. אפשר לנסות שוב לאחר שעריכה תסתיים.")
            base = {"created": now, "digest": digest, "seed": payload["seed"], "inputs": len(payload["images"])}
            if not self.records.put(key, base, skip_if_exists=True):
                existing = self.records.get(key)
                if existing["digest"] != digest:
                    raise JobError(409, "המזהה שייך לעריכה אחרת")
                return self.status(key)
            self.records["active"] = active + [key]
            try:
                self.records["call/" + key] = self.spawn(payload, key)
            except Exception:
                # Ambiguous network response: keep the claim. Never spawn again with this key.
                self.records["dispatch/" + key] = "unknown"
            return self.status(key)

    def status(self, key, missing_ok=False):
        base = self.records.get(key) if KEY.fullmatch(key) else None
        if not base or time.time() - base["created"] > TTL:
            if missing_ok:
                return {"stage": "expired"}
            raise JobError(404, "העריכה אינה זמינה עוד")
        event = self.records.get("progress/" + key, {})
        state = {"id": key, "created": base["created"], "seed": base["seed"], "inputs": base.get("inputs", 1), "stage": "queued", **event}
        if self.records.get("decision/" + key) == "cancel":
            state["stage"] = "cancelled"
        if state["stage"] not in ("done", "cancelled", "failed"):
            if time.time() - event.get("updated", base["created"]) > STALL:
                state.update(stage="failed", error="לא התקבל עדכון מהשרת בזמן שהוקצב לעריכה.")
            elif not event and self.records.get("dispatch/" + key) == "unknown":
                state["stage"] = "uncertain"
        return state

    def cancel(self, key):
        self.status(key)
        if not self.records.put("decision/" + key, "cancel", skip_if_exists=True):
            if self.records.get("decision/" + key) != "cancel":
                raise JobError(409, "העיבוד כבר החל")
        return self.status(key)

    def output(self, key):
        state = self.status(key)
        if state["stage"] != "done":
            raise JobError(409, "התוצאה עדיין אינה זמינה")
        call_id = self.records.get("call/" + key)
        if not call_id:
            raise JobError(425, "השרת משלים את שמירת התוצאה")
        try:
            return self.result(call_id)
        except TimeoutError as exc:
            raise JobError(425, "השרת משלים את שמירת התוצאה") from exc
