"""CPU-only transport fixture for browser tests. It never imports the model."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import time
import os
import threading
from PIL import Image
from common.imgcodec import pil_to_b64
from common.studio_api import build_api
from common.studio_jobs import StudioJobs


class Records(dict):
    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


records = Records()
outputs = {}
calls = []


def spawn(payload, key):
    calls.append(key)
    def run():
        time.sleep(0.4)
        if not records.put("decision/"+key, "run", skip_if_exists=True):
            return
        records["progress/"+key] = {"stage":"editing","completed":1,"total":4}
        time.sleep(2)
        outputs[key] = {"images":[pil_to_b64(Image.new("RGB",(96,64),"blue"))],"seed":payload["seed"]}
        records["progress/"+key] = {"stage":"done","count":1,"seconds":2.4,
                                    "metrics":{"model":"fixture-checkpoint","base":"fixture-base","scheduler":"fixture-scheduler"}}
    threading.Thread(target=run, daemon=True).start()
    return key


app = build_api(StudioJobs(records,spawn,lambda k:outputs[k]), "fixture-only",
                Path(__file__).resolve().parents[1]/"studio_web", secure=False,
                garment_assets=os.getenv("STUDIO_GARMENT_ASSETS"),
                device_digest=sha256(b"A"*43).hexdigest(),
                read_budget=lambda: {"limit_usd": "30", "used_usd": "2.16", "remaining_usd": "27.84",
                                     "updated_at": datetime.now(timezone.utc).isoformat()})


@app.get("/fixture/count/calls")
def count_calls():
    return len(calls)
