"""Exercise one ephemeral release through its public authenticated HTTP protocol."""
import base64
import hashlib
import io
import json
from pathlib import Path
import time
import uuid

import requests
from PIL import Image, ImageOps
from skimage import data


def run(endpoint, password, revision):
    api = requests.Session()
    root = Path("benchmark-results")
    root.mkdir(exist_ok=True)
    source = Image.fromarray(data.coffee())
    source.save(root / "original.png")
    payload = {"images": [base64.b64encode((root / "original.png").read_bytes()).decode()],
               "prompt": "Change only the ceramic coffee cup to a deep cobalt blue glaze. Preserve the coffee, the latte art, the saucer, the lighting and the composition.",
               "seed": 42, "num_inference_steps": 4, "true_cfg_scale": 1, "num_images": 1}
    health = api.get(endpoint + "/health", timeout=120)
    health.raise_for_status()
    assert health.json()["release"] == revision
    key = uuid.uuid4().hex
    url = endpoint + "/v1/jobs/" + key
    assert api.get(url, timeout=30).status_code == 401
    api.post(endpoint + "/session", json={"password": password}, timeout=30).raise_for_status()
    assert api.cookies.get("studio")
    # Two deliveries of the same ID must resolve to the same execution.
    start = time.monotonic()
    for _ in range(2):
        response = api.post(url, json=payload, timeout=90)
        response.raise_for_status()
        assert response.json()["id"] == key
    states = []
    while time.monotonic() - start < 1150:
        response = api.get(url, timeout=60)
        response.raise_for_status()
        state = response.json()
        entry = (state["stage"], state.get("completed"))
        if not states or states[-1] != entry:
            states.append(entry)
            print("HTTP status:", entry, flush=True)
        if state["stage"] == "done":
            break
        if state["stage"] in ("failed","cancelled"):
            raise RuntimeError(state.get("error",state["stage"]))
        time.sleep(0.5)
    else:
        raise TimeoutError("Job exceeded acceptance deadline")
    for _ in range(30):
        response = api.get(url + "/output/0", timeout=60)
        if response.status_code != 425:
            break
        time.sleep(1)
    response.raise_for_status()
    assert response.headers["Content-Type"].startswith("image/png")
    (root/"edited.png").write_bytes(response.content)
    result = Image.open(io.BytesIO(response.content))
    result.load()
    assert result.size == (1248,832) and result.format == "PNG"
    metrics = state["metrics"]
    metrics.update(revision=revision, wall_seconds=round(time.monotonic()-start,2), states=states,
                   seed=42, steps=4, cfg=1, input_sha256=hashlib.sha256((root/"original.png").read_bytes()).hexdigest(),
                   output_sha256=hashlib.sha256(response.content).hexdigest())
    assert metrics["gpu"] and 0 < metrics["peak_reserved_gib"] <= metrics["vram_gib"]
    assert any(s=="editing" for s,_ in states),states
    (root/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print("ACCEPTANCE_METRICS", json.dumps(metrics))
    comparison = Image.new("RGB",(960,320))
    for i,img in enumerate((source,result)):
        comparison.paste(ImageOps.contain(img,(480,320)),(i*480,0))
    comparison.save(root/"comparison.jpg",quality=89)
    # Only the licensed, non-personal test fixture may enter this diagnostic log.
    # A compact contact sheet allows visual review even when artifact downloads require login.
    buf=io.BytesIO()
    comparison.thumbnail((768,256))
    comparison.save(buf,format="WEBP",quality=75)
    print("FIXTURE_PREVIEW_WEBP",base64.b64encode(buf.getvalue()).decode())
    import os
    if os.getenv("STUDIO_QA_GRID") == "1":
        from scripts.visual_suite import examine
        examine(api,endpoint,root)
