"""Bounded, deliberate image-quality trials on public still life and a fictional portrait."""
import base64
import io
import json
import time
import uuid
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageOps
from scripts.quality_cases import build


def b64(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def sheet(name, original, output, root):
    canvas=Image.new("RGB",(960,320),"#181a18")
    for i,img in enumerate((original,output)):
        tile=ImageOps.contain(img.convert("RGB"),(480,320))
        canvas.paste(tile,(480*i+(480-tile.width)//2,(320-tile.height)//2))
    canvas.save(root/(name+"-comparison.jpg"),quality=90)
    compact=io.BytesIO()
    canvas.thumbnail((840,280))
    canvas.save(compact,format="WEBP",quality=76)
    print("REVIEW_IMAGE",name,base64.b64encode(compact.getvalue()).decode(),flush=True)


def examine(api, endpoint, root):
    from scripts.check_budget import main as check_budget
    check_budget()
    fixture=root/"fixtures"
    build(fixture)
    cases=json.loads((fixture/"cases.json").read_text())
    config={row["case"]:row for row in cases}
    durations=[]
    def edit(name, sources, prompt, steps=4, selection=None):
        key=uuid.uuid4().hex
        url=endpoint+"/v1/jobs/"+key
        payload=dict(images=[b64(path) for path in sources],prompt=prompt,seed=42,num_inference_steps=steps,
                     true_cfg_scale=1,num_images=1,selection=selection or [])
        response=api.post(url,json=payload,timeout=90)
        response.raise_for_status()
        deadline=time.monotonic()+900
        last=None
        while time.monotonic()<deadline:
            response=api.get(url,timeout=60)
            response.raise_for_status()
            state=response.json()
            marker=(state["stage"], state.get("completed"))
            if marker != last:
                print("CASE_STATE",name,marker,flush=True)
                last=marker
            if state["stage"]=="done":break
            if state["stage"] in ("failed","cancelled"):raise RuntimeError((name,state["stage"]))
            time.sleep(2)
        else:
            (root/(name+"-unfinished.json")).write_text(json.dumps({"job":key,"last_state":last},indent=2))
            raise TimeoutError(f"{name}: last observed stage {last}; do not resubmit automatically")
        for _ in range(15):
            response=api.get(url+"/output/0",timeout=45)
            if response.status_code!=425:break
            time.sleep(.5)
        response.raise_for_status()
        path=root/(name+".png")
        path.write_bytes(response.content)
        with Image.open(path) as im, Image.open(sources[0]) as source:
            im.load()
            sheet(name,source,im,root)
        durations.append(dict(case=name,seconds=state["seconds"],metrics=state["metrics"]))
        (root/"visual-metrics.json").write_text(json.dumps(durations,indent=2))
        return path
    cup=[[[.284,.29],[.309,.38],[.35,.45],[.40,.49],[.49,.51],[.56,.48],[.62,.405],[.674,.28],
          [.66,.43],[.63,.51],[.59,.575],[.54,.622],[.485,.65],[.415,.636],[.363,.584],[.32,.49]],
         [[.365,.55],[.408,.585],[.393,.65],[.377,.699],[.35,.726],[.321,.708],[.316,.672],[.33,.611]]]
    masked=edit("selected",[fixture/"coffee.png"],config["color"]["prompt"],selection=cup)
    with Image.open(fixture/"coffee.png") as src, Image.open(masked) as out:
        # This region contains only the table, well outside the selected polygons.
        expected=src.resize(out.size,Image.Resampling.LANCZOS).crop((0,0,200,180))
        assert ImageChops.difference(expected,out.crop((0,0,200,180))).getbbox() is None
    edit("six_steps",[fixture/"coffee.png"],config["color"]["prompt"],steps=6)
    for row in cases:
        name=row["case"]
        if name in ("color","portrait"):continue
        source=(root/"edited.png") if name=="repeat" else (fixture/row["source"])
        edit(name,[source]+[fixture/item for item in row["references"]],row["prompt"])
    # Create a fictional adult from original vector artwork. No third-party likeness or user data.
    art=Image.new("RGB",(512,640),"#8c9b98")
    d=ImageDraw.Draw(art)
    d.ellipse((118,67,390,426),fill="#ad856b")
    d.ellipse((116,47,392,210),fill="#352c29")
    d.ellipse((177,236,201,247),fill="#35312c");d.ellipse((307,236,331,247),fill="#35312c")
    d.arc((214,282,287,338),0,180,fill="#6e4038",width=4)
    d.ellipse((32,405,480,880),fill="#334a50")
    art.save(fixture/"fictional-sketch.png")
    synthetic=edit("fictional_source",[fixture/"fictional-sketch.png"],"Turn this sketch into a natural, photographic portrait of a fictional 40-year-old adult with short brown hair, wearing a blue shirt in a studio. Preserve the frontal pose.")
    edit("portrait",[synthetic],config["portrait"]["prompt"])
    (root/"visual-metrics.json").write_text(json.dumps(durations,indent=2))
    print("REVIEW_TIMES",json.dumps([(r["case"],round(r["metrics"]["elapsed_seconds"],2),r["metrics"]["cold"]) for r in durations]))
