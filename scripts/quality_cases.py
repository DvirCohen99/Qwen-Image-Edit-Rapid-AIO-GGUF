"""Generate licensed QA inputs and deterministic test specifications without a GPU."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance

# The expected invariants are a review checklist. No quality scores are inferred from pixels.
CASES = [
    ("background", "coffee.png", "Replace the tabletop behind the cup with pale oak wood.", "cup contour, coffee, white saucer, framing"),
    ("lighting", "coffee.png", "Change the lighting to natural, soft late-afternoon window light.", "geometry, white balance of porcelain, consistent shadows"),
    ("color", "coffee.png", "Change only the ceramic coffee cup to a deep cobalt blue glaze. Preserve the coffee, the latte art, the saucer, the lighting and the composition.", "saucer color, coffee art, reflections, framing"),
    ("add", "coffee.png", "Place a small silver teaspoon on the tabletop beside the saucer.", "contact shadow, plausible scale, original cup and saucer"),
    ("remove", "label.png", "Remove the paper label from the table and restore the surface.", "wood continuity, cup and coffee"),
    ("enhance", "dim.png", "Improve exposure slightly while keeping a photographic appearance.", "fine texture, noise, color, absence of halos"),
    ("low_light", "dim.png", "Lift the dark shadows, keeping the scene at night.", "dark ambience, reflections, no crushed textures"),
    ("text", "label.png", "Change the cup to green. Keep the paper label and its lettering unchanged.", "exact text STUDIO 42, label boundaries"),
    ("detail", "coffee.png", "Warm the tabletop slightly; preserve the coffee surface and all fine detail.", "latte art edges, grain, porcelain specular highlights"),
    ("reference", "coffee.png", "Recolor the cup using the blue swatch in image 2. Preserve image 1's geometry.", "primary aspect and framing, swatch hue, saucer"),
    ("repeat", "@color", "Change the lighting to diffuse daylight. Keep the blue cup.", "first edit survives, no accumulated distortion"),
    ("portrait", "@consented-portrait", "Soften the background lighting only. Preserve the person's face and expression.", "identity, expression, eyes, skin texture, hairline, anatomy"),
]


def build(root, portrait=None):
    from skimage import data
    root.mkdir(exist_ok=True, parents=True)
    source = Image.fromarray(data.coffee())
    source.save(root / "coffee.png")
    ImageEnhance.Brightness(source).enhance(.35).save(root / "dim.png")
    labeled = source.copy()
    draw = ImageDraw.Draw(labeled)
    draw.rectangle((12,15,120,49), fill="#eee4c9")
    draw.text((22,23),"STUDIO 42",fill="#222")
    labeled.save(root / "label.png")
    Image.new("RGB",(96,160),"#204cb3").save(root / "swatch.png")
    if portrait:
        with Image.open(portrait) as img:
            img.convert("RGB").save(root/"portrait.png")
    rows=[]
    for name, image, prompt, check in CASES:
        rows.append(dict(case=name, source=("portrait.png" if portrait and name=="portrait" else image),
                         references=["swatch.png"] if name=="reference" else [], prompt=prompt,
                         seed=42, steps=4, cfg=1.0, inspect=check))
    (root/"cases.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--consented-portrait",type=Path,help="Local permission-cleared photo; never included in CI logs or artifacts")
    args=parser.parse_args()
    build(args.directory,args.consented_portrait)
