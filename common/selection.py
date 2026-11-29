"""User-defined polygons in oriented primary-image coordinates."""
import math
from PIL import Image, ImageDraw


def polygons(value):
    if value is None or value == []:
        return []
    if not isinstance(value, list) or len(value) > 16:
        raise ValueError("Invalid selection")
    for shape in value:
        if not isinstance(shape, list) or not 3 <= len(shape) <= 128:
            raise ValueError("A selection needs 3–128 vertices")
        for point in shape:
            if not isinstance(point, list) or len(point) != 2 or any(
                type(n) not in (int,float) or not math.isfinite(n) or not 0 <= n <= 1 for n in point
            ):
                raise ValueError("Invalid selection coordinates")
    return value


def apply_selection(original, edited, shapes):
    if not shapes:
        return edited
    # Rasterize at 2x to antialias the polygon boundary; no blur or filter on either photo.
    w,h=edited.size
    mask=Image.new("L",(2*w,2*h),0)
    draw=ImageDraw.Draw(mask)
    for shape in shapes:
        draw.polygon([(round(x*(2*w-1)),round(y*(2*h-1))) for x,y in shape],fill=255)
    mask=mask.resize(edited.size,Image.Resampling.BOX)
    base=original.resize(edited.size,Image.Resampling.LANCZOS)
    return Image.composite(edited.convert("RGB"),base.convert("RGB"),mask)
