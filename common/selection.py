"""User-defined polygons in oriented primary-image coordinates."""
import math
from PIL import Image, ImageChops, ImageDraw, ImageFilter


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


def selection_mask(size, shapes):
    # Antialias the polygons at 2x. Soften the alpha inward to avoid a sharp
    # compositing seam, without changing any pixels beyond the polygon.
    w,h=size
    mask=Image.new("L",(2*w,2*h),0)
    draw=ImageDraw.Draw(mask)
    spans = []
    for shape in shapes:
        draw.polygon([(round(x*(2*w-1)),round(y*(2*h-1))) for x,y in shape],fill=255)
        xs, ys = zip(*shape)
        spans.append(min((max(xs)-min(xs))*w, (max(ys)-min(ys))*h))
    mask = mask.resize(size, Image.Resampling.BOX)
    return mask, min(10, min(spans) * .04)


def apply_selection(original, edited, shapes):
    if not shapes:
        return edited
    mask, radius = selection_mask(edited.size, shapes)
    if radius >= 1:
        inward = mask.filter(ImageFilter.GaussianBlur(radius)).point(
            [max(0, (alpha-128)*255//127) for alpha in range(256)]
        )
        mask = ImageChops.multiply(mask, inward)
    base=original.resize(edited.size,Image.Resampling.LANCZOS)
    return Image.composite(edited.convert("RGB"),base.convert("RGB"),mask)
