"""Validate a compact garment mask and composite a single local model pass."""
import base64
import binascii
import io

from PIL import Image, ImageChops, ImageFilter, ImageStat

MASK_SIDE = 256
MAX_MASK_BYTES = 32 * 1024
GARMENT_GUIDANCE = (
    "\nFor this clothing edit, preserve the person's pose and silhouette where the garment "
    "allows it. Match the original lighting, perspective, and fabric shadows. "
    "Keep the requested garment details, natural seams and material texture."
)


def garment_mask(encoded):
    if not isinstance(encoded, str) or not encoded or len(encoded) > MAX_MASK_BYTES:
        raise ValueError("Invalid garment mask")
    try:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            if image.size != (MASK_SIDE, MASK_SIDE) or image.n_frames != 1:
                raise ValueError("Invalid garment mask dimensions")
            mask = image.convert("L").point([0] * 128 + [255] * 128)
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid garment mask") from exc

    coverage = mask.histogram()[255]
    if not 24 <= coverage <= MASK_SIDE * MASK_SIDE * .9:
        raise ValueError("Select a visible garment area")
    return mask


def prepare_garment(image, mask):
    """Use source pixels and include context for folds, shadows and occlusion."""
    native = mask.resize(image.size, Image.Resampling.NEAREST)
    bounds = native.getbbox()
    if not bounds:
        raise ValueError("The selected region is too small")
    left, top, right, bottom = bounds
    width, height = image.size
    span = max(right - left, bottom - top)
    pad = max(16, round(span * .24))
    crop_width = min(width, max(min(256, width), right - left + 2 * pad))
    crop_height = min(height, max(min(256, height), bottom - top + 2 * pad))
    x = max(0, min(width - crop_width, (left + right - crop_width) // 2))
    y = max(0, min(height - crop_height, (top + bottom - crop_height) // 2))
    box = (x, y, x + crop_width, y + crop_height)
    return box, image.crop(box), native.crop(box)


def composite_garment(original, rendered, box, mask, *, target="garment", preserve_texture=False):
    """Blend inward while keeping every pixel outside the mask identical."""
    # An outlined area crosses surfaces, so it needs a wider interior transition.
    # A classified garment edge follows a seam and needs a much narrower one.
    radius = (max(2, min(18, min(mask.size) / 24)) if target == "manual"
              else max(.65, min(2.5, min(mask.size) / 450)))
    feather = mask.filter(ImageFilter.GaussianBlur(radius)).point(
        [max(0, (alpha - 128) * 255 // 127) for alpha in range(256)]
    )
    alpha = ImageChops.multiply(feather, mask)
    patch = rendered.resize(mask.size, Image.Resampling.LANCZOS).convert("RGB")
    source = original.crop(box)
    if target == "garment":
        # Leave less original dye at an edge when the garment color changes strongly.
        color_change = ImageChops.difference(source, patch).convert("L").point(
            [max(0, min(255, (n - 45) * 7)) for n in range(256)]
        )
        alpha = Image.composite(mask, alpha, color_change)
    if preserve_texture:
        patch = restore_texture(source, patch)
    result = original.copy()
    result.paste(patch, box, alpha)
    return result


def restore_texture(source, rendered):
    """Restore subtle source grain only where the model kept color and illumination."""
    source_luma = source.convert("L")
    new_luma, cb, cr = rendered.convert("YCbCr").split()
    source_detail = ImageChops.subtract(source_luma, source_luma.filter(ImageFilter.GaussianBlur(1)),
                                        offset=128)
    new_detail = ImageChops.subtract(new_luma, new_luma.filter(ImageFilter.GaussianBlur(1)),
                                     offset=128)
    # Source details may be a logo or a stitch. Bound transfer to two code values and
    # fade it out where either luminance or either chroma channel has changed.
    delta = ImageChops.subtract(source_detail, new_detail, offset=128).point(
        [min(130, max(126, 128 + round((n - 128) * .25))) for n in range(256)]
    )
    difference = ImageChops.difference(source, rendered).split()
    difference = ImageChops.lighter(ImageChops.lighter(*difference[:2]), difference[2])
    weight = difference.point([max(0, min(255, round((14 - n) * 255 / 10))) for n in range(256)])
    luma = ImageChops.add(new_luma, Image.composite(delta, Image.new("L", rendered.size, 128), weight),
                          offset=-128)
    restored = Image.merge("YCbCr", (luma, cb, cr)).convert("RGB")
    return Image.composite(restored, rendered, ImageChops.difference(luma, new_luma).point(
        [0] + [255] * 255
    ))


def inspect_local_edit(original, edited, box, mask):
    """Check texture-edit strength and preservation without claiming a realism score."""
    delta = ImageChops.difference(original.crop(box), edited.crop(box))
    protected = mask.point([255] + [0] * 255).convert("RGB")
    outside = ImageChops.multiply(delta, protected)
    if outside.getbbox():
        raise RuntimeError("Unexpected change outside the selected region")
    change = round(sum(ImageStat.Stat(delta, mask).mean) / 3, 2)
    return {"mean_change": change, "warning": "weak_edit" if change < 1.0 else None}
